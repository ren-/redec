//! A fully-loaded program: the binary plus the analysis built once (strings,
//! names, xref index, function list). Front-ends hold one `Program` and get
//! string/name resolution and xrefs for free, and the parallel whole-binary
//! decompile reuses all of it.

use crate::clobber::ClobberCache;
use crate::disasm::Flow;
use crate::func::{self, FuncSource, Function};
use crate::loader::Binary;
use crate::resolve::Resolver;
use crate::strings::StringTable;
use crate::xref::XrefIndex;
use crate::{decompile_function, DecompileAllStats, DecompiledFunction};
use anyhow::{Context, Result};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Mnemonic, OpKind};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

pub struct Program {
    pub bin: Binary,
    pub strings: StringTable,
    pub names: HashMap<u64, String>,
    pub xref: XrefIndex,
    /// Functions, sorted by address.
    pub funcs: Vec<Function>,
    /// (start, end, owning function) for every chunk, sorted by start.
    chunks: Vec<(u64, u64, u64)>,
    clobbers: ClobberCache,
}

impl Program {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Program> {
        let p = path.as_ref();
        let bin = Binary::load(p).with_context(|| format!("loading {}", p.display()))?;
        Ok(Program::from_binary(bin))
    }

    pub fn from_binary(bin: Binary) -> Program {
        let strings = StringTable::build(&bin);
        let xref = XrefIndex::build(&bin);
        let protector = func::protector_ranges(&bin);
        let call_targets = func::call_targets_outside_protector(&xref, &protector);
        let data_targets = func::code_pointer_targets(&bin, &xref);
        let funcs = func::discover_with(&bin, Some(&call_targets), Some(&data_targets));

        let mut names = HashMap::new();
        for sym in &bin.symbols {
            names.insert(sym.va, sym.name.clone());
        }
        for f in &funcs {
            names.entry(f.va).or_insert_with(|| f.display_name());
        }
        // Unreal Engine builds: name UFunction native thunks (`execGetHealth`).
        if crate::ue::is_unreal(&strings) {
            let starts: std::collections::HashSet<u64> = funcs.iter().map(|f| f.va).collect();
            for (va, n) in crate::ue::native_functions(&bin, &starts) {
                let e = names.entry(va).or_insert_with(String::new);
                if e.is_empty() || e.starts_with("sub_") {
                    *e = n;
                }
            }
        }
        // Import IAT slots resolve to the imported function's name, so an
        // indirect call through a slot renders as a named call.
        for imp in &bin.imports {
            if let Some(n) = imp.display_name() {
                names.insert(imp.iat_va, n);
            }
        }

        let mut chunks: Vec<(u64, u64, u64)> = funcs
            .iter()
            .flat_map(|f| f.chunks.iter().map(move |&(s, e)| (s, e, f.va)))
            .collect();
        chunks.sort_unstable();

        Program {
            bin,
            strings,
            names,
            xref,
            funcs,
            chunks,
            clobbers: ClobberCache::default(),
        }
    }

    pub fn resolver(&self) -> Resolver<'_> {
        Resolver {
            strings: Some(&self.strings),
            names: Some(&self.names),
            image_base: self.bin.image_base,
            clobbers: Some(&self.clobbers),
        }
    }

    pub fn find_function(&self, va: u64) -> Function {
        let owner = self.containing(va).unwrap_or(va);
        let i = self.funcs.partition_point(|f| f.va < owner);
        self.funcs
            .get(i)
            .filter(|f| f.va == owner)
            .cloned()
            .unwrap_or(Function {
                va,
                end: 0,
                name: None,
                source: FuncSource::CallTarget,
                chunks: Vec::new(),
            })
    }

    pub fn decompile(&self, f: &Function) -> DecompiledFunction {
        decompile_function(&self.bin, f, &self.resolver())
    }

    /// Decompile every function in parallel, reusing the shared resolver.
    pub fn decompile_all(&self) -> (Vec<(u64, String)>, DecompileAllStats) {
        let res = self.resolver();
        let t0 = std::time::Instant::now();
        let mut out: Vec<(u64, String)> = self
            .funcs
            .par_iter()
            // The largest functions sit side by side; in one share of the work
            // they would run one after another.
            .with_max_len(1)
            .map(|f| (f.va, decompile_function(&self.bin, f, &res).structured_c))
            .collect();
        out.sort_by_key(|(va, _)| *va);
        let seconds = t0.elapsed().as_secs_f64();
        let n = out.len();
        let bytes = out.iter().map(|(_, s)| s.len()).sum();
        (
            out,
            DecompileAllStats {
                functions: n,
                seconds,
                per_sec: if seconds > 0.0 { n as f64 / seconds } else { 0.0 },
                bytes,
            },
        )
    }

    /// Functions that call `va` or leave through a jump to it.
    pub fn callers(&self, va: u64) -> Vec<u64> {
        self.callers_with(va).into_keys().collect()
    }

    /// Functions `f` calls directly or leaves to with a jump.
    pub fn callees(&self, f: &Function) -> Vec<u64> {
        let graph = crate::cfg::build_fast(&self.bin, f);
        let inside: std::collections::HashSet<u64> = graph.blocks.iter().map(|b| b.start).collect();
        let mut set = BTreeSet::new();
        for i in graph.blocks.iter().flat_map(|b| &b.insns) {
            match (i.flow, i.target) {
                (Flow::Call, Some(t)) => set.insert(t),
                (Flow::Jump | Flow::CondJump, Some(t)) if !inside.contains(&t) => set.insert(t),
                _ => false,
            };
        }
        set.into_iter().collect()
    }

    pub fn name_of(&self, va: u64) -> String {
        self.names
            .get(&va)
            .cloned()
            .unwrap_or_else(|| format!("sub_{:x}", va))
    }

    /// Start of the function owning `addr`, following chained chunks.
    pub fn containing(&self, addr: u64) -> Option<u64> {
        let i = self.chunks.partition_point(|&(s, _, _)| s <= addr);
        if i == 0 {
            return None;
        }
        let (_, end, owner) = self.chunks[i - 1];
        (addr < end).then_some(owner)
    }

    /// Start address of the function containing `addr`, or 0. Code outside
    /// every known function belongs to whatever piece of the gap it sits in.
    pub fn enclosing(&self, addr: u64) -> u64 {
        self.owner(addr).unwrap_or(0)
    }

    pub fn owner(&self, addr: u64) -> Option<u64> {
        let known = self.containing(addr);
        // Only the exception table says where a function ends; any other end is
        // the start of the next known one, with code nobody refers to between.
        let sure = self.bin.pdata.partition_point(|p| p.0 <= addr);
        if sure > 0 && addr < self.bin.pdata[sure - 1].1 {
            return known;
        }
        let start = self.gap_start(addr).or(known)?;
        if Some(start) == known {
            return known;
        }
        // The cold part of a function: only jumps of that function lead here.
        let mut owners = self.xref.refs_to(start).into_iter().map(|(src, kind)| (self.containing(src), kind));
        match owners.next() {
            Some((Some(f), 1)) if owners.all(|o| o == (Some(f), 1)) => Some(f),
            _ => Some(start),
        }
    }

    /// Where the code at `addr` starts, for code nothing else leads to: after
    /// the last known function and every return or jump before `addr` that no
    /// branch skips.
    fn gap_start(&self, addr: u64) -> Option<u64> {
        const LONGEST_GAP: u64 = 0x1_0000;
        let i = self.chunks.partition_point(|&(s, _, _)| s <= addr);
        let section = self.bin.section_at(addr).filter(|s| s.executable)?;
        let from = match i {
            0 => section.va,
            _ if addr < self.chunks[i - 1].1 => self.chunks[i - 1].0,
            _ => self.chunks[i - 1].1.max(section.va),
        };
        let to = self.chunks.get(i).map_or(u64::MAX, |c| c.0);
        if addr - from > LONGEST_GAP {
            return None;
        }
        let bytes = self.bin.bytes_at(from, (addr - from) as usize + 15)?;
        let mut dec = Decoder::with_ip(self.bin.arch.bitness(), bytes, from, DecoderOptions::NONE);
        let mut start = None;
        let mut reach = 0;
        while dec.can_decode() && dec.ip() <= addr {
            let insn = dec.decode();
            if insn.is_invalid() || start.is_none() && matches!(insn.mnemonic(), Mnemonic::Int3 | Mnemonic::Nop) {
                continue;
            }
            start.get_or_insert(insn.ip());
            if insn.op0_kind() == OpKind::NearBranch64 && insn.flow_control() != FlowControl::Call {
                let t = insn.near_branch_target();
                // A branch out of the gap leaves the function.
                if t < to {
                    reach = reach.max(t);
                }
            }
            let ends = match insn.flow_control() {
                FlowControl::Return | FlowControl::UnconditionalBranch => true,
                // Without padding behind it, a jump table.
                FlowControl::IndirectBranch => bytes.get((insn.next_ip() - from) as usize) == Some(&0xcc),
                _ => insn.mnemonic() == Mnemonic::Int3,
            };
            if ends && reach <= insn.ip() && insn.next_ip() <= addr {
                start = None;
            }
        }
        start
    }
}
