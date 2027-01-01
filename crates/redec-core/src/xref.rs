use crate::clobber;
use crate::loader::Binary;
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Whole-binary cross-reference index built with one parallel linear sweep of the
/// executable sections (iced-x86). Entries are sorted by destination for fast
/// "who references X" lookups.
///
/// `kind`: 0 = memory operand or address, 1 = jump/branch, 2 = call.
pub struct XrefIndex {
    pub src: Vec<u64>,
    pub dst: Vec<u64>,
    pub kind: Vec<u8>,
    pub stats: XrefStats,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct XrefStats {
    pub instructions: u64,
    pub refs: usize,
    pub seconds: f64,
    pub insns_per_sec: f64,
}

/// References that go through a register holding the image base, such as
/// `[image base + index * size + offset]`, in the functions that load it at `loads`.
fn through_image_base(bin: &Binary, loads: &[u64]) -> Vec<(u64, u64, u8)> {
    let mut parts: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    for (&start, &root) in &bin.chunk_roots {
        if let Ok(i) = bin.pdata.binary_search_by_key(&start, |p| p.0) {
            parts.entry(root).or_default().push(bin.pdata[i]);
        }
    }
    let mut functions: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
    for &at in loads {
        let i = bin.pdata.partition_point(|p| p.0 <= at);
        let before = i.checked_sub(1).map(|i| bin.pdata[i]);
        let (start, end) = match before {
            Some(p) if at < p.1 => p,
            // Without an entry of its own: all code between its neighbours.
            _ => {
                let start = before.map(|p| p.1).filter(|s| at - s < 0x1000).unwrap_or(at);
                (start, bin.pdata.get(i).map_or(u64::MAX, |p| p.0).min(at + 0x1000))
            }
        };
        let root = bin.chunk_roots.get(&start).copied().unwrap_or(start);
        functions.entry(root).or_insert_with(|| {
            let whole = bin.pdata.binary_search_by_key(&root, |p| p.0).map_or((start, end), |i| bin.pdata[i]);
            let mut all = vec![whole];
            all.extend(parts.get(&root).into_iter().flatten());
            all[1..].sort_unstable();
            all
        });
    }
    let image_end = bin.sections.iter().map(|s| s.va + s.size).max().unwrap_or(0);
    let first = bin.sections.iter().map(|s| s.va).min().unwrap_or(0);
    let functions: Vec<_> = functions.into_values().collect();
    functions
        .par_iter()
        .flat_map_iter(|ranges| {
            let code = decode(bin, ranges);
            let held = image_base_registers(bin, &code);
            let mut out = Vec::new();
            for (insn, held) in code.iter().zip(held) {
                let holds = |r: Register| r.is_gpr64() && held >> r.number() & 1 != 0;
                if insn.memory_displ_size() < 4 || !(holds(insn.memory_base()) || holds(insn.memory_index())) {
                    continue;
                }
                let target = bin.image_base.wrapping_add(insn.memory_displacement64());
                if (first..image_end).contains(&target) {
                    out.push((insn.ip(), target, 0));
                }
            }
            out
        })
        .collect()
}

fn decode(bin: &Binary, ranges: &[(u64, u64)]) -> Vec<Instruction> {
    let mut out = Vec::new();
    for &(start, end) in ranges {
        let Some(s) = bin.section_at(start) else {
            continue;
        };
        let at = (start - s.va) as usize;
        let len = ((end - start) as usize).min(s.data.len().saturating_sub(at));
        out.extend(Decoder::with_ip(bin.arch.bitness(), &s.data[at..at + len], start, DecoderOptions::NONE));
    }
    out
}

/// For each instruction of a function the registers, one bit each, that hold the
/// image base on every way to it.
fn image_base_registers(bin: &Binary, code: &[Instruction]) -> Vec<u16> {
    // Nothing leads here so far.
    const UNREACHED: u16 = !(1 << 4);
    let at: HashMap<u64, usize> = code.iter().enumerate().map(|(i, x)| (x.ip(), i)).collect();
    let mut factory = InstructionInfoFactory::new();
    let loaded = code.iter().filter(|i| is_base_load(bin, i)).fold(0, |m, i| m | clobber::reg_bit(i.op0_register()));
    let effect: Vec<(u16, u16)> = code
        .iter()
        .map(|insn| {
            let changed = match insn.is_call_near() {
                true if loaded & clobber::VOLATILE == 0 => 0,
                true => clobber::changes(bin, insn.near_branch_target(), None),
                false if insn.is_call_near_indirect() => clobber::VOLATILE,
                false => 0,
            };
            // The general registers come first in the set.
            let mut lost = changed as u16;
            for u in factory.info(insn).used_registers() {
                let r = u.register();
                if r.is_gpr() && !matches!(u.access(), OpAccess::Read | OpAccess::CondRead) {
                    lost |= 1 << r.full_register().number();
                }
            }
            let loads = is_base_load(bin, insn);
            (lost, if loads { 1 << insn.op0_register().full_register().number() } else { 0 })
        })
        .collect();
    let mut held = vec![UNREACHED; code.len()];
    if let Some(h) = held.first_mut() {
        *h = 0;
    }
    let mut cases = UNREACHED;
    // First along the jumps that are known, then into code that only a jump
    // table can lead to.
    for known in [true, false] {
        if !known {
            let cases = if cases == UNREACHED { 0 } else { cases };
            let mut cut = false;
            for (insn, held) in code.iter().zip(&mut held) {
                // Filling between blocks leads nowhere.
                if matches!(insn.mnemonic(), Mnemonic::Nop | Mnemonic::Int3) {
                    continue;
                }
                if cut && *held == UNREACHED {
                    *held = cases;
                }
                cut = ends_flow(insn);
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, insn) in code.iter().enumerate() {
                if held[i] == UNREACHED {
                    continue;
                }
                let after = held[i] & !effect[i].0 | effect[i].1;
                let mut flow = |to: usize| {
                    let new = held[to] & after;
                    changed |= new != held[to];
                    held[to] = new;
                };
                if !ends_flow(insn) && code.get(i + 1).is_some_and(|n| n.ip() == insn.next_ip()) {
                    flow(i + 1);
                }
                match insn.flow_control() {
                    FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch => {
                        if let Some(&to) = at.get(&insn.near_branch_target()) {
                            flow(to);
                        }
                    }
                    FlowControl::IndirectBranch => cases &= after,
                    _ => {}
                }
            }
        }
    }
    held
}

fn ends_flow(insn: &Instruction) -> bool {
    matches!(
        insn.flow_control(),
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Return | FlowControl::Interrupt
    )
}

fn is_base_load(bin: &Binary, insn: &Instruction) -> bool {
    insn.mnemonic() == Mnemonic::Lea && insn.is_ip_rel_memory_operand() && insn.ip_rel_memory_address() == bin.image_base
}

struct Work<'a> {
    data: &'a [u8],
    ip: u64,
    stop: u64,
}

impl XrefIndex {
    pub fn build(bin: &Binary) -> XrefIndex {
        let bitness = bin.arch.bitness();
        let chunk: usize = 1 << 20; // 1 MiB per task
        let overlap: usize = 15; // longest x86 instruction

        let mut work: Vec<Work> = Vec::new();
        for sec in bin.text_sections() {
            let base = sec.va;
            let n = sec.data.len();
            let mut s = 0;
            while s < n {
                let e = (s + chunk + overlap).min(n);
                work.push(Work {
                    data: &sec.data[s..e],
                    ip: base + s as u64,
                    stop: base + (s + chunk).min(n) as u64,
                });
                s += chunk;
            }
        }

        let t0 = Instant::now();
        let partials: Vec<(Vec<(u64, u64, u8)>, Vec<u64>, u64)> = work
            .par_iter()
            .map(|w| {
                let mut out: Vec<(u64, u64, u8)> = Vec::new();
                let mut count: u64 = 0;
                // Where a register is set to the image base.
                let mut loads: Vec<u64> = Vec::new();
                let mut dec = Decoder::with_ip(bitness, w.data, w.ip, DecoderOptions::NONE);
                let mut insn = Instruction::default();
                while dec.can_decode() {
                    dec.decode_out(&mut insn);
                    let ip = insn.ip();
                    if ip >= w.stop {
                        break; // instructions starting in the overlap belong to the next task
                    }
                    count += 1;
                    if insn.code() == Code::INVALID {
                        continue;
                    }
                    if insn.is_ip_rel_memory_operand() {
                        out.push((ip, insn.ip_rel_memory_address(), 0));
                        if is_base_load(bin, &insn) {
                            loads.push(ip);
                        }
                    }
                    match insn.op0_kind() {
                        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
                            let k = if insn.flow_control() == FlowControl::Call {
                                2
                            } else {
                                1
                            };
                            out.push((ip, insn.near_branch_target(), k));
                        }
                        _ => {}
                    }
                }
                (out, loads, count)
            })
            .collect();

        let mut triples: Vec<(u64, u64, u8)> = Vec::new();
        let mut instructions: u64 = 0;
        let mut loads: Vec<u64> = Vec::new();
        for (o, l, c) in partials {
            triples.extend(o);
            loads.extend(l);
            instructions += c;
        }

        let mut through = through_image_base(bin, &loads);
        through.sort_unstable();
        through.dedup();
        triples.extend(through);

        triples.par_sort_unstable_by_key(|t| t.1);

        let refs = triples.len();
        let mut src = Vec::with_capacity(refs);
        let mut dst = Vec::with_capacity(refs);
        let mut kind = Vec::with_capacity(refs);
        for (s, d, k) in triples {
            src.push(s);
            dst.push(d);
            kind.push(k);
        }

        let seconds = t0.elapsed().as_secs_f64();
        XrefIndex {
            src,
            dst,
            kind,
            stats: XrefStats {
                instructions,
                refs,
                seconds,
                insns_per_sec: if seconds > 0.0 {
                    instructions as f64 / seconds
                } else {
                    0.0
                },
            },
        }
    }

    /// Source addresses that reference `target`, with their ref kind.
    pub fn refs_to(&self, target: u64) -> Vec<(u64, u8)> {
        let lo = self.dst.partition_point(|&d| d < target);
        let hi = self.dst.partition_point(|&d| d <= target);
        (lo..hi).map(|i| (self.src[i], self.kind[i])).collect()
    }

    /// References to addresses in `from..=to`: (destination, source, kind).
    pub fn refs_between(&self, from: u64, to: u64) -> impl Iterator<Item = (u64, u64, u8)> + '_ {
        let lo = self.dst.partition_point(|&d| d < from);
        let hi = self.dst.partition_point(|&d| d <= to);
        (lo..hi).map(|i| (self.dst[i], self.src[i], self.kind[i]))
    }

    pub fn ref_count(&self, target: u64) -> usize {
        let lo = self.dst.partition_point(|&d| d < target);
        let hi = self.dst.partition_point(|&d| d <= target);
        hi - lo
    }

    /// Distinct direct call targets, sorted. Useful as function-discovery hints.
    pub fn call_targets(&self) -> Vec<u64> {
        let mut t: Vec<u64> = self
            .kind
            .iter()
            .zip(&self.dst)
            .filter(|(k, _)| **k == 2)
            .map(|(_, d)| *d)
            .collect();
        t.sort_unstable();
        t.dedup();
        t
    }
}
