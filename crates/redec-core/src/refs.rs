//! Everything that refers to an address: code, pointers in data, the exception
//! table and jump tables. Worked out on demand, so loading stays fast.

use crate::cfg;
use crate::program::Program;
use iced_x86::{Decoder, DecoderOptions, Instruction, InstructionInfoFactory, OpAccess, OpKind};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeMap;

/// The longest memory access an instruction makes, in bytes.
const WIDEST: u64 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum How {
    Call,
    /// A jump that leaves its function.
    TailJump,
    /// A jump inside one function.
    Jump,
    Read,
    Write,
    ReadWrite,
    /// `lea`: the address itself is taken.
    Address,
    /// A pointer stored in a data section.
    Pointer,
    /// A 32-bit number in data equal to the distance from the image base.
    Offset,
    /// An entry of the exception table starts here.
    ExceptionTable,
    /// The exception handler of a function.
    Handler,
    JumpTable,
}

impl How {
    pub fn text(self) -> &'static str {
        match self {
            How::Call => "call",
            How::TailJump => "tail jump",
            How::Jump => "jump",
            How::Read => "read",
            How::Write => "write",
            How::ReadWrite => "read and write",
            How::Address => "address taken",
            How::Pointer => "pointer in data",
            How::Offset => "possible 32-bit offset in data",
            How::ExceptionTable => "exception table",
            How::Handler => "exception handler of",
            How::JumpTable => "jump table",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub struct Ref {
    /// The instruction, the pointer, or the start of the exception table entry.
    pub src: u64,
    pub how: How,
    /// The function holding `src`, when one is known to.
    pub func: Option<u64>,
    /// What `src` names, if it is not the address itself but memory before it
    /// that the access covers.
    pub base: u64,
}

impl Program {
    pub fn decode_at(&self, va: u64) -> Option<Instruction> {
        let bytes = self.bin.bytes_at(va, 15)?;
        let insn = Decoder::with_ip(self.bin.arch.bitness(), bytes, va, DecoderOptions::NONE).decode();
        (!insn.is_invalid()).then_some(insn)
    }

    /// References from instructions.
    pub fn code_references(&self, va: u64) -> Vec<Ref> {
        let mut factory = InstructionInfoFactory::new();
        let home = self.owner(va);
        let mut out = Vec::new();
        for (base, src, kind) in self.xref.refs_between(va.saturating_sub(WIDEST - 1), va) {
            let func = self.owner(src);
            let how = match kind {
                _ if kind != 0 && base != va => continue,
                2 => How::Call,
                1 if func != home || func.is_none() => How::TailJump,
                1 => How::Jump,
                _ => {
                    let Some((how, size)) = self.decode_at(src).map(|i| data_access(&i, &mut factory)) else {
                        continue;
                    };
                    if base != va && (how == How::Address || base + size as u64 <= va) {
                        continue;
                    }
                    how
                }
            };
            out.push(Ref { src, how, func, base });
        }
        out
    }

    /// Every reference to `va`, sorted by address.
    pub fn references(&self, va: u64) -> Vec<Ref> {
        let mut out = self.code_references(va);
        let found = |src: u64, how: How, func: Option<u64>| Ref { src, how, func, base: va };

        for (src, how) in self.data_references(va) {
            out.push(found(src, how, None));
        }
        let i = self.bin.pdata.partition_point(|p| p.0 < va);
        if self.bin.pdata.get(i).is_some_and(|p| p.0 == va) {
            out.push(found(va, How::ExceptionTable, Some(va)));
        }
        for &(start, handler) in &self.bin.handlers {
            if handler == va {
                out.push(found(start, How::Handler, self.containing(start)));
            }
        }
        if let Some(owner) = self.containing(va).filter(|&f| f != va) {
            for s in &cfg::build_fast(&self.bin, &self.find_function(owner)).switches {
                if s.targets.contains(&va) {
                    out.push(found(s.dispatch, How::JumpTable, Some(owner)));
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Aligned pointers to `va` in the data sections, and aligned 32-bit numbers
    /// that are its distance from the image base. Such a number can also be there
    /// by chance.
    pub fn data_references(&self, va: u64) -> Vec<(u64, How)> {
        let width = (self.bin.arch.bitness() / 8) as usize;
        let want = &va.to_le_bytes()[..width];
        let is_handler = self.bin.handlers.iter().any(|h| h.1 == va);
        let offset = va
            .checked_sub(self.bin.image_base)
            .and_then(|o| u32::try_from(o).ok())
            .filter(|&o| width == 8 && o != 0 && !is_handler)
            .map(u32::to_le_bytes);
        // The exception table and the unwind data name a function by its start
        // and end. That is no use of it.
        let bounds = |next: Option<&[u8]>| {
            let end = next.map(|b| self.bin.image_base + u32::from_le_bytes(b.try_into().unwrap()) as u64);
            end.is_some_and(|e| self.bin.pdata.binary_search(&(va, e)).is_ok())
        };
        const PART: usize = 1 << 18;
        self.bin
            .sections
            .iter()
            .filter(|s| !s.executable)
            .flat_map(|s| s.data.chunks(PART).enumerate().map(move |(i, d)| (s.va + (i * PART) as u64, d)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .flat_map_iter(|(at, d)| {
                let mut out = Vec::new();
                for (i, _) in d.chunks_exact(width).enumerate().filter(|(_, c)| *c == want) {
                    out.push((at + (i * width) as u64, How::Pointer));
                }
                let Some(offset) = offset else {
                    return out;
                };
                for (i, _) in d.chunks_exact(4).enumerate().filter(|(_, c)| **c == offset) {
                    if !bounds(d.get(4 * i + 4..4 * i + 8)) {
                        out.push((at + 4 * i as u64, How::Offset));
                    }
                }
                out
            })
            .collect()
    }

    /// One reference to `va` as a line.
    pub fn reference_text(&self, r: &Ref, va: u64) -> String {
        let mut s = format!("{:#012x}  {}", r.src, r.how.text());
        if r.base != va {
            s += &format!(" (from {:#x} on)", r.base);
        }
        match r.func {
            Some(f) => s += &format!("  (in {})", self.name_of(f)),
            None if matches!(r.how, How::Pointer | How::Offset) => {}
            None => s += "  (outside known functions)",
        }
        s
    }

    /// Functions that call `va` or jump to it from outside, and how.
    pub fn callers_with(&self, va: u64) -> BTreeMap<u64, How> {
        let mut out = BTreeMap::new();
        for r in self.code_references(va) {
            if matches!(r.how, How::Call | How::TailJump) {
                if let Some(f) = r.func {
                    // A call says more than a jump.
                    let how = out.entry(f).or_insert(r.how);
                    *how = r.how.min(*how);
                }
            }
        }
        out
    }
}

/// How the rip-relative operand is used, and how many bytes of it.
pub(crate) fn data_access(insn: &Instruction, factory: &mut InstructionInfoFactory) -> (How, usize) {
    let memory = (0..insn.op_count()).find(|&i| insn.op_kind(i) == OpKind::Memory);
    let info = factory.info(insn);
    let how = match memory.map(|i| info.op_access(i)) {
        Some(OpAccess::Write | OpAccess::CondWrite) => How::Write,
        Some(OpAccess::ReadWrite | OpAccess::ReadCondWrite) => How::ReadWrite,
        Some(OpAccess::Read | OpAccess::CondRead) => How::Read,
        _ => How::Address,
    };
    (how, insn.memory_size().size())
}
