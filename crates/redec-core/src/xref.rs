use crate::loader::Binary;
use rayon::prelude::*;
use serde::Serialize;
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

/// How far a register is trusted to still hold the image base.
const IMAGE_BASE_REACH: u64 = 0x4000;

struct Work<'a> {
    data: &'a [u8],
    ip: u64,
    stop: u64,
}

impl XrefIndex {
    pub fn build(bin: &Binary) -> XrefIndex {
        use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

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

        // Tables are read as [image base + index * size + offset].
        let image_end = bin.sections.iter().map(|s| s.va + s.size).max().unwrap_or(0);
        let first = bin.sections.iter().map(|s| s.va).min().unwrap_or(0);

        let t0 = Instant::now();
        let partials: Vec<(Vec<(u64, u64, u8)>, u64)> = work
            .par_iter()
            .map(|w| {
                let mut out: Vec<(u64, u64, u8)> = Vec::new();
                let mut count: u64 = 0;
                // Where each register was last set to the image base.
                let mut based = [0u64; 16];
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
                        let target = insn.ip_rel_memory_address();
                        out.push((ip, target, 0));
                        if target == bin.image_base && insn.mnemonic() == Mnemonic::Lea {
                            based[insn.op0_register().full_register().number() & 15] = ip;
                        }
                    } else if insn.memory_displ_size() >= 4 {
                        let target = bin.image_base.wrapping_add(insn.memory_displacement64());
                        let holds_base = |r: Register| {
                            r.is_gpr64() && {
                                let at = based[r.number() & 15];
                                at != 0 && ip - at < IMAGE_BASE_REACH
                            }
                        };
                        if (first..image_end).contains(&target)
                            && (holds_base(insn.memory_base()) || holds_base(insn.memory_index()))
                        {
                            out.push((ip, target, 0));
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
                (out, count)
            })
            .collect();

        let mut triples: Vec<(u64, u64, u8)> = Vec::new();
        let mut instructions: u64 = 0;
        for (o, c) in partials {
            triples.extend(o);
            instructions += c;
        }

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
