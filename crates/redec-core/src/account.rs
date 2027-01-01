//! Accounting check: every register or memory write in the machine code must
//! show up in the C, or be dead. It decodes the function again and computes
//! liveness on the instructions themselves, so it does not rely on the lifter
//! or the cleanup passes being right.
//!
//! The calling convention it assumes is careful: a call or tail call reads all
//! eight argument registers, and a return reads rax and xmm0.

use crate::disasm::Flow;
use crate::loader::Binary;
use crate::program::Program;
use crate::DecompiledFunction;
use iced_x86::{
    Decoder, DecoderOptions, Formatter, Instruction, InstructionInfoFactory, Mnemonic, NasmFormatter,
    OpAccess, OpKind, Register,
};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

/// One bit per register: 0..16 the GPRs, 16..48 the vector registers.
type Set = u64;

const fn gpr(n: u64) -> Set {
    1 << n
}
const fn xmm(n: u64) -> Set {
    1 << (16 + n)
}
const RSP: Set = gpr(4);
const ALL: Set = (1 << 48) - 1;
// rax rcx rdx r8-r11, xmm0-xmm5
const VOLATILE: Set =
    gpr(0) | gpr(1) | gpr(2) | gpr(8) | gpr(9) | gpr(10) | gpr(11) | (0x3f << 16);
const ARGS: Set =
    gpr(1) | gpr(2) | gpr(8) | gpr(9) | xmm(0) | xmm(1) | xmm(2) | xmm(3);
const RETURNS: Set = gpr(0) | xmm(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Reason {
    /// No statement comes from this instruction.
    NotLifted,
    /// The cleanup removed it although something reads the value.
    Removed,
}

#[derive(Clone, Debug, Serialize)]
pub struct Loss {
    pub function: u64,
    pub ip: u64,
    pub text: String,
    /// The register whose value is missing, or "memory".
    pub what: String,
    pub reason: Reason,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AccountStats {
    pub functions: usize,
    pub instructions: usize,
    /// Instructions with a memory write or a register write something reads.
    pub live_writes: usize,
    pub lost_writes: usize,
    pub functions_with_losses: usize,
    /// Dead under the calling convention and left out of the C.
    pub dead_writes: usize,
    /// Saves and restores of callee-saved registers left out of the C.
    pub saves_and_restores: usize,
    pub seconds: f64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AccountReport {
    pub stats: AccountStats,
    pub losses: Vec<Loss>,
}

struct Effects {
    ip: u64,
    /// Registers read.
    uses: Set,
    /// Registers written in full, so the old value is gone.
    kills: Set,
    /// Registers written at all.
    writes: Set,
    writes_memory: bool,
}

fn reg_bit(r: Register) -> Set {
    if r.is_gpr() {
        1 << (r.full_register() as u32 - Register::RAX as u32)
    } else if r.is_vector_register() {
        1 << (16 + r.full_register() as u32 - Register::ZMM0 as u32)
    } else {
        0
    }
}

fn reg_text(bit: Set) -> String {
    const GPR: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    match bit.trailing_zeros() as usize {
        n @ 0..=15 => GPR[n].into(),
        n => format!("xmm{}", n - 16),
    }
}

/// Scalar conversions leave the upper lanes of the destination as they were. The
/// C has no lanes, so that is not counted as a read of the old value.
fn keeps_only_upper_lanes(insn: &Instruction) -> bool {
    use Mnemonic::*;
    matches!(insn.mnemonic(), Cvtsi2ss | Cvtsi2sd | Cvtss2sd | Cvtsd2ss)
}

fn effects(insn: &Instruction, factory: &mut InstructionInfoFactory) -> Effects {
    let mut e = Effects {
        ip: insn.ip(),
        uses: 0,
        kills: 0,
        writes: 0,
        writes_memory: false,
    };
    let is_call = insn.is_call_near() || insn.is_call_near_indirect();
    let info = factory.info(insn);
    for u in info.used_registers() {
        let r = u.register();
        let bit = reg_bit(r);
        let (read, write, always) = match u.access() {
            OpAccess::Read | OpAccess::CondRead => (true, false, false),
            OpAccess::Write => (false, true, true),
            OpAccess::CondWrite => (false, true, false),
            OpAccess::ReadWrite => (true, true, true),
            OpAccess::ReadCondWrite => (true, true, false),
            _ => continue,
        };
        if read {
            e.uses |= bit;
        }
        if write {
            e.writes |= bit;
            if always && !(r.is_gpr8() || r.is_gpr16()) {
                e.kills |= bit;
            }
        }
    }
    if keeps_only_upper_lanes(insn) && insn.op0_kind() == OpKind::Register {
        let dst = reg_bit(insn.op0_register());
        let src = match insn.op1_kind() {
            OpKind::Register => reg_bit(insn.op1_register()),
            _ => 0,
        };
        e.kills |= dst;
        if src != dst {
            e.uses &= !dst;
        }
    }
    e.writes_memory = !is_call
        && info.used_memory().iter().any(|m| {
            matches!(
                m.access(),
                OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            )
        });
    if is_call {
        e.uses |= ARGS;
        e.kills = VOLATILE;
        e.writes = 0;
    }
    e.writes &= !RSP;
    e
}

/// What the machine code writes that the C does not show. `counts` receives the
/// totals.
pub fn check(bin: &Binary, d: &DecompiledFunction, counts: &mut AccountStats) -> Vec<Loss> {
    let mut factory = InstructionInfoFactory::new();
    let blocks = &d.cfg.blocks;
    let at: HashMap<u64, usize> = blocks.iter().enumerate().map(|(i, b)| (b.start, i)).collect();
    let inside = |t: u64| at.get(&t).is_some_and(|&i| !blocks[i].insns.is_empty());
    let dispatches: HashSet<u64> = d.cfg.switches.iter().map(|s| s.dispatch).collect();

    let mut code: Vec<Vec<Effects>> = Vec::with_capacity(blocks.len());
    // Live at the end of a block, apart from what its successors read.
    let mut exits: Vec<Set> = Vec::with_capacity(blocks.len());
    for b in blocks {
        let mut out = Vec::with_capacity(b.insns.len());
        if b.insns.is_empty() {
            // Target of a conditional tail call.
            code.push(out);
            exits.push(ARGS);
            continue;
        }
        let bytes = bin.bytes_at(b.start, (b.end - b.start) as usize).unwrap_or(&[]);
        let mut dec = Decoder::with_ip(bin.arch.bitness(), bytes, b.start, DecoderOptions::NONE);
        let mut insn = Instruction::default();
        while dec.can_decode() && dec.ip() < b.end {
            dec.decode_out(&mut insn);
            out.push(effects(&insn, &mut factory));
        }
        let last = b.insns.last().map(|i| (i.flow, i.target, i.va));
        exits.push(match last {
            Some((Flow::Return, ..)) => RETURNS,
            Some((Flow::Jump, Some(t), _)) if !inside(t) => ARGS,
            // An indirect jump is a tail call, or one redec could not follow.
            Some((Flow::Jump, None, va)) if !dispatches.contains(&va) => ALL,
            _ => 0,
        });
        code.push(out);
    }

    let succ: Vec<Vec<usize>> = blocks
        .iter()
        .map(|b| b.succ.iter().filter_map(|s| at.get(s).copied()).collect())
        .collect();
    let gen_kill: Vec<(Set, Set)> = code
        .iter()
        .map(|insns| {
            insns.iter().rev().fold((0, 0), |(gen, kill), e| {
                ((gen & !e.kills) | e.uses, kill | e.kills)
            })
        })
        .collect();
    let mut live_in: Vec<Set> = vec![0; blocks.len()];
    let mut live_out = exits;
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..blocks.len()).rev() {
            for &s in &succ[i] {
                live_out[i] |= live_in[s];
            }
            let new = gen_kill[i].0 | (live_out[i] & !gen_kill[i].1)
                | if blocks[i].insns.is_empty() { live_out[i] } else { 0 };
            changed |= new != live_in[i];
            live_in[i] = new;
        }
    }

    // Instructions with a statement in the C, directly or through a value that
    // was moved into another statement.
    let mut shown: HashSet<u64> =
        d.lifted.blocks.iter().flat_map(|b| b.ips.iter().copied()).collect();
    for (from, to) in d.lifted.moved.iter().rev() {
        if shown.contains(to) {
            shown.insert(*from);
        }
    }
    let mut removed: HashMap<u64, Vec<&str>> = HashMap::new();
    let mut saved: HashSet<u64> = HashSet::new();
    for x in &d.lifted.dropped {
        if x.saved {
            saved.insert(x.ip);
            counts.saves_and_restores += 1;
        } else {
            removed.entry(x.ip).or_default().push(&x.reg);
        }
    }

    let mut losses = Vec::new();
    for (i, insns) in code.iter().enumerate() {
        let mut live = live_out[i];
        for e in insns.iter().rev() {
            counts.instructions += 1;
            let wanted = e.writes & live;
            if (e.writes_memory || wanted != 0) && !saved.contains(&e.ip) {
                counts.live_writes += 1;
                let gone = removed.get(&e.ip).and_then(|regs| {
                    regs.iter().find(|r| (0..48).any(|n| wanted & (1 << n) != 0 && reg_text(1 << n) == **r))
                });
                let loss = if let Some(r) = gone {
                    Some((r.to_string(), Reason::Removed))
                } else if !shown.contains(&e.ip) {
                    let what = if e.writes_memory { "memory".into() } else { reg_text(wanted) };
                    Some((what, Reason::NotLifted))
                } else {
                    None
                };
                if let Some((what, reason)) = loss {
                    losses.push(Loss {
                        function: d.va,
                        ip: e.ip,
                        text: insn_text(bin, e.ip),
                        what,
                        reason,
                    });
                }
            } else if removed.contains_key(&e.ip) {
                counts.dead_writes += 1;
            }
            live = (live & !e.kills) | e.uses;
        }
    }
    losses.sort_by_key(|l| l.ip);
    counts.functions += 1;
    counts.lost_writes += losses.len();
    counts.functions_with_losses += !losses.is_empty() as usize;
    losses
}

fn insn_text(bin: &Binary, ip: u64) -> String {
    let Some(bytes) = bin.bytes_at(ip, 15) else {
        return String::new();
    };
    let insn = Decoder::with_ip(bin.arch.bitness(), bytes, ip, DecoderOptions::NONE).decode();
    let mut text = String::new();
    NasmFormatter::new().format(&insn, &mut text);
    text
}

/// Check every function.
pub fn run(prog: &Program) -> AccountReport {
    let t0 = std::time::Instant::now();
    let parts: Vec<(AccountStats, Vec<Loss>)> = prog
        .funcs
        .par_iter()
        .map(|f| {
            let mut counts = AccountStats::default();
            let losses = check(&prog.bin, &prog.decompile(f), &mut counts);
            (counts, losses)
        })
        .collect();
    let mut r = AccountReport::default();
    for (c, losses) in parts {
        let s = &mut r.stats;
        s.functions += c.functions;
        s.instructions += c.instructions;
        s.live_writes += c.live_writes;
        s.lost_writes += c.lost_writes;
        s.functions_with_losses += c.functions_with_losses;
        s.dead_writes += c.dead_writes;
        s.saves_and_restores += c.saves_and_restores;
        r.losses.extend(losses);
    }
    r.stats.seconds = t0.elapsed().as_secs_f64();
    r
}
