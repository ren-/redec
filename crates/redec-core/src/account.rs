//! Accounting check: every register or memory write in the machine code must
//! show up in the C, or be dead. It decodes the function again and computes
//! liveness on the instructions themselves, so it does not rely on the lifter
//! or the cleanup passes being right.
//!
//! The calling convention it assumes is careful: a call reads every argument
//! register its callee is not known to ignore, a tail call reads all eight,
//! and a return reads rax and xmm0.

use crate::clobber::{self, gpr, reg_bit, xmm, ClobberCache, Set};
use crate::disasm::Flow;
use crate::ir::{Stmt, FLOAT};
use crate::lift::through_guard;
use crate::loader::Binary;
use crate::program::Program;
use crate::stack::{self, SpState};
use crate::DecompiledFunction;
use iced_x86::{
    Decoder, DecoderOptions, Formatter, Instruction, InstructionInfoFactory, Mnemonic, NasmFormatter,
    FlowControl, OpAccess, OpKind, Register, RflagsBits,
};
use serde::Serialize;
use std::collections::{HashMap, HashSet};

const RSP: Set = gpr(4);
/// Bits 48..64: everything above the low byte of a GPR, tracked on its own.
const UPPER: u32 = 48;
const ALL: Set = Set::MAX;
const ARGS: Set = with_upper(ARG_REGS);
const RETURNS: Set = with_upper(gpr(0) | xmm(0));
const ARG_REGS: Set =
    gpr(1) | gpr(2) | gpr(8) | gpr(9) | xmm(0) | xmm(1) | xmm(2) | xmm(3);

/// The flags conditions read.
const STATUS: u32 = RflagsBits::OF | RflagsBits::SF | RflagsBits::ZF | RflagsBits::CF | RflagsBits::PF;

const fn with_upper(s: Set) -> Set {
    s | (s & 0xffff) << UPPER
}

fn is_low_byte(r: Register) -> bool {
    use Register::*;
    r.is_gpr8() && !matches!(r, AH | BH | CH | DH)
}

/// The bits an access to `r` touches.
fn access_bits(r: Register) -> Set {
    if is_low_byte(r) {
        reg_bit(r)
    } else {
        with_upper(reg_bit(r))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Reason {
    /// No statement comes from this instruction.
    NotLifted,
    /// The cleanup removed it although something reads the value.
    Removed,
    /// The C stores fewer bytes.
    Narrower,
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
    /// Bytes of a plain store to memory.
    stored: usize,
    /// Does nothing but write registers, so it is dead when they are.
    pure: bool,
}

impl Effects {
    /// Live registers before this instruction, given those after it.
    fn before(&self, live: Set) -> Set {
        if self.pure && self.writes & live == 0 {
            live
        } else {
            (live & !self.kills) | self.uses
        }
    }
}

fn reg_text(bit: Set) -> String {
    const GPR: [&str; 16] = [
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
        "r13", "r14", "r15",
    ];
    match bit.trailing_zeros() as usize {
        n @ 0..=15 => GPR[n].into(),
        n @ 48.. => GPR[n - 48].into(),
        n => format!("xmm{}", n - 16),
    }
}

/// Scalar conversions leave the upper lanes of the destination as they were. The
/// C has no lanes, so that is not counted as a read of the old value.
fn keeps_only_upper_lanes(insn: &Instruction) -> bool {
    use Mnemonic::*;
    matches!(insn.mnemonic(), Cvtsi2ss | Cvtsi2sd | Cvtss2sd | Cvtsd2ss)
}

fn effects(
    bin: &Binary,
    insn: &Instruction,
    stack: &SpState,
    cache: Option<&ClobberCache>,
    factory: &mut InstructionInfoFactory,
) -> Effects {
    let mut e = Effects {
        ip: insn.ip(),
        uses: 0,
        kills: 0,
        writes: 0,
        writes_memory: false,
        stored: 0,
        pure: false,
    };
    let is_call = insn.is_call_near() || insn.is_call_near_indirect();
    let info = factory.info(insn);
    for u in info.used_registers() {
        let r = u.register();
        let bit = access_bits(r);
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
            if always && (is_low_byte(r) || !(r.is_gpr8() || r.is_gpr16())) {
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
    // An address the stack analysis knows is printed as a named slot, so its
    // base register is not needed.
    if stack.offset(insn.memory_base()).is_some() {
        let base = reg_bit(insn.memory_base());
        let elsewhere = (0..insn.op_count()).any(|i| {
            insn.op_kind(i) == OpKind::Register
                && reg_bit(insn.op_register(i)) == base
                && info.op_access(i) != OpAccess::Write
        });
        if !elsewhere && reg_bit(insn.memory_index()) != base {
            e.uses &= !with_upper(base);
        }
    }
    // `sbb r, r` is minus the carry flag, whatever r was.
    if insn.mnemonic() == Mnemonic::Sbb
        && insn.op1_kind() == OpKind::Register
        && insn.op0_kind() == OpKind::Register
        && insn.op0_register() == insn.op1_register()
    {
        e.uses = 0;
        e.kills |= access_bits(insn.op0_register());
    }
    // The same goes for setting rsp itself.
    if insn.op0_kind() == OpKind::Register && reg_bit(insn.op0_register()) == RSP {
        let mut next = stack.clone();
        next.step(insn, factory);
        if next.sp.is_some() {
            e.uses = 0;
        }
    }
    let info = factory.info(insn);
    e.writes_memory = !is_call
        && info.used_memory().iter().any(|m| {
            matches!(
                m.access(),
                OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
            )
        });
    if e.writes_memory && insn.op0_kind() == OpKind::Memory {
        e.stored = insn.memory_size().size();
    }
    e.pure = !is_call
        && !e.writes_memory
        && e.writes != 0
        && e.writes & RSP == 0
        && insn.rflags_modified() == 0
        && insn.flow_control() == FlowControl::Next;
    if is_call {
        let callee = match insn.is_call_near() {
            true => clobber::callee(bin, insn.near_branch_target(), cache),
            false => clobber::Callee::UNKNOWN,
        };
        if through_guard(bin, insn) {
            e.uses |= access_bits(Register::RAX);
        }
        e.uses |= match callee.cookie_check {
            true => with_upper(gpr(1)),
            false => with_upper(clobber::arg_set(callee.reads | callee.may_read)),
        };
        e.kills = with_upper(callee.clobbers);
        e.writes = 0;
    }
    e.writes &= !with_upper(RSP);
    e
}

/// What the machine code writes that the C does not show. `counts` receives the
/// totals.
pub fn check(
    bin: &Binary,
    d: &DecompiledFunction,
    cache: Option<&ClobberCache>,
    counts: &mut AccountStats,
) -> Vec<Loss> {
    let mut factory = InstructionInfoFactory::new();
    let stack_at = stack::analyze(bin, &d.cfg);
    let blocks = &d.cfg.blocks;
    let at: HashMap<u64, usize> = blocks.iter().enumerate().map(|(i, b)| (b.start, i)).collect();
    let inside = |t: u64| at.get(&t).is_some_and(|&i| !blocks[i].insns.is_empty());
    let dispatches: HashSet<u64> = d.cfg.switches.iter().map(|s| s.dispatch).collect();
    // A jump table prints as a switch on its index, without the address arithmetic.
    let table_reads: HashSet<u64> = d.cfg.switches.iter().map(|s| s.load).collect();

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
        let mut sp = stack_at.get(&b.start).cloned().unwrap_or_else(SpState::unknown);
        let mut end_sp = None;
        // A compare that no condition has read yet.
        let mut compare: Option<usize> = None;
        while dec.can_decode() && dec.ip() < b.end {
            dec.decode_out(&mut insn);
            out.push(effects(bin, &insn, &sp, cache, &mut factory));
            if let Some(e) = out.last_mut() {
                if dispatches.contains(&e.ip) {
                    e.uses = 0;
                } else if table_reads.contains(&e.ip) {
                    e.uses = access_bits(insn.memory_index());
                }
            }
            // One whose flags are overwritten unread does nothing.
            if insn.rflags_read() & STATUS != 0 {
                compare = None;
            } else if insn.rflags_modified() & STATUS == STATUS
                || matches!(insn.flow_control(), FlowControl::Call | FlowControl::IndirectCall | FlowControl::Return)
            {
                if let Some(i) = compare.take() {
                    out[i].uses = 0;
                }
            }
            if matches!(insn.mnemonic(), Mnemonic::Cmp | Mnemonic::Test) {
                compare = Some(out.len() - 1);
            }
            // Computing the target of a jump table is part of the switch.
            if let Some(d) = out.last().filter(|e| dispatches.contains(&e.ip)) {
                let target = access_bits(insn.op0_register());
                let from = out.iter().rposition(|e| table_reads.contains(&e.ip)).unwrap_or(out.len());
                debug_assert_eq!(d.ip, insn.ip());
                for e in out.iter_mut().skip(from + 1) {
                    if e.writes != 0 && e.writes & !target == 0 {
                        e.uses = 0;
                    }
                }
            }
            end_sp = sp.sp;
            sp.step(&insn, &mut factory);
        }
        let guard = if through_guard(bin, &insn) { access_bits(Register::RAX) } else { 0 };
        let last = b.insns.last().map(|i| (i.flow, i.target, i.va));
        // With the frame gone, an indirect jump is a tail call.
        let framed = end_sp != Some(0);
        exits.push(match last {
            Some((Flow::Jump, None, va)) if !framed && !dispatches.contains(&va) => ARGS | guard,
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
    let mut live_in: Vec<Set> = vec![0; blocks.len()];
    let mut live_out = exits;
    let mut stale = vec![true; blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..blocks.len()).rev() {
            for &s in &succ[i] {
                let more = live_out[i] | live_in[s];
                stale[i] |= more != live_out[i];
                live_out[i] = more;
            }
            if !std::mem::take(&mut stale[i]) {
                continue;
            }
            let new = code[i].iter().rev().fold(live_out[i], |live, e| e.before(live));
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
    // Bytes the store statements of an instruction write.
    let mut stored: HashMap<u64, usize> = HashMap::new();
    for (s, ip) in d.lifted.blocks.iter().flat_map(|b| b.stmts.iter().zip(&b.ips)) {
        if let Stmt::Store { size, .. } = s {
            let known = crate::emit::ctype(*size) != "void";
            *stored.entry(*ip).or_default() += if known { (size & !FLOAT) as usize } else { 0 };
        }
    }
    let absorbed: HashSet<u64> = d.lifted.absorbed.iter().copied().collect();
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
                    regs.iter().find(|r| (0..64).any(|n| wanted & (1 << n) != 0 && reg_text(1 << n) == **r))
                });
                let loss = if absorbed.contains(&e.ip) {
                    None
                } else if let Some(r) = gone {
                    Some((r.to_string(), Reason::Removed))
                } else if !shown.contains(&e.ip) {
                    let what = if e.writes_memory { "memory".into() } else { reg_text(wanted) };
                    Some((what, Reason::NotLifted))
                } else if let Some(&n) = stored.get(&e.ip).filter(|&&n| n < e.stored) {
                    Some((format!("memory, {n} of {} bytes", e.stored), Reason::Narrower))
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
            live = e.before(live);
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
    let parts: Vec<(AccountStats, Vec<Loss>)> = crate::pool::map(&prog.funcs, |f| {
        let mut counts = AccountStats::default();
        let losses = check(&prog.bin, &prog.decompile(f), prog.resolver().clobbers, &mut counts);
        (counts, losses)
    });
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
