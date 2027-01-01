//! x86/x64 -> IR lifter. Re-decodes each instruction with iced-x86 to read its
//! structured operands, then produces readability-oriented IR statements. It
//! recovers branch conditions from the most recent flag-setting instruction
//! (see [`crate::flags`]), also when it sits in the only predecessor block.

use crate::cfg::{Cfg, SwitchTable};
use crate::clobber::{self, Callee, ClobberCache};
use crate::dataflow::{canon, collect_regs, key, reg_bytes, subst_stmt};
use crate::flags::{self, typed, Capture, Flags, Kind};
use crate::ir::{BinOp, Expr, Stmt, UnOp, FLOAT};
use crate::loader::Binary;
use crate::resolve::Resolver;
use crate::stack::{self, SpState};
use iced_x86::{
    ConditionCode, Decoder, DecoderOptions, Instruction, InstructionInfoFactory, MemorySize, Mnemonic,
    OpAccess, OpKind,
    Register,
};
use serde::Serialize;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

/// Holds a jump table's index from the table read until the dispatch, since the
/// read often overwrites the index register.
const SWITCH_INDEX: &str = "switch_index";
/// Temporary for a divide/multiply operand the result registers would clobber.
const WIDE_SRC: &str = "wide_src";
/// Copy of the upper half of a wide dividend.
const WIDE_HI: &str = "wide_high";
const ALL_GPRS: [&str; 15] = [
    "rax", "rcx", "rdx", "rbx", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14",
    "r15",
];

#[derive(Clone, Debug, Serialize)]
pub struct LiftedBlock {
    pub start: u64,
    pub stmts: Vec<Stmt>,
    /// The instruction each statement came from, parallel to `stmts`.
    #[serde(skip)]
    pub ips: Vec<u64>,
    pub succ: Vec<u64>,
}

impl LiftedBlock {
    /// Keep the statements `keep` accepts, with their instruction addresses.
    pub fn retain(&mut self, mut keep: impl FnMut(&Stmt, u64) -> bool) {
        let ips = &self.ips;
        let mut i = 0;
        let kept: Vec<bool> = self
            .stmts
            .iter()
            .map(|s| {
                i += 1;
                keep(s, ips[i - 1])
            })
            .collect();
        let mut i = 0;
        self.stmts.retain(|_| {
            i += 1;
            kept[i - 1]
        });
        let mut i = 0;
        self.ips.retain(|_| {
            i += 1;
            kept[i - 1]
        });
    }
}

/// A statement the cleanup removed without printing its value anywhere.
#[derive(Clone, Debug)]
pub struct Dropped {
    pub ip: u64,
    /// The register it wrote (or saved), canonical.
    pub reg: String,
    /// Part of a callee-saved register's save and restore.
    pub saved: bool,
}

/// Which register carries the return value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum RetKind {
    #[default]
    Void,
    Int,
    Float,
    /// Both rax and xmm0 hold a value nothing else uses.
    Either,
}

#[derive(Clone, Debug, Serialize)]
pub struct LiftedFunction {
    pub va: u64,
    pub blocks: Vec<LiftedBlock>,
    /// Convention registers live at entry (filled in by dataflow).
    pub params: Vec<String>,
    pub ret: RetKind,
    /// (from, to): the value computed at `from` was moved into the statement of
    /// the instruction at `to`.
    #[serde(skip)]
    pub moved: Vec<(u64, u64)>,
    #[serde(skip)]
    pub dropped: Vec<Dropped>,
    /// Remarks about the result that are not gaps in it.
    #[serde(skip)]
    pub notes: Vec<String>,
    /// Instructions whose effect another statement states, like the `cdq` of a
    /// signed division.
    #[serde(skip)]
    pub absorbed: Vec<u64>,
    /// What could not be determined for this function.
    pub limitations: Vec<String>,
}

struct LiftCtx<'a> {
    bin: &'a Binary,
    state: SpState,
    /// Blocks that belong to this function.
    inside: &'a HashSet<u64>,
    switches: &'a HashMap<u64, &'a SwitchTable>,
    /// Table-read instruction -> index register.
    loads: &'a HashMap<u64, &'a str>,
    factory: RefCell<InstructionInfoFactory>,
    limitations: RefCell<Vec<String>>,
    clobbers: Option<&'a ClobberCache>,
}

impl LiftCtx<'_> {
    fn callee(&self, va: u64) -> Callee {
        clobber::callee(self.bin, va, self.clobbers)
    }

    fn tracks_stack(&self) -> bool {
        self.bin.arch.bitness() == 64
    }

    /// (registers written, registers read) by an instruction, RSP/RIP excluded.
    fn reg_effects(&self, insn: &Instruction) -> (Vec<String>, Vec<String>) {
        let mut factory = self.factory.borrow_mut();
        let (mut defs, mut uses) = (Vec::new(), Vec::new());
        for u in factory.info(insn).used_registers() {
            let raw = u.register();
            let r = if raw.is_gpr() { raw.full_register() } else { raw };
            if r == Register::RSP || r == Register::RIP {
                continue;
            }
            let Some(name) = reg_name(r) else { continue };
            // An 8- or 16-bit write keeps the rest of the register.
            if (raw.is_gpr8() || raw.is_gpr16())
                && matches!(u.access(), OpAccess::Write | OpAccess::CondWrite)
            {
                uses.push(name.clone());
            }
            match u.access() {
                OpAccess::Read | OpAccess::CondRead => uses.push(name),
                OpAccess::Write => defs.push(name),
                OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                    uses.push(name.clone());
                    defs.push(name);
                }
                _ => {}
            }
        }
        (defs, uses)
    }
}

/// rdx holds the sign or zero extension of rax, as set up for a division.
#[derive(Clone, Copy)]
struct Extended {
    signed: bool,
    size: u8,
    ip: u64,
}

pub fn lift_function(bin: &Binary, graph: &Cfg, res: &Resolver) -> LiftedFunction {
    let bitness = bin.arch.bitness();
    let ret_reg = if bin.arch.pointer_size() == 8 { "rax" } else { "eax" };
    let mut blocks: Vec<LiftedBlock> = Vec::new();
    let mut absorbed: Vec<u64> = Vec::new();

    let sp_map = stack::analyze(bin, graph);
    let inside: HashSet<u64> = graph
        .blocks
        .iter()
        .filter(|b| !b.insns.is_empty())
        .map(|b| b.start)
        .collect();
    let switches: HashMap<u64, &SwitchTable> =
        graph.switches.iter().map(|s| (s.dispatch, s)).collect();
    let loads: HashMap<u64, &str> = graph
        .switches
        .iter()
        .map(|s| (s.load, s.index.as_str()))
        .collect();
    let mut ctx = LiftCtx {
        bin,
        state: SpState::unknown(),
        inside: &inside,
        switches: &switches,
        loads: &loads,
        factory: RefCell::new(InstructionInfoFactory::new()),
        limitations: RefCell::new(graph.limitations.clone()),
        clobbers: res.clobbers,
    };

    // Visit each block after the ones that lead to it, loops aside, so the flags
    // they leave are known.
    let (order, preds) = visit_order(graph);
    let mut lifted: Vec<Option<LiftedBlock>> = (0..graph.blocks.len()).map(|_| None).collect();
    let mut exit_flags: Vec<Option<Flags>> = vec![None; graph.blocks.len()];
    let mut joins: Vec<Join> = Vec::new();

    for at in order {
        let b = &graph.blocks[at];
        let mut stmts = Vec::new();
        let mut ips: Vec<u64> = Vec::new();

        if b.insns.is_empty() {
            // Target of a conditional tail call.
            push_tail_call(
                &mut stmts,
                Expr::Imm(b.start as i64),
                bin.symbol_name(b.start).map(|s| s.to_string()),
                ret_reg,
                clobber::callee(bin, b.start, res.clobbers),
            );
            ips.resize(stmts.len(), b.start);
        } else {
            let len = (b.end - b.start) as usize;
            let Some(bytes) = bin.bytes_at(b.start, len) else {
                continue;
            };
            ctx.state = sp_map
                .get(&b.start)
                .cloned()
                .unwrap_or_else(SpState::unknown);
            let mut flags = match preds[at].as_slice() {
                [] => None,
                [p] => exit_flags[*p].clone().map(|mut f| {
                    f.ordered |= nan_ruled_out(bin, &graph.blocks[*p], b.start);
                    f
                }),
                _ if at == 0 => None,
                several => Some(Flags::joined(several.to_vec(), at)),
            };
            let mut extended: Option<Extended> = None;
            let mut dec = Decoder::with_ip(bitness, bytes, b.start, DecoderOptions::NONE);
            let mut insn = Instruction::default();
            while dec.can_decode() && dec.ip() < b.end {
                dec.decode_out(&mut insn);
                if let Some(index) = ctx.loads.get(&insn.ip()) {
                    stmts.push(Stmt::Assign {
                        dst: Expr::reg(SWITCH_INDEX),
                        src: Expr::reg(*index),
                    });
                    ips.push(insn.ip());
                }
                let cond = flags.as_ref().and_then(|f| {
                    let cc = condition_of(&insn);
                    if cc == ConditionCode::None {
                        return None;
                    }
                    let Kind::Join(preds) = &f.kind else {
                        let mut captures = Vec::new();
                        let cond = f.cond(cc, &mut captures)?;
                        for c in captures {
                            if f.block == at {
                                place(&mut stmts, &mut ips, f.ip, c);
                            } else if let Some(p) = &mut lifted[f.block] {
                                place(&mut p.stmts, &mut p.ips, f.ip, c);
                            }
                        }
                        return Some(cond);
                    };
                    let var = format!("cond_{:x}", insn.ip());
                    joins.push(Join { preds: preds.clone(), cc, var: var.clone(), at });
                    Some(Expr::Reg(var))
                });
                let before = stmts.len();
                let divided = divide_extended(&ctx, &insn, extended, &mut stmts);
                if divided {
                    absorbed.extend(extended.map(|e| e.ip));
                } else {
                    lift_insn(&ctx, &insn, ret_reg, cond, &mut stmts);
                }
                ips.resize(stmts.len(), insn.ip());
                flags = next_flags(&ctx, &insn, at, &stmts[before..], flags);
                extended = next_extended(&ctx, &insn, extended);
                let LiftCtx { state, factory, .. } = &mut ctx;
                state.step(&insn, factory.get_mut());
            }
            exit_flags[at] = flags;
        }
        lifted[at] = Some(LiftedBlock {
            start: b.start,
            stmts,
            ips,
            succ: b.succ.clone(),
        });
    }
    for j in &joins {
        resolve_join(j, &exit_flags, &mut lifted);
    }
    if joins.iter().any(|j| lifted.iter().flatten().any(|b| b.stmts.iter().any(|s| states_unknown(s, &j.var)))) {
        ctx.limitations.borrow_mut().push(UNKNOWN_NOTE.into());
    }
    for mut b in lifted.into_iter().flatten() {
        for s in &mut b.stmts {
            resolve_stmt(s, res);
        }
        blocks.push(b);
    }

    let mut limitations = ctx.limitations.into_inner();
    limitations.sort();
    limitations.dedup();
    LiftedFunction {
        va: graph.func_va,
        blocks,
        params: Vec::new(),
        ret: RetKind::Int,
        moved: Vec::new(),
        dropped: Vec::new(),
        absorbed,
        notes: Vec::new(),
        limitations,
    }
}

/// Block indices in reverse postorder, and the predecessors of each block.
fn visit_order(graph: &Cfg) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = graph.blocks.len();
    let at: HashMap<u64, usize> =
        graph.blocks.iter().enumerate().map(|(i, b)| (b.start, i)).collect();
    let succ: Vec<Vec<usize>> = graph
        .blocks
        .iter()
        .map(|b| b.succ.iter().filter_map(|s| at.get(s).copied()).collect())
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, next) in succ.iter().enumerate() {
        for &t in next {
            if !preds[t].contains(&i) {
                preds[t].push(i);
            }
        }
    }
    let mut order = Vec::with_capacity(n);
    let mut seen = vec![false; n];
    for root in (0..n).rev().chain([0]) {
        // Roots other than the entry only matter for unreachable blocks.
        if seen[root] || (root != 0 && !preds[root].is_empty()) {
            continue;
        }
        seen[root] = true;
        let mut work = vec![(root, 0)];
        while let Some((i, k)) = work.last_mut() {
            match succ[*i].get(*k) {
                Some(&t) => {
                    *k += 1;
                    if !std::mem::replace(&mut seen[t], true) {
                        work.push((t, 0));
                    }
                }
                None => {
                    order.push(*i);
                    work.pop();
                }
            }
        }
    }
    order.extend((0..n).filter(|&i| !seen[i]));
    order.reverse();
    (order, preds)
}

/// A condition on flags that several blocks may have set. Each of them stores
/// its own version in `var`, which the instruction in block `at` reads.
struct Join {
    preds: Vec<usize>,
    cc: ConditionCode,
    var: String,
    at: usize,
}

const UNKNOWN_NOTE: &str = "conditions printed as __unknown(...) could not be proven";

fn states_unknown(s: &Stmt, var: &str) -> bool {
    matches!(s, Stmt::Assign { dst: Expr::Reg(r), src: Expr::Raw(_) } if r == var)
}

fn unknown_text(cc: ConditionCode) -> Expr {
    Expr::Raw(format!("__unknown(\"{cc:?}\")"))
}

fn resolve_join(j: &Join, exit_flags: &[Option<Flags>], lifted: &mut [Option<LiftedBlock>]) {
    // Blocks that end with their own flags, looking through nested joins.
    let mut seen: Vec<usize> = Vec::new();
    let mut ends: Vec<(usize, Option<&Flags>)> = Vec::new();
    let mut work = j.preds.clone();
    while let Some(p) = work.pop() {
        if seen.contains(&p) {
            continue;
        }
        seen.push(p);
        match exit_flags[p].as_ref() {
            // The variable set before the inner join is still right after it.
            Some(Flags { kind: Kind::Join(more), .. }) if seen.len() < 64 => work.extend(more),
            Some(Flags { kind: Kind::Join(_), .. }) => ends.push((p, None)),
            f => ends.push((p, f)),
        }
    }
    let mut stated = Vec::new();
    for (p, f) in ends {
        let mut captures = Vec::new();
        let cond = f.and_then(|f| f.cond(j.cc, &mut captures));
        stated.push((p, f.map_or((p, 0), |f| (f.block, f.ip)), cond, captures));
    }
    let var = Expr::reg(j.var.clone());
    if stated.iter().all(|s| s.2.is_none()) {
        if let Some(b) = &mut lifted[j.at] {
            let unknown = unknown_text(j.cc);
            b.stmts.iter_mut().for_each(|s| subst_stmt(s, &j.var, &unknown, &j.var));
        }
        return;
    }
    for (p, (block, set_at), cond, captures) in stated {
        for c in captures {
            if let Some(b) = &mut lifted[block] {
                place(&mut b.stmts, &mut b.ips, set_at, c);
            }
        }
        let Some(b) = &mut lifted[p] else { continue };
        let last = b.ips.last().copied().unwrap_or(b.start);
        let ends_in_jump = matches!(
            b.stmts.last(),
            Some(Stmt::Branch { .. } | Stmt::Goto(_) | Stmt::Switch { .. })
        );
        let i = b.stmts.len() - ends_in_jump as usize;
        let src = cond.unwrap_or_else(|| unknown_text(j.cc));
        b.stmts.insert(i, Stmt::Assign { dst: var.clone(), src });
        b.ips.insert(i, last);
    }
}

/// Does leaving `b` for `to` mean that a jp at its end found no NaN?
fn nan_ruled_out(bin: &Binary, b: &crate::cfg::BasicBlock, to: u64) -> bool {
    let Some(last) = b.insns.last() else {
        return false;
    };
    let bytes = bin.bytes_at(last.va, 15).unwrap_or(&[]);
    let insn = Decoder::with_ip(bin.arch.bitness(), bytes, last.va, DecoderOptions::NONE).decode();
    match insn.mnemonic() {
        Mnemonic::Jp => last.target != Some(to),
        Mnemonic::Jnp => last.target == Some(to),
        _ => false,
    }
}

/// Insert a copy right before or after the statements of the instruction at `ip`.
fn place(stmts: &mut Vec<Stmt>, ips: &mut Vec<u64>, ip: u64, c: Capture) {
    let s = Stmt::Assign { dst: Expr::Reg(c.dst), src: c.src };
    let at = if c.after {
        ips.partition_point(|&x| x <= ip)
    } else {
        ips.partition_point(|&x| x < ip)
    };
    let near = if c.after { at.checked_sub(1) } else { Some(at) };
    if near.and_then(|i| stmts.get(i)) == Some(&s) {
        return;
    }
    stmts.insert(at, s);
    ips.insert(at, ip);
}

fn condition_of(insn: &Instruction) -> ConditionCode {
    match insn.mnemonic() {
        Mnemonic::Adc | Mnemonic::Sbb => ConditionCode::b,
        _ => insn.condition_code(),
    }
}

/// The flags after `insn`, given those before it.
fn next_flags(
    ctx: &LiftCtx,
    insn: &Instruction,
    block: usize,
    added: &[Stmt],
    flags: Option<Flags>,
) -> Option<Flags> {
    let stores = || {
        added
            .iter()
            .any(|s| matches!(s, Stmt::Store { .. } | Stmt::Call { .. } | Stmt::Asm { .. }))
    };
    // No function keeps the flags for its caller.
    if insn.is_call_near() || insn.is_call_near_indirect() {
        return None;
    }
    if insn.rflags_modified() == 0 {
        let mut f = flags?;
        f.touch(&ctx.reg_effects(insn).0, stores());
        return Some(f);
    }
    let kind = flag_source(ctx, insn)?;
    let size = match insn.op0_kind() {
        OpKind::Register => insn.op0_register().size() as u8,
        _ => mem_size_bytes(insn),
    };
    let own = ctx.reg_effects(insn).0.iter().map(|r| key(r).to_string()).collect();
    Some(Flags {
        ip: insn.ip(),
        block,
        kind,
        size,
        own,
        own_mem: stores(),
        later: Vec::new(),
        later_mem: false,
        ordered: false,
    })
}

fn flag_source(ctx: &LiftCtx, insn: &Instruction) -> Option<Kind> {
    use Mnemonic::*;
    let m = insn.mnemonic();
    let op = |i| operand_expr(ctx, insn, i);
    let bin = |op, l: Expr, r: Expr| Expr::Bin { op, l: Box::new(l), r: Box::new(r) };
    Some(match m {
        Cmp => Kind::Sub { a: op(0), b: op(1), res: None, carry: true },
        Sub => Kind::Sub { a: op(0), b: op(1), res: Some(op(0)), carry: true },
        Dec => Kind::Sub { a: op(0), b: Expr::Imm(1), res: Some(op(0)), carry: false },
        Neg => Kind::Sub { a: Expr::Imm(0), b: op(0), res: Some(op(0)), carry: true },
        Add => Kind::Add { a: op(0), b: op(1), res: op(0), carry: true },
        Inc => Kind::Add { a: op(0), b: Expr::Imm(1), res: op(0), carry: false },
        Test => {
            let (a, b) = (op(0), op(1));
            let val = if a == b { a } else { bin(BinOp::And, a, b) };
            Kind::Logic { val, after: false }
        }
        And | Or | Xor | Andn => Kind::Logic { val: op(0), after: true },
        Adc | Sbb => Kind::Value { res: op(0), cf: None },
        Shl | Shr | Sar => {
            let bits = match insn.op0_kind() {
                OpKind::Register => insn.op0_register().size() as i64 * 8,
                _ => mem_size_bytes(insn) as i64 * 8,
            };
            // A count of zero, possible with cl, leaves the flags as they were.
            if !matches!(insn.op1_kind(), OpKind::Immediate8) {
                return None;
            }
            let n = insn.immediate8() as i64 & if bits == 64 { 63 } else { 31 };
            if n == 0 || n > bits {
                return None;
            }
            let bit = if m == Shl { bits - n } else { n - 1 };
            let cf = bin(BinOp::And, bin(BinOp::Shr, op(0), Expr::Imm(bit)), Expr::Imm(1));
            Kind::Value { res: op(0), cf: Some(cf) }
        }
        Bt if insn.op0_kind() == OpKind::Register => {
            let bits = insn.op0_register().size() as i64 * 8;
            let n = match op(1) {
                Expr::Imm(n) => Expr::Imm(n & (bits - 1)),
                e => bin(BinOp::And, e, Expr::Imm(bits - 1)),
            };
            Kind::Carry { cf: bin(BinOp::And, bin(BinOp::Shr, op(0), n), Expr::Imm(1)) }
        }
        Mul | Imul if op0_size(insn) >= 4 => {
            let (acc, hi) = wide_pair(op0_size(insn));
            let (a, b) = match insn.op_count() {
                1 => (Expr::reg(acc), op(0)),
                2 => (op(0), op(1)),
                _ => (op(1), op(2)),
            };
            Kind::Mul { a, b, high: (m == Mul).then(|| Expr::reg(hi)) }
        }
        Bsf | Bsr | Popcnt => Kind::Zero { src: op(1) },
        Comiss | Ucomiss | Comisd | Ucomisd | Vcomiss | Vucomiss | Vcomisd | Vucomisd => {
            Kind::Float { a: op(0), b: op(1) }
        }
        _ => return None,
    })
}

fn next_extended(ctx: &LiftCtx, insn: &Instruction, old: Option<Extended>) -> Option<Extended> {
    use Mnemonic::*;
    let ip = insn.ip();
    let zeroes_rdx = insn.op0_kind() == OpKind::Register
        && insn.op0_register().full_register() == Register::RDX
        && insn.op0_register().size() >= 4
        && match insn.mnemonic() {
            Xor => insn.op1_kind() == OpKind::Register && insn.op1_register() == insn.op0_register(),
            Mov => !matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory) && insn.immediate(1) == 0,
            _ => false,
        };
    match insn.mnemonic() {
        Cqo => return Some(Extended { signed: true, size: 8, ip }),
        Cdq => return Some(Extended { signed: true, size: 4, ip }),
        Cwd => return Some(Extended { signed: true, size: 2, ip }),
        _ if zeroes_rdx => return Some(Extended { signed: false, size: 8, ip }),
        _ => {}
    }
    let old = old?;
    let hit = ctx
        .reg_effects(insn)
        .0
        .iter()
        .any(|d| key(d) == "rdx" || (old.signed && key(d) == "rax"));
    (!hit).then_some(old)
}

/// (low, high) halves of the wide dividend or product for an operand size.
fn wide_pair(size: u8) -> (&'static str, &'static str) {
    match size {
        2 => ("ax", "dx"),
        4 => ("eax", "edx"),
        _ => ("rax", "rdx"),
    }
}

fn op0_size(insn: &Instruction) -> u8 {
    match insn.op0_kind() {
        OpKind::Register => insn.op0_register().size() as u8,
        _ => mem_size_bytes(insn),
    }
}

/// A division whose upper half only extends rax is an ordinary `/` and `%`.
fn divide_extended(
    ctx: &LiftCtx,
    insn: &Instruction,
    extended: Option<Extended>,
    out: &mut Vec<Stmt>,
) -> bool {
    let signed = match insn.mnemonic() {
        Mnemonic::Div => false,
        Mnemonic::Idiv => true,
        _ => return false,
    };
    let size = op0_size(insn);
    if size == 1 || !extended.is_some_and(|e| e.signed == signed && (!signed || e.size == size)) {
        return false;
    }
    let (acc, rem) = wide_pair(size);
    let src = stable_wide_src(operand_expr(ctx, insn, 0), rem, out);
    for (dst, op) in [(rem, BinOp::Rem), (acc, BinOp::Div)] {
        out.push(Stmt::Assign {
            dst: Expr::reg(dst),
            src: Expr::Bin {
                op,
                l: Box::new(typed(Expr::reg(acc), signed, size)),
                r: Box::new(typed(src.clone(), signed, size)),
            },
        });
    }
    true
}

/// `return target(...)`: a jump out of the function.
fn push_tail_call(out: &mut Vec<Stmt>, target: Expr, name: Option<String>, ret_reg: &str, callee: Callee) {
    out.push(Stmt::Call {
        target,
        name,
        ret: Some(Expr::reg(ret_reg)),
        args: Vec::new(),
        also: Vec::new(),
        extra: Vec::new(),
        sp: None,
        clobbers: callee.clobbers,
        reads: callee.reads,
        may_read: callee.may_read,
    });
    out.push(Stmt::Return(Some(Expr::reg(ret_reg))));
}

fn is_sse_movsd(insn: &Instruction) -> bool {
    insn.mnemonic() == Mnemonic::Movsd && (0..insn.op_count()).any(|i| {
        insn.op_kind(i) == OpKind::Register && insn.op_register(i).is_vector_register()
    })
}

/// `rep stos` / `rep movs`: the fill or copy, then what it leaves in the
/// registers (the direction flag is clear under the ABI).
fn push_string_op(ctx: &LiftCtx, m: Mnemonic, out: &mut Vec<Stmt>) {
    use Mnemonic::*;
    let (name, size) = match m {
        Stosb => ("memset", 1),
        Stosw => ("__stosw", 2),
        Stosd => ("__stosd", 4),
        Stosq => ("__stosq", 8),
        Movsb => ("memcpy", 1),
        Movsw => ("__movsw", 2),
        Movsd => ("__movsd", 4),
        _ => ("__movsq", 8),
    };
    let wide = ctx.bin.arch.pointer_size() == 8;
    let reg = |r64: &str, r32: &str| Expr::reg(if wide { r64 } else { r32 });
    let (di, si, cx) = (reg("rdi", "edi"), reg("rsi", "esi"), reg("rcx", "ecx"));
    let fill = matches!(m, Stosb | Stosw | Stosd | Stosq);
    let src = if fill {
        Expr::reg(match size {
            1 => "al",
            2 => "ax",
            4 => "eax",
            _ => "rax",
        })
    } else {
        si.clone()
    };
    out.push(Stmt::Call {
        target: di.clone(),
        name: Some(name.into()),
        ret: None,
        args: vec![di.clone(), src, cx.clone()],
        also: Vec::new(),
        extra: Vec::new(),
        sp: None,
        clobbers: 0,
        reads: 0,
        may_read: 0,
    });
    let bin = |op, l: Expr, r: Expr| Expr::Bin { op, l: Box::new(l), r: Box::new(r) };
    for p in if fill { vec![di] } else { vec![di, si] } {
        let bytes = if size == 1 { cx.clone() } else { bin(BinOp::Mul, cx.clone(), Expr::Imm(size)) };
        out.push(Stmt::Assign { dst: p.clone(), src: bin(BinOp::Add, p, bytes) });
    }
    out.push(Stmt::Assign { dst: cx, src: Expr::Imm(0) });
}

/// One-operand mul/imul: rdx:rax = rax * src.
fn push_widening_mul(ctx: &LiftCtx, insn: &Instruction, out: &mut Vec<Stmt>) {
    let size = op0_size(insn);
    let (acc, hi) = wide_pair(size);
    let high = match (insn.mnemonic() == Mnemonic::Imul, size) {
        (true, 8) => "__mulh",
        (true, _) => "__mulh32",
        (false, 8) => "__umulh",
        (false, _) => "__umulh32",
    };
    let src = stable_wide_src(operand_expr(ctx, insn, 0), hi, out);
    out.push(Stmt::Assign {
        dst: Expr::reg(hi),
        src: Expr::func(high, vec![Expr::reg(acc), src.clone()]),
    });
    out.push(Stmt::Assign {
        dst: Expr::reg(acc),
        src: Expr::Bin {
            op: BinOp::Mul,
            l: Box::new(Expr::reg(acc)),
            r: Box::new(src),
        },
    });
}

/// Keep an operand readable after `clobbered` is written.
fn stable_wide_src(src: Expr, clobbered: &str, out: &mut Vec<Stmt>) -> Expr {
    let mut regs = Vec::new();
    collect_regs(&src, &mut regs);
    if regs.iter().any(|r| canon(r) == canon(clobbered)) {
        out.push(Stmt::Assign {
            dst: Expr::reg(WIDE_SRC),
            src,
        });
        Expr::reg(WIDE_SRC)
    } else {
        src
    }
}

/// Rewrite address-valued constants into string literals, named globals, and
/// resolved call targets.
fn resolve_stmt(s: &mut Stmt, res: &Resolver) {
    match s {
        Stmt::Assign { dst, src } => {
            resolve_expr(dst, res);
            resolve_expr(src, res);
        }
        Stmt::Store { addr, src, .. } => {
            resolve_expr(addr, res);
            resolve_expr(src, res);
        }
        Stmt::Call {
            target, name, args, ..
        } => {
            if name.is_none() {
                // A direct call to a named address, or an indirect call through
                // an import slot (`call qword ptr [rip+x]`): in both cases the
                // constant address resolves to a known name.
                let slot = match target {
                    Expr::Imm(v) => Some(*v as u64),
                    Expr::Mem { addr, .. } => match addr.as_ref() {
                        Expr::Imm(v) => Some(*v as u64),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(v) = slot {
                    if let Some(n) = res.name_at(v) {
                        *name = Some(n.to_string());
                    }
                }
            }
            resolve_expr(target, res);
            for a in args {
                resolve_expr(a, res);
            }
        }
        Stmt::Branch { cond, .. } => resolve_expr(cond, res),
        Stmt::Switch { value, .. } => resolve_expr(value, res),
        Stmt::Return(Some(e)) => resolve_expr(e, res),
        _ => {}
    }
}

fn resolve_expr(e: &mut Expr, res: &Resolver) {
    match e {
        Expr::Imm(v) => {
            let a = *v as u64;
            if res.looks_like_addr(a) {
                if let Some(s) = res.string_at(a) {
                    *e = Expr::Str(s.to_string());
                } else if let Some(n) = res.name_at(a) {
                    *e = Expr::Sym(n.to_string());
                }
            }
        }
        Expr::Mem { addr, .. } => resolve_expr(addr, res),
        Expr::Bin { l, r, .. } => {
            resolve_expr(l, res);
            resolve_expr(r, res);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => resolve_expr(e, res),
        Expr::Ternary { cond, a, b } => {
            resolve_expr(cond, res);
            resolve_expr(a, res);
            resolve_expr(b, res);
        }
        Expr::Func { args, .. } => args.iter_mut().for_each(|a| resolve_expr(a, res)),
        _ => {}
    }
}

fn lift_insn(
    ctx: &LiftCtx,
    insn: &Instruction,
    ret_reg: &str,
    cond: Option<Expr>,
    out: &mut Vec<Stmt>,
) {
    use Mnemonic::*;
    let m = insn.mnemonic();

    // rep-prefixed string ops become memset/memcpy. Handled first so the string
    // `movsd` doesn't collide with the SSE scalar-double `movsd`.
    if insn.has_rep_prefix() || insn.has_repe_prefix() || insn.has_repne_prefix() {
        match m {
            Stosb | Stosw | Stosd | Stosq if insn.has_rep_prefix() => {
                push_string_op(ctx, m, out);
                return;
            }
            Movsb | Movsw | Movsd | Movsq if insn.has_rep_prefix() && !is_sse_movsd(insn) => {
                push_string_op(ctx, m, out);
                return;
            }
            _ => {}
        }
    }

    // Direct stack-pointer arithmetic is captured by the stack analysis.
    if ctx.tracks_stack()
        && matches!(m, Add | Sub | And | Lea | Mov)
        && insn.op0_kind() == OpKind::Register
        && insn.op0_register().full_register() == Register::RSP
    {
        let mut next = ctx.state.clone();
        next.step(insn, &mut ctx.factory.borrow_mut());
        if next.sp.is_some() {
            return;
        }
        // alloca, or aligning the frame: later rsp offsets count from here.
    }

    match m {
        // Between registers these replace only the lowest lane.
        Movss | Movsd
            if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register =>
        {
            let parts = vec![operand_expr(ctx, insn, 0), operand_expr(ctx, insn, 1)];
            out.push(set_op0(ctx, insn, Expr::func("__merge_low", parts)));
        }
        Mov | Movzx | Movss | Movsd | Movaps | Movups | Movapd | Movupd | Movdqa | Movdqu => {
            let src = operand_expr(ctx, insn, 1);
            out.push(set_op0(ctx, insn, src));
        }
        Movd | Movq => {
            // Between register files the bits move unchanged.
            let src = operand_expr(ctx, insn, 1);
            let vector = |i| insn.op_kind(i) == OpKind::Register && insn.op_register(i).is_vector_register();
            let gpr = |i| insn.op_kind(i) == OpKind::Register && insn.op_register(i).is_gpr();
            let src = match (vector(0) && gpr(1), gpr(0) && vector(1)) {
                (true, _) if m == Movq => Expr::func("__bits_to_double", vec![src]),
                (true, _) => Expr::func("__bits_to_float", vec![src]),
                (_, true) => Expr::func("__float_to_bits", vec![src]),
                _ => src,
            };
            out.push(set_op0(ctx, insn, src));
        }
        Movsx | Movsxd => {
            let from = operand_size(insn, 1);
            let src = operand_expr(ctx, insn, 1);
            out.push(set_op0(ctx, insn, sign_extended(src, from, op0_size(insn))));
        }
        Cdqe | Cwde | Cbw => {
            let (dst, src) = match m {
                Cdqe => ("rax", "eax"),
                Cwde => ("eax", "ax"),
                _ => ("ax", "al"),
            };
            out.push(Stmt::Assign {
                dst: Expr::reg(dst),
                src: sign_extended(Expr::reg(src), reg_bytes(src), reg_bytes(dst)),
            });
        }
        Cvtsi2ss | Cvtsi2sd => {
            let src = typed(operand_expr(ctx, insn, 1), true, operand_size(insn, 1));
            let to = if m == Cvtsi2ss { "(float)" } else { "(double)" };
            out.push(set_op0(ctx, insn, Expr::func(to, vec![src])));
        }
        Cvtss2sd | Cvtsd2ss => {
            let to = if m == Cvtsd2ss { "(float)" } else { "(double)" };
            out.push(set_op0(ctx, insn, Expr::func(to, vec![operand_expr(ctx, insn, 1)])));
        }
        Cvttss2si | Cvttsd2si => {
            let src = operand_expr(ctx, insn, 1);
            out.push(set_op0(ctx, insn, Expr::cast(true, op0_size(insn), src)));
        }
        Cvtss2si | Cvtsd2si => {
            let src = operand_expr(ctx, insn, 1);
            out.push(set_op0(ctx, insn, Expr::func("lrint", vec![src])));
        }
        // scalar float arithmetic: dst = dst OP src (no integer flags set)
        Addss | Addsd | Subss | Subsd | Mulss | Mulsd | Divss | Divsd => {
            let op = match m {
                Addss | Addsd => BinOp::Add,
                Subss | Subsd => BinOp::Sub,
                Mulss | Mulsd => BinOp::Mul,
                Divss | Divsd => BinOp::Div,
                _ => unreachable!(),
            };
            let dst = operand_expr(ctx, insn, 0);
            let rhs = operand_expr(ctx, insn, 1);
            out.push(set_op0(
                ctx, insn,
                Expr::Bin {
                    op,
                    l: Box::new(dst),
                    r: Box::new(rhs),
                },
            ));
        }
        Lea => {
            // destination = effective address (not dereferenced)
            let addr = mem_addr_expr(ctx, insn);
            out.push(Stmt::Assign {
                dst: operand_expr(ctx, insn, 0),
                src: addr,
            });
        }
        Add | Sub | And | Or | Shl | Shr | Sar | Andps | Andpd | Orps | Orpd => {
            let op = match m {
                Add => BinOp::Add,
                Sub => BinOp::Sub,
                And | Andps | Andpd => BinOp::And,
                Or | Orps | Orpd => BinOp::Or,
                Shl => BinOp::Shl,
                Shr => BinOp::Shr,
                Sar => BinOp::Sar,
                _ => unreachable!(),
            };
            let mut dst = operand_expr(ctx, insn, 0);
            let rhs = operand_expr(ctx, insn, 1);
            if let (Andps | Andpd, Some((_, true))) = (m, float_mask(ctx, insn)) {
                out.push(set_op0(ctx, insn, Expr::func("fabs", vec![dst])));
                return;
            }
            if matches!(m, Shr | Sar) {
                dst = typed(dst, m == Sar, op0_size(insn));
            }
            let value = Expr::Bin {
                op,
                l: Box::new(dst),
                r: Box::new(rhs),
            };
            out.push(set_op0(ctx, insn, value));
        }
        // imul: 1-op (rdx:rax = rax*src), 2-op (dst*=src), 3-op (dst=src*imm).
        Imul => {
            match insn.op_count() {
                0 | 1 if op0_size(insn) < 4 => push_asm(ctx, insn, out),
                0 | 1 => push_widening_mul(ctx, insn, out),
                2 => {
                    let dst = operand_expr(ctx, insn, 0);
                    let rhs = operand_expr(ctx, insn, 1);
                    out.push(set_op0(
                        ctx, insn,
                        Expr::Bin {
                            op: BinOp::Mul,
                            l: Box::new(dst),
                            r: Box::new(rhs),
                        },
                    ));
                }
                _ => out.push(set_op0(
                    ctx, insn,
                    Expr::Bin {
                        op: BinOp::Mul,
                        l: Box::new(operand_expr(ctx, insn, 1)),
                        r: Box::new(operand_expr(ctx, insn, 2)),
                    },
                )),
            }
        }
        // mul: unsigned rdx:rax = rax * src.
        Mul if op0_size(insn) < 4 => push_asm(ctx, insn, out),
        Mul => push_widening_mul(ctx, insn, out),
        // div/idiv: rdx:rax divided by the operand, quotient in rax, remainder
        // in rdx. The common case is in `divide_extended`.
        Div | Idiv if op0_size(insn) == 1 => push_asm(ctx, insn, out),
        Div | Idiv => {
            let (acc, hi) = wide_pair(op0_size(insn));
            let (quot, rem) = if m == Div { ("__udiv_wide", "__urem_wide") } else { ("__idiv_wide", "__irem_wide") };
            let src = stable_wide_src(operand_expr(ctx, insn, 0), hi, out);
            out.push(Stmt::Assign { dst: Expr::reg(WIDE_HI), src: Expr::reg(hi) });
            for (dst, name) in [(hi, rem), (acc, quot)] {
                out.push(Stmt::Assign {
                    dst: Expr::reg(dst),
                    src: Expr::func(name, vec![Expr::reg(WIDE_HI), Expr::reg(acc), src.clone()]),
                });
            }
        }
        // rdx = the sign of rax, all over.
        Cwd | Cdq | Cqo => {
            let size = match m {
                Cqo => 8,
                Cdq => 4,
                _ => 2,
            };
            let (acc, hi) = wide_pair(size);
            out.push(Stmt::Assign {
                dst: Expr::reg(hi),
                src: Expr::Bin {
                    op: BinOp::Sar,
                    l: Box::new(typed(Expr::reg(acc), true, size)),
                    r: Box::new(Expr::Imm(size as i64 * 8 - 1)),
                },
            });
        }
        // setcc: dst = (condition)
        Sete | Setne | Setl | Setle | Setg | Setge | Setb | Setbe | Seta | Setae | Sets | Setns
        | Setp | Setnp | Seto | Setno => {
            out.push(set_op0(ctx, insn, cond.unwrap_or_else(|| unknown_condition(ctx, insn))));
        }
        // cmovcc: dst = cond ? src : dst
        Cmove | Cmovne | Cmovl | Cmovle | Cmovg | Cmovge | Cmovb | Cmovbe | Cmova | Cmovae
        | Cmovs | Cmovns | Cmovp | Cmovnp | Cmovo | Cmovno => {
            let dst = operand_expr(ctx, insn, 0);
            let src = operand_expr(ctx, insn, 1);
            out.push(set_op0(
                ctx, insn,
                Expr::Ternary {
                    cond: Box::new(cond.unwrap_or_else(|| unknown_condition(ctx, insn))),
                    a: Box::new(src),
                    b: Box::new(dst),
                },
            ));
        }
        // `cond` is the carry flag.
        Adc | Sbb => {
            let Some(carry) = cond else {
                push_asm(ctx, insn, out);
                return;
            };
            let same = insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op0_register() == insn.op1_register();
            let value = if m == Sbb && same {
                Expr::Un { op: UnOp::Neg, e: Box::new(carry) }
            } else {
                let op = || if m == Adc { BinOp::Add } else { BinOp::Sub };
                let bin = |l: Expr, r: Expr| Expr::Bin { op: op(), l: Box::new(l), r: Box::new(r) };
                match operand_expr(ctx, insn, 1) {
                    Expr::Imm(0) => bin(operand_expr(ctx, insn, 0), carry),
                    rhs => bin(bin(operand_expr(ctx, insn, 0), rhs), carry),
                }
            };
            out.push(set_op0(ctx, insn, value));
        }
        Xor | Xorps | Xorpd | Pxor => {
            // xor reg,reg (and the float/vector forms) is the standard zero idiom.
            if insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op_register(0) == insn.op_register(1)
            {
                out.push(set_op0(ctx, insn, Expr::Imm(0)));
            } else {
                let dst = operand_expr(ctx, insn, 0);
                if let (Xorps | Xorpd, Some((true, _))) = (m, float_mask(ctx, insn)) {
                    let value = Expr::Un { op: UnOp::Neg, e: Box::new(dst) };
                    out.push(set_op0(ctx, insn, value));
                    return;
                }
                let rhs = operand_expr(ctx, insn, 1);
                out.push(set_op0(
                    ctx, insn,
                    Expr::Bin {
                        op: BinOp::Xor,
                        l: Box::new(dst),
                        r: Box::new(rhs),
                    },
                ));
            }
        }
        Inc | Dec => {
            let dst = operand_expr(ctx, insn, 0);
            let op = if m == Inc { BinOp::Add } else { BinOp::Sub };
            out.push(set_op0(
                ctx, insn,
                Expr::Bin {
                    op,
                    l: Box::new(dst),
                    r: Box::new(Expr::Imm(1)),
                },
            ));
        }
        Neg => {
            let dst = operand_expr(ctx, insn, 0);
            out.push(set_op0(
                ctx, insn,
                Expr::Un {
                    op: UnOp::Neg,
                    e: Box::new(dst),
                },
            ));
        }
        Not => {
            let dst = operand_expr(ctx, insn, 0);
            out.push(set_op0(
                ctx, insn,
                Expr::Un {
                    op: UnOp::Not,
                    e: Box::new(dst),
                },
            ));
        }
        // Only the flags change; the conditions that use them state the compare.
        Cmp | Test | Comiss | Ucomiss | Comisd | Ucomisd | Vcomiss | Vucomiss | Vcomisd | Vucomisd
        | Bt => {}
        Call => {
            let (target, name) = call_target(ctx, insn);
            let callee = branch_target(insn).map_or(Callee::UNKNOWN, |t| ctx.callee(t));
            let cookie = callee.cookie_check;
            out.push(Stmt::Call {
                target,
                name: if cookie { Some(clobber::COOKIE_CHECK.into()) } else { name },
                ret: (!cookie).then(|| Expr::reg(ret_reg)),
                args: if cookie { vec![Expr::reg("rcx")] } else { Vec::new() },
                also: Vec::new(),
                extra: Vec::new(),
                sp: ctx.state.sp,
                clobbers: callee.clobbers,
                reads: callee.reads,
                may_read: callee.may_read,
            });
        }
        Ret => {
            out.push(Stmt::Return(Some(Expr::reg(ret_reg))));
        }
        Jmp => {
            if let Some(t) = branch_target(insn) {
                if ctx.inside.contains(&t) {
                    out.push(Stmt::Goto(t));
                } else {
                    let name = ctx.bin.symbol_name(t).map(|s| s.to_string());
                    push_tail_call(out, Expr::Imm(t as i64), name, ret_reg, ctx.callee(t));
                }
            } else if let Some(sw) = ctx.switches.get(&insn.ip()) {
                out.push(Stmt::Switch {
                    value: Expr::reg(SWITCH_INDEX),
                    targets: sw.targets.clone(),
                });
            } else if ctx.state.sp == Some(0) {
                // With the frame torn down, an indirect jump is a tail call.
                push_tail_call(out, call_target(ctx, insn).0, None, ret_reg, Callee::UNKNOWN);
            } else {
                ctx.limitations
                    .borrow_mut()
                    .push(format!("unresolved indirect jump at {:#x}", insn.ip()));
                let (defs, mut uses) = ctx.reg_effects(insn);
                uses.extend(ALL_GPRS.iter().map(|r| r.to_string()));
                out.push(Stmt::Asm {
                    va: insn.ip(),
                    text: format!("unresolved indirect jump: {}", format_insn(insn)),
                    defs,
                    uses,
                });
            }
        }
        Push => {
            if let Some(sp) = ctx.state.sp {
                let size = insn.stack_pointer_increment().unsigned_abs() as i64;
                out.push(Stmt::Store {
                    addr: Expr::StackAddr(sp - size),
                    size: size as u8,
                    src: operand_expr(ctx, insn, 0),
                });
            }
        }
        Pop => {
            let value = match ctx.state.sp {
                Some(sp) => Expr::Mem {
                    addr: Box::new(Expr::StackAddr(sp)),
                    size: insn.stack_pointer_increment() as u8,
                },
                None => Expr::Raw("pop()".into()),
            };
            out.push(set_op0(ctx, insn, value));
        }
        Leave => {
            if let Some(frame) = ctx.state.offset(Register::RBP) {
                out.push(Stmt::Assign {
                    dst: Expr::reg("rbp"),
                    src: Expr::Mem {
                        addr: Box::new(Expr::StackAddr(frame)),
                        size: 8,
                    },
                });
            }
        }
        Nop | Endbr64 | Endbr32 => {}
        _ => {
            if let Some(t) = branch_target(insn) {
                // A conditional branch.
                let cond = cond.unwrap_or_else(|| match m {
                    Jecxz | Jrcxz => flags::compare(
                        BinOp::Eq,
                        Expr::reg(if m == Jecxz { "ecx" } else { "rcx" }),
                        Expr::Imm(0),
                        if m == Jecxz { 4 } else { 8 },
                    ),
                    _ => unknown_condition(ctx, insn),
                });
                out.push(Stmt::Branch { cond, target: t });
            } else {
                push_asm(ctx, insn, out);
            }
        }
    }
}

/// A condition whose meaning could not be proven.
fn unknown_condition(ctx: &LiftCtx, insn: &Instruction) -> Expr {
    ctx.limitations.borrow_mut().push(UNKNOWN_NOTE.into());
    unknown_text(insn.condition_code())
}

/// An instruction kept as text; the registers it reads stay alive.
fn push_asm(ctx: &LiftCtx, insn: &Instruction, out: &mut Vec<Stmt>) {
    let (defs, uses) = ctx.reg_effects(insn);
    out.push(Stmt::Asm {
        va: insn.ip(),
        text: format_insn(insn),
        defs,
        uses,
    });
}

/// `src`, an integer of `from` bytes, sign-extended to `to` bytes.
fn sign_extended(src: Expr, from: u8, to: u8) -> Expr {
    let e = typed(src, true, from);
    // A 32-bit write clears the upper half, so the sign stops at bit 31.
    match (from, to) {
        (_, 8) => Expr::cast(true, 8, e),
        (1, 4) | (2, 4) => Expr::cast(true, 4, e),
        _ => e,
    }
}

fn operand_size(insn: &Instruction, i: u32) -> u8 {
    match insn.op_kind(i) {
        OpKind::Register => insn.op_register(i).size() as u8,
        _ => mem_size_bytes(insn),
    }
}

/// (flips the sign, clears the sign) of the lowest float, for a constant mask.
fn float_mask(ctx: &LiftCtx, insn: &Instruction) -> Option<(bool, bool)> {
    if !insn.is_ip_rel_memory_operand() || insn.op0_kind() != OpKind::Register {
        return None;
    }
    let b = ctx.bin.constant_at(insn.ip_rel_memory_address(), 16).filter(|b| b.len() == 16)?;
    let word = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let double = matches!(insn.mnemonic(), Mnemonic::Xorpd | Mnemonic::Andpd)
        || word(0) == 0 && word(4) == 0x8000_0000
        || word(0) == u32::MAX && word(4) == 0x7fff_ffff;
    let (sign, rest) = if double { (word(4), word(0)) } else { (word(0), 0) };
    Some((
        sign == 0x8000_0000 && rest == 0,
        sign == 0x7fff_ffff && (!double || rest == u32::MAX),
    ))
}

/// The value of a scalar float operand in read-only data, as C text.
fn float_constant(ctx: &LiftCtx, insn: &Instruction) -> Option<String> {
    let size = scalar_float(insn)?;
    let va = insn.ip_rel_memory_address();
    let b = ctx.bin.constant_at(va, size as usize).filter(|b| b.len() == size as usize)?;
    let (v, text) = if size == 4 {
        let v = f32::from_le_bytes(b.try_into().ok()?);
        (v as f64, format!("{v:?}f"))
    } else {
        let v = f64::from_le_bytes(b.try_into().ok()?);
        (v, format!("{v:?}"))
    };
    Some(match v {
        // A mask, or a marker; either way the bits say more.
        v if v.is_nan() && size == 4 => {
            format!("__bits_to_float(0x{:x})", u32::from_le_bytes(b.try_into().ok()?))
        }
        v if v.is_nan() => format!("__bits_to_double(0x{:x})", u64::from_le_bytes(b.try_into().ok()?)),
        v if v.is_infinite() => if v > 0.0 { "INFINITY" } else { "-INFINITY" }.into(),
        _ => text,
    })
}

fn scalar_float(insn: &Instruction) -> Option<u8> {
    match insn.memory_size() {
        MemorySize::Float32 => Some(4),
        MemorySize::Float64 => Some(8),
        _ => None,
    }
}

/// Build an assignment or store depending on whether operand 0 is memory.
fn set_op0(ctx: &LiftCtx, insn: &Instruction, mut value: Expr) -> Stmt {
    if insn.has_lock_prefix() {
        value = Expr::func("__atomic", vec![value]);
    }
    if insn.op0_kind() == OpKind::Memory {
        Stmt::Store {
            addr: mem_addr_expr(ctx, insn),
            size: access_size(insn),
            src: value,
        }
    } else {
        Stmt::Assign {
            dst: Expr::reg(reg_name(insn.op_register(0)).unwrap_or_else(|| "?".into())),
            src: value,
        }
    }
}

fn operand_expr(ctx: &LiftCtx, insn: &Instruction, i: u32) -> Expr {
    match insn.op_kind(i) {
        OpKind::Register => {
            let r = insn.op_register(i);
            if r == Register::RSP && ctx.tracks_stack() {
                if let Some(sp) = ctx.state.sp {
                    return Expr::StackAddr(sp);
                }
            }
            Expr::reg(reg_name(r).unwrap_or_else(|| "?".into()))
        }
        OpKind::Immediate8
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => Expr::Imm(insn.immediate(i) as i64),
        OpKind::Memory => {
            // RIP-relative constants can be resolved to a symbol.
            if insn.is_ip_rel_memory_operand() {
                if let Some(v) = float_constant(ctx, insn) {
                    return Expr::Raw(v);
                }
                let a = insn.ip_rel_memory_address();
                if let Some(name) = ctx.bin.symbol_name(a) {
                    return Expr::Mem {
                        addr: Box::new(Expr::Raw(format!("&{name}"))),
                        size: access_size(insn),
                    };
                }
            }
            Expr::Mem {
                addr: Box::new(mem_addr_expr(ctx, insn)),
                size: access_size(insn),
            }
        }
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
            Expr::Imm(insn.near_branch_target() as i64)
        }
        _ => Expr::Raw(format_insn(insn)),
    }
}

fn mem_addr_expr(ctx: &LiftCtx, insn: &Instruction) -> Expr {
    if insn.is_ip_rel_memory_operand() {
        return Expr::Imm(insn.ip_rel_memory_address() as i64);
    }
    let mut acc: Option<Expr> = None;
    let mut disp = insn.memory_displacement64() as i64;
    match ctx.state.offset(insn.memory_base()) {
        // rsp, or a register holding a stack address: a named stack slot.
        Some(off) if ctx.tracks_stack() => {
            acc = Some(Expr::StackAddr(off.wrapping_add(disp)));
            disp = 0;
        }
        _ => {
            if let Some(b) = reg_name(insn.memory_base()) {
                add_term(&mut acc, Expr::Reg(b));
            }
        }
    }
    if let Some(ix) = reg_name(insn.memory_index()) {
        let scale = insn.memory_index_scale();
        let e = if scale > 1 {
            Expr::Bin {
                op: BinOp::Mul,
                l: Box::new(Expr::Reg(ix)),
                r: Box::new(Expr::Imm(scale as i64)),
            }
        } else {
            Expr::Reg(ix)
        };
        add_term(&mut acc, e);
    }
    if disp != 0 || acc.is_none() {
        add_term(&mut acc, Expr::Imm(disp));
    }
    acc.unwrap_or(Expr::Imm(0))
}

fn add_term(acc: &mut Option<Expr>, e: Expr) {
    *acc = Some(match acc.take() {
        Some(a) => Expr::Bin {
            op: BinOp::Add,
            l: Box::new(a),
            r: Box::new(e),
        },
        None => e,
    });
}

/// Does this call or jump go through the control flow guard dispatcher?
pub(crate) fn through_guard(bin: &Binary, insn: &Instruction) -> bool {
    insn.is_ip_rel_memory_operand() && bin.guard_dispatch.contains(&insn.ip_rel_memory_address())
}

fn call_target(ctx: &LiftCtx, insn: &Instruction) -> (Expr, Option<String>) {
    if let Some(t) = branch_target(insn) {
        let name = ctx.bin.symbol_name(t).map(|s| s.to_string());
        (Expr::Imm(t as i64), name)
    } else if through_guard(ctx.bin, insn) {
        (Expr::reg("rax"), None)
    } else {
        (operand_expr(ctx, insn, 0), None)
    }
}

fn branch_target(insn: &Instruction) -> Option<u64> {
    match insn.op0_kind() {
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
            Some(insn.near_branch_target())
        }
        _ => None,
    }
}

fn reg_name(r: Register) -> Option<String> {
    if r == Register::None {
        None
    } else {
        let mut s = format!("{:?}", r);
        s.make_ascii_lowercase();
        Some(s)
    }
}

fn mem_size_bytes(insn: &Instruction) -> u8 {
    insn.memory_size().size() as u8
}

/// Size for a [`Expr::Mem`] or store, marked when it holds a scalar float.
fn access_size(insn: &Instruction) -> u8 {
    scalar_float(insn).map_or_else(|| mem_size_bytes(insn), |n| n | FLOAT)
}

fn format_insn(insn: &Instruction) -> String {
    use iced_x86::{Formatter, NasmFormatter};
    let mut f = NasmFormatter::new();
    let mut s = String::new();
    f.format(insn, &mut s);
    s
}
