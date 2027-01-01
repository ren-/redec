//! Dataflow cleanup that turns literal instruction-by-instruction IR into
//! readable pseudo-C: callee-saved register cleanup, x64 call-argument recovery,
//! single-use copy propagation, and liveness-based dead-store elimination. All
//! passes are conservative: when a transform can't be proven safe it is skipped,
//! so output stays correct.

use crate::clobber;
use crate::ir::{Expr, Stmt};
use crate::lift::{Dropped, LiftedBlock, LiftedFunction, RetKind};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Integer-argument registers in the Windows x64 convention.
const ARG_REGS: [&str; 4] = ["rcx", "rdx", "r8", "r9"];
const FLOAT_ARG_REGS: [&str; 4] = ["xmm0", "xmm1", "xmm2", "xmm3"];
const SAVED_REGS: [&str; 8] = ["rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"];
const SAVED_XMM: [&str; 10] = [
    "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
];
const CALL_CLOBBERS: [&str; 13] = [
    "rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
];
/// The same registers as [`clobber::Set`] bits.
const CLOBBER_BITS: [clobber::Set; 13] = {
    use clobber::{gpr, xmm};
    [
        gpr(0), gpr(1), gpr(2), gpr(8), gpr(9), gpr(10), gpr(11), xmm(0), xmm(1), xmm(2), xmm(3),
        xmm(4), xmm(5),
    ]
};
/// First stack argument, relative to rsp at the call (after the shadow space).
const FIRST_STACK_ARG: i64 = 0x20;
/// How far propagation looks ahead, which keeps huge blocks linear.
const PROPAGATE_WINDOW: usize = 128;
const MAX_INLINE_NODES: usize = 24;

/// Maps the register keys (`key()` output) a function uses to small integer ids,
/// so live sets are bitsets instead of hashed strings.
#[derive(Default)]
struct Interner {
    ids: HashMap<String, u32>,
}

impl Interner {
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&id) = self.ids.get(s) {
            return id;
        }
        let id = self.ids.len() as u32;
        self.ids.insert(s.to_string(), id);
        id
    }
    fn get(&self, s: &str) -> Option<u32> {
        self.ids.get(s).copied()
    }
    fn len(&self) -> usize {
        self.ids.len()
    }
}

/// A small fixed-width bit set over interned register ids.
#[derive(Clone, PartialEq, Eq)]
struct Bits {
    w: Vec<u64>,
}

impl Bits {
    fn new(n: usize) -> Bits {
        Bits { w: vec![0; n.div_ceil(64)] }
    }
    fn insert(&mut self, i: u32) {
        self.w[i as usize / 64] |= 1u64 << (i % 64);
    }
    fn remove(&mut self, i: u32) {
        self.w[i as usize / 64] &= !(1u64 << (i % 64));
    }
    fn contains(&self, i: u32) -> bool {
        self.w[i as usize / 64] & (1u64 << (i % 64)) != 0
    }
    /// self |= other; returns whether self changed.
    fn union(&mut self, other: &Bits) -> bool {
        let mut changed = false;
        for (a, b) in self.w.iter_mut().zip(&other.w) {
            let n = *a | *b;
            changed |= n != *a;
            *a = n;
        }
        changed
    }
}

/// Successor block indices. Control flow does not change during cleanup, so this
/// is built once.
struct Graph {
    succ: Vec<Vec<usize>>,
}

impl Graph {
    fn new(func: &LiftedFunction) -> Graph {
        let at: HashMap<u64, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.start, i)).collect();
        Graph {
            succ: func
                .blocks
                .iter()
                .map(|b| b.succ.iter().filter_map(|s| at.get(s).copied()).collect())
                .collect(),
        }
    }

    /// Forward fixpoint: the state at the start of every block, joined with OR.
    /// `first` is the state at the function entry.
    fn forward(&self, first: u32, step: &dyn Fn(usize, u32) -> u32) -> Vec<u32> {
        let n = self.succ.len();
        let mut input = vec![0u32; n];
        let mut seen = vec![false; n];
        if n == 0 {
            return input;
        }
        input[0] = first;
        let mut work: Vec<usize> = (0..n).rev().collect();
        while let Some(i) = work.pop() {
            seen[i] = true;
            let out = step(i, input[i]);
            for &t in &self.succ[i] {
                let joined = input[t] | out;
                if joined != input[t] {
                    input[t] = joined;
                    if seen[t] {
                        work.push(t);
                    }
                }
            }
        }
        input
    }
}

pub fn optimize(func: &mut LiftedFunction) {
    let graph = Graph::new(func);
    strip_saved_regs(func);
    recover_args(func, &graph);

    // Intern every register key the function uses, once; the passes below never
    // introduce a register that is not already here.
    let mut intern = Interner::default();
    for r in TRACKED {
        intern.intern(r);
    }
    for b in &func.blocks {
        for s in &b.stmts {
            each_use(s, &mut |u| {
                intern.intern(u);
            });
            for_each_def(s, &mut |d| {
                intern.intern(key(d));
            });
        }
    }
    settle_values(func, &graph, &intern);

    for pass in 0..3 {
        let (live_in, live_out) = liveness(func, &graph, &intern);
        if pass == 0 {
            func.params = entry_params(live_in.first(), &intern);
            for (b, lo) in func.blocks.iter_mut().zip(&live_out) {
                name_call_results(b, lo, &intern);
            }
        }
        let mut changed = false;
        let LiftedFunction { blocks, moved, dropped, .. } = func;
        for (b, lo) in blocks.iter_mut().zip(&live_out) {
            changed |= propagate(b, lo, &intern, moved);
            changed |= dce(b, lo, &intern, dropped);
        }
        if !changed {
            break;
        }
    }

    // A callee that touches neither rax nor xmm0 returns nothing.
    for s in func.blocks.iter_mut().flat_map(|b| &mut b.stmts) {
        if let Stmt::Call { ret, clobbers, .. } = s {
            if *clobbers & (clobber::RAX | clobber::XMM0) == 0 {
                *ret = None;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Register canonicalization (sub-registers -> 64-bit parent)
// ---------------------------------------------------------------------------

pub fn canon(r: &str) -> &'static str {
    match r {
        "rax" | "eax" | "ax" | "al" | "ah" => "rax",
        "rbx" | "ebx" | "bx" | "bl" | "bh" => "rbx",
        "rcx" | "ecx" | "cx" | "cl" | "ch" => "rcx",
        "rdx" | "edx" | "dx" | "dl" | "dh" => "rdx",
        "rsi" | "esi" | "si" | "sil" => "rsi",
        "rdi" | "edi" | "di" | "dil" => "rdi",
        "rbp" | "ebp" | "bp" | "bpl" => "rbp",
        "rsp" | "esp" | "sp" | "spl" => "rsp",
        "r8" | "r8d" | "r8w" | "r8b" | "r8l" => "r8",
        "r9" | "r9d" | "r9w" | "r9b" | "r9l" => "r9",
        "r10" | "r10d" | "r10w" | "r10b" | "r10l" => "r10",
        "r11" | "r11d" | "r11w" | "r11b" | "r11l" => "r11",
        "r12" | "r12d" | "r12w" | "r12b" | "r12l" => "r12",
        "r13" | "r13d" | "r13w" | "r13b" | "r13l" => "r13",
        "r14" | "r14d" | "r14w" | "r14b" | "r14l" => "r14",
        "r15" | "r15d" | "r15w" | "r15b" | "r15l" => "r15",
        _ => "?",
    }
}

const XMM: [&str; 32] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11",
    "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22",
    "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31",
];

/// The storage a register name refers to: the 64-bit parent of a GPR, and the
/// xmm register for the ymm/zmm register that contains it.
pub(crate) fn key(r: &str) -> &str {
    if let Some(n) = r.strip_prefix("ymm").or_else(|| r.strip_prefix("zmm")) {
        return n.parse().ok().and_then(|i: usize| XMM.get(i).copied()).unwrap_or(r);
    }
    match canon(r) {
        "?" => r,
        c => c,
    }
}

/// 8- and 16-bit writes keep the rest of the register, so they are not full
/// definitions. (32-bit writes zero-extend and are.)
pub(crate) fn is_partial_reg(r: &str) -> bool {
    match r {
        "al" | "ah" | "bl" | "bh" | "cl" | "ch" | "dl" | "dh" | "sil" | "dil" | "bpl" | "spl"
        | "ax" | "bx" | "cx" | "dx" | "si" | "di" | "bp" | "sp" => true,
        _ => {
            let b = r.as_bytes();
            b.len() >= 3
                && b[0] == b'r'
                && b[1].is_ascii_digit()
                && matches!(b[b.len() - 1], b'l' | b'w' | b'b')
        }
    }
}

// ---------------------------------------------------------------------------
// Expression helpers
// ---------------------------------------------------------------------------

pub(crate) fn collect_regs(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Reg(r) => out.push(r.clone()),
        Expr::Mem { addr, .. } => collect_regs(addr, out),
        Expr::Bin { l, r, .. } => {
            collect_regs(l, out);
            collect_regs(r, out);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => collect_regs(e, out),
        Expr::Call { target, .. } => collect_regs(target, out),
        Expr::Field { base, .. } => collect_regs(base, out),
        Expr::Ternary { cond, a, b } => {
            collect_regs(cond, out);
            collect_regs(a, out);
            collect_regs(b, out);
        }
        Expr::Func { args, .. } => args.iter().for_each(|a| collect_regs(a, out)),
        _ => {}
    }
}

/// Visit every register in `e` without allocating (collect_regs' counterpart).
fn each_reg(e: &Expr, f: &mut dyn FnMut(&str)) {
    match e {
        Expr::Reg(r) => f(r),
        Expr::Mem { addr, .. } => each_reg(addr, f),
        Expr::Bin { l, r, .. } => {
            each_reg(l, f);
            each_reg(r, f);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => each_reg(e, f),
        Expr::Call { target, .. } => each_reg(target, f),
        Expr::Field { base, .. } => each_reg(base, f),
        Expr::Ternary { cond, a, b } => {
            each_reg(cond, f);
            each_reg(a, f);
            each_reg(b, f);
        }
        Expr::Func { args, .. } => args.iter().for_each(|a| each_reg(a, f)),
        _ => {}
    }
}

/// Visit every register a statement reads, canonicalized, without allocating.
/// Mirrors [`stmt_uses`] exactly.
fn each_use(s: &Stmt, f: &mut dyn FnMut(&str)) {
    let mut g = |r: &str| f(key(r));
    match s {
        Stmt::Assign { dst, src } => {
            match dst {
                Expr::Mem { addr, .. } => each_reg(addr, &mut g),
                Expr::Reg(r) if is_partial_reg(r) => g(r),
                _ => {}
            }
            each_reg(src, &mut g);
        }
        Stmt::Store { addr, src, .. } => {
            each_reg(addr, &mut g);
            each_reg(src, &mut g);
        }
        Stmt::Call { target, args, extra, .. } => {
            each_reg(target, &mut g);
            for a in args {
                each_reg(a, &mut g);
            }
            extra.iter().for_each(|r| g(r));
        }
        Stmt::Branch { cond, .. } => each_reg(cond, &mut g),
        Stmt::Switch { value, .. } => each_reg(value, &mut g),
        Stmt::Return(Some(e)) => each_reg(e, &mut g),
        Stmt::Asm { uses, .. } => {
            for u in uses {
                g(u);
            }
        }
        _ => {}
    }
}

/// How many times `reg` (already canonical) is read by `s`.
fn count_uses(s: &Stmt, reg: &str) -> usize {
    let mut n = 0;
    each_use(s, &mut |r| {
        if r == reg {
            n += 1;
        }
    });
    n
}

pub(crate) fn contains_mem(e: &Expr) -> bool {
    match e {
        Expr::Mem { .. } => true,
        Expr::Bin { l, r, .. } => contains_mem(l) || contains_mem(r),
        Expr::Un { e, .. } | Expr::LNot(e) => contains_mem(e),
        Expr::Field { .. } => true,
        Expr::Ternary { cond, a, b } => contains_mem(cond) || contains_mem(a) || contains_mem(b),
        Expr::Func { args, .. } => args.iter().any(contains_mem),
        _ => false,
    }
}

fn expr_nodes(e: &Expr) -> usize {
    1 + match e {
        Expr::Mem { addr, .. } => expr_nodes(addr),
        Expr::Bin { l, r, .. } => expr_nodes(l) + expr_nodes(r),
        Expr::Un { e, .. } | Expr::LNot(e) => expr_nodes(e),
        Expr::Call { target, .. } => expr_nodes(target),
        Expr::Field { base, .. } => expr_nodes(base),
        Expr::Ternary { cond, a, b } => expr_nodes(cond) + expr_nodes(a) + expr_nodes(b),
        Expr::Func { args, .. } => args.iter().map(expr_nodes).sum(),
        _ => 0,
    }
}

/// Every stack offset an expression mentions.
fn collect_stack(e: &Expr, out: &mut Vec<i64>) {
    match e {
        Expr::StackAddr(o) => out.push(*o),
        Expr::Mem { addr, .. } => collect_stack(addr, out),
        Expr::Bin { l, r, .. } => {
            collect_stack(l, out);
            collect_stack(r, out);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => collect_stack(e, out),
        Expr::Call { target, .. } => collect_stack(target, out),
        Expr::Field { base, .. } => collect_stack(base, out),
        Expr::Ternary { cond, a, b } => {
            collect_stack(cond, out);
            collect_stack(a, out);
            collect_stack(b, out);
        }
        Expr::Func { args, .. } => args.iter().for_each(|a| collect_stack(a, out)),
        _ => {}
    }
}

fn stmt_stack(s: &Stmt, out: &mut Vec<i64>) {
    match s {
        Stmt::Assign { dst, src } => {
            collect_stack(dst, out);
            collect_stack(src, out);
        }
        Stmt::Store { addr, src, .. } => {
            collect_stack(addr, out);
            collect_stack(src, out);
        }
        Stmt::Call { target, args, .. } => {
            collect_stack(target, out);
            args.iter().for_each(|a| collect_stack(a, out));
        }
        Stmt::Branch { cond, .. } => collect_stack(cond, out),
        Stmt::Switch { value, .. } => collect_stack(value, out),
        Stmt::Return(Some(e)) => collect_stack(e, out),
        _ => {}
    }
}

/// Bytes a register name covers; 8 for names the lifter made up.
pub(crate) fn reg_bytes(r: &str) -> u8 {
    match r {
        "al" | "bl" | "cl" | "dl" | "ah" | "bh" | "ch" | "dh" | "sil" | "dil" | "bpl" | "spl" => 1,
        "ax" | "bx" | "cx" | "dx" | "si" | "di" | "bp" | "sp" => 2,
        "eax" | "ebx" | "ecx" | "edx" | "esi" | "edi" | "ebp" | "esp" => 4,
        _ => {
            let b = r.as_bytes();
            if b.len() < 3 || b[0] != b'r' || !b[1].is_ascii_digit() || b.contains(&b'_') {
                return 8;
            }
            match b[b.len() - 1] {
                b'd' => 4,
                b'w' => 2,
                b'b' | b'l' => 1,
                _ => 8,
            }
        }
    }
}

/// The low `size` bytes of a constant.
pub(crate) fn part_imm(v: i64, size: u8) -> i64 {
    let shift = 64 - 8 * size as u32;
    ((v as u64) << shift >> shift) as i64
}

/// The name of the low `size` bytes of a GPR.
fn part_name(r: &str, size: u8) -> Option<String> {
    let full = canon(r);
    let col = match size {
        4 => 0,
        2 => 1,
        1 => 2,
        _ => return None,
    };
    Some(match full {
        "?" => return None,
        "rax" => ["eax", "ax", "al"][col].into(),
        "rbx" => ["ebx", "bx", "bl"][col].into(),
        "rcx" => ["ecx", "cx", "cl"][col].into(),
        "rdx" => ["edx", "dx", "dl"][col].into(),
        "rsi" => ["esi", "si", "sil"][col].into(),
        "rdi" => ["edi", "di", "dil"][col].into(),
        "rbp" => ["ebp", "bp", "bpl"][col].into(),
        "rsp" => ["esp", "sp", "spl"][col].into(),
        _ => format!("{full}{}", ["d", "w", "l"][col]),
    })
}

/// Upper bound on the bytes the value of `e` can occupy, unsigned.
pub(crate) fn value_bytes(e: &Expr) -> u8 {
    match e {
        Expr::Imm(v) => match *v as u64 {
            0..=0xff => 1,
            0x100..=0xffff => 2,
            0x1_0000..=0xffff_ffff => 4,
            _ => 8,
        },
        Expr::Mem { size, .. } => *size & !crate::ir::FLOAT,
        Expr::Reg(r) => reg_bytes(r),
        Expr::Func { name, .. } => match *name {
            "(uint8_t)" => 1,
            "(uint16_t)" => 2,
            "(uint32_t)" | "__umulh32" => 4,
            "isunordered" | "__sub_overflow" | "__add_overflow" | "__mul_overflow" => 1,
            _ => 8,
        },
        Expr::Bin { op, .. } if op.is_cmp() => 1,
        Expr::Bin { op: crate::ir::BinOp::And, l, r } => {
            value_bytes(l).min(value_bytes(r))
        }
        Expr::Bin { op: crate::ir::BinOp::Shr, l, .. } => value_bytes(l),
        Expr::LNot(_) => 1,
        Expr::Ternary { a, b, .. } => value_bytes(a).max(value_bytes(b)),
        _ => 8,
    }
}

/// `val`, which was written to `written`, as a read of `read` sees it.
fn as_read(val: &Expr, written: &str, read: &str) -> Expr {
    if read.contains("mm") || matches!(val, Expr::Str(_) | Expr::Sym(_) | Expr::StackAddr(_)) {
        return val.clone();
    }
    if matches!(read, "ah" | "bh" | "ch" | "dh") {
        if written == read {
            return val.clone();
        }
        let shifted = Expr::Bin {
            op: crate::ir::BinOp::Shr,
            l: Box::new(val.clone()),
            r: Box::new(Expr::Imm(8)),
        };
        return Expr::cast(false, 1, shifted);
    }
    let (w, r) = (reg_bytes(written), reg_bytes(read));
    if w == 8 && r == 8 {
        return val.clone();
    }
    let n = w.min(r);
    if let Expr::Imm(v) = val {
        return Expr::Imm(part_imm(*v, n));
    }
    if value_bytes(val) <= n {
        return val.clone();
    }
    if let Expr::Reg(name) = val {
        if let Some(part) = part_name(name, n) {
            return Expr::Reg(part);
        }
    }
    Expr::cast(false, n, val.clone())
}

/// Substitute `reg` (by canonical identity) with `val` everywhere in `e`. `val`
/// was written to the register name `written`; a read of another width gets a
/// cast.
pub(crate) fn subst(e: &mut Expr, reg: &str, val: &Expr, written: &str) {
    match e {
        Expr::Reg(r) if key(r) == reg => *e = as_read(val, written, r),
        Expr::Mem { addr, .. } => subst(addr, reg, val, written),
        Expr::Bin { l, r, .. } => {
            subst(l, reg, val, written);
            subst(r, reg, val, written);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => subst(e, reg, val, written),
        Expr::Field { base, .. } => subst(base, reg, val, written),
        Expr::Ternary { cond, a, b } => {
            subst(cond, reg, val, written);
            subst(a, reg, val, written);
            subst(b, reg, val, written);
        }
        Expr::Func { args, .. } => args.iter_mut().for_each(|a| subst(a, reg, val, written)),
        _ => {}
    }
}

pub(crate) fn subst_stmt(s: &mut Stmt, reg: &str, val: &Expr, written: &str) {
    match s {
        Stmt::Assign { dst, src } => {
            if let Expr::Mem { addr, .. } = dst {
                subst(addr, reg, val, written);
            }
            subst(src, reg, val, written);
        }
        Stmt::Store { addr, src, .. } => {
            subst(addr, reg, val, written);
            subst(src, reg, val, written);
        }
        Stmt::Call { target, args, .. } => {
            subst(target, reg, val, written);
            for a in args {
                subst(a, reg, val, written);
            }
        }
        Stmt::Branch { cond, .. } => subst(cond, reg, val, written),
        Stmt::Switch { value, .. } => subst(value, reg, val, written),
        Stmt::Return(Some(e)) => subst(e, reg, val, written),
        _ => {}
    }
}

/// Registers fully overwritten by a statement.
fn for_each_def(s: &Stmt, f: &mut dyn FnMut(&str)) {
    match s {
        Stmt::Assign {
            dst: Expr::Reg(r), ..
        } if !is_partial_reg(r) => f(key(r)),
        // Inline string operations have no result; the lifter states what they
        // do to their registers in separate assignments.
        Stmt::Call { ret: None, .. } => {}
        Stmt::Call { clobbers, .. } => CALL_CLOBBERS
            .iter()
            .zip(CLOBBER_BITS)
            .filter(|(_, bit)| clobbers & bit != 0)
            .for_each(|(r, _)| f(r)),
        Stmt::Asm { defs, .. } => defs.iter().for_each(|r| f(key(r))),
        _ => {}
    }
}

fn defines(s: &Stmt, reg: &str) -> bool {
    let mut hit = false;
    for_each_def(s, &mut |d| hit |= d == reg);
    hit
}

fn stmt_uses(s: &Stmt) -> Vec<String> {
    let mut out = Vec::new();
    match s {
        Stmt::Assign { dst, src } => {
            match dst {
                Expr::Mem { addr, .. } => collect_regs(addr, &mut out),
                // A partial write merges into the old value.
                Expr::Reg(r) if is_partial_reg(r) => out.push(r.clone()),
                _ => {}
            }
            collect_regs(src, &mut out);
        }
        Stmt::Store { addr, src, .. } => {
            collect_regs(addr, &mut out);
            collect_regs(src, &mut out);
        }
        Stmt::Call { target, args, extra, .. } => {
            collect_regs(target, &mut out);
            for a in args {
                collect_regs(a, &mut out);
            }
            out.extend(extra.iter().map(|r| r.to_string()));
        }
        Stmt::Branch { cond, .. } => collect_regs(cond, &mut out),
        Stmt::Switch { value, .. } => collect_regs(value, &mut out),
        Stmt::Return(Some(e)) => collect_regs(e, &mut out),
        Stmt::Asm { uses, .. } => out.extend(uses.iter().cloned()),
        _ => {}
    }
    out.iter().map(|r| key(r).to_string()).collect()
}

fn writes_memory(s: &Stmt) -> bool {
    matches!(
        s,
        Stmt::Store { .. }
            | Stmt::Call { .. }
            | Stmt::Asm { .. }
            | Stmt::Assign {
                dst: Expr::Mem { .. },
                ..
            }
    )
}

// ---------------------------------------------------------------------------
// Callee-saved register cleanup
// ---------------------------------------------------------------------------

/// Remove prologue saves and epilogue restores of callee-saved registers. A slot
/// qualifies only if it holds the register's entry value and nothing else
/// touches it.
fn strip_saved_regs(func: &mut LiftedFunction) {
    let mut slots: BTreeMap<i64, Option<String>> = BTreeMap::new();
    for s in func.blocks.iter().flat_map(|b| &b.stmts) {
        if let Stmt::Store {
            addr: Expr::StackAddr(o),
            size,
            src: Expr::Reg(r),
        } = s
        {
            if saved_width(key(r)) == Some(*size) {
                let k = key(r).to_string();
                slots
                    .entry(*o)
                    .and_modify(|v| {
                        if v.as_deref() != Some(k.as_str()) {
                            *v = None;
                        }
                    })
                    .or_insert(Some(k));
            }
        }
    }

    let is_save = |s: &Stmt, off: i64, reg: &str| {
        matches!(s, Stmt::Store { addr: Expr::StackAddr(o), size, src: Expr::Reg(r) }
            if *o == off && key(r) == reg && saved_width(reg) == Some(*size))
    };
    let is_restore = |s: &Stmt, off: i64, reg: &str| {
        matches!(s, Stmt::Assign { dst: Expr::Reg(r), src: Expr::Mem { addr, size } }
            if key(r) == reg && **addr == Expr::StackAddr(off) && saved_width(reg) == Some(*size))
    };

    // A stack address loaded into a register nothing reads (`lea r11, [rsp+40h]`
    // before `mov rsp, r11`) does not expose the slot.
    let read: HashSet<String> = func
        .blocks
        .iter()
        .flat_map(|b| &b.stmts)
        .flat_map(stmt_uses)
        // Call arguments are not recovered yet.
        .chain(ARG_REGS.iter().map(|r| r.to_string()))
        .collect();

    let mut strip: Vec<(i64, String)> = Vec::new();
    for (off, reg) in slots {
        let Some(reg) = reg else { continue };
        let exclusive = func.blocks.iter().flat_map(|b| &b.stmts).all(|s| {
            if is_save(s, off, &reg) || is_restore(s, off, &reg) {
                return true;
            }
            if let Stmt::Assign {
                dst: Expr::Reg(x),
                src: Expr::StackAddr(_),
            } = s
            {
                if !read.contains(key(x)) {
                    return true;
                }
            }
            let mut seen = Vec::new();
            stmt_stack(s, &mut seen);
            !seen.contains(&off)
        });
        if exclusive && saved_before_write(func, off, &reg, &is_save, &is_restore) {
            strip.push((off, reg));
        }
    }
    if strip.is_empty() {
        return;
    }
    let LiftedFunction { blocks, dropped, .. } = func;
    for b in blocks {
        b.retain(|s, ip| {
            let hit = strip
                .iter()
                .find(|(o, r)| is_save(s, *o, r) || is_restore(s, *o, r));
            if let Some((_, r)) = hit {
                dropped.push(Dropped { ip, reg: r.clone(), saved: true });
            }
            hit.is_none()
        });
    }
}

/// Size of a full save of a callee-saved register.
fn saved_width(reg: &str) -> Option<u8> {
    if SAVED_REGS.contains(&reg) {
        Some(8)
    } else if SAVED_XMM.contains(&reg) {
        Some(16)
    } else {
        None
    }
}

/// Does every save of `reg` run before anything else writes it?
fn saved_before_write(
    func: &LiftedFunction,
    off: i64,
    reg: &str,
    is_save: &dyn Fn(&Stmt, i64, &str) -> bool,
    is_restore: &dyn Fn(&Stmt, i64, &str) -> bool,
) -> bool {
    let writes = |s: &Stmt| {
        if is_restore(s, off, reg) {
            return false;
        }
        defines(s, reg)
            || matches!(s, Stmt::Assign { dst: Expr::Reg(r), .. } if is_partial_reg(r) && key(r) == reg)
    };
    let may_write = forward_may(func, &writes);
    func.blocks.iter().all(|b| {
        let mut written = may_write.get(&b.start).copied().unwrap_or(false);
        for s in &b.stmts {
            if is_save(s, off, reg) && written {
                return false;
            }
            written |= writes(s);
        }
        true
    })
}

/// For each block: may `gen` have happened on some path before it starts?
fn forward_may(func: &LiftedFunction, gen: &dyn Fn(&Stmt) -> bool) -> HashMap<u64, bool> {
    let mut input: HashMap<u64, bool> = func.blocks.iter().map(|b| (b.start, false)).collect();
    let block_gen: HashMap<u64, bool> = func
        .blocks
        .iter()
        .map(|b| (b.start, b.stmts.iter().any(gen)))
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in &func.blocks {
            let out = input[&b.start] || block_gen[&b.start];
            if !out {
                continue;
            }
            for n in &b.succ {
                if let Some(v) = input.get_mut(n) {
                    if !*v {
                        *v = true;
                        changed = true;
                    }
                }
            }
        }
    }
    input
}

// ---------------------------------------------------------------------------
// Call-argument recovery
// ---------------------------------------------------------------------------

/// Argument slot of a convention register: bits 0..4 for the integer registers,
/// 4..8 for the float ones.
fn arg_bit(reg: &str) -> Option<u32> {
    let at = |regs: &[&str; 4]| regs.iter().position(|r| *r == reg);
    match at(&ARG_REGS) {
        Some(k) => Some(1 << k),
        None => at(&FLOAT_ARG_REGS).map(|k| 1 << (k + 4)),
    }
}

/// What each argument register may hold, one byte of `arg_bit`s per question:
/// a value written since the last call, an older one that nothing has changed
/// (from function entry, or for a call that left it alone), or what the last
/// call left in it.
const WRITTEN: u32 = 0;
const ENTRY: u32 = 8;
const RESULT: u32 = 16;

fn step_arg_state(s: &Stmt, mut st: u32) -> u32 {
    let mut full = |d: &str| {
        if let Some(b) = arg_bit(key(d)) {
            st = (st & !(b << ENTRY | b << RESULT)) | b << WRITTEN;
        }
    };
    match s {
        Stmt::Call { ret: Some(_), clobbers, .. } => {
            // What the callee leaves alone is still there for the next call,
            // but was not put there for it.
            let changed = clobber::arg_bits(*clobbers) as u32;
            let held = (st >> WRITTEN | st >> ENTRY) & !changed & 0xff;
            return held << ENTRY | (changed | st >> RESULT & 0xff & !changed) << RESULT;
        }
        Stmt::Assign {
            dst: Expr::Reg(r), ..
        } if is_partial_reg(r) => {
            if let Some(b) = arg_bit(key(r)) {
                st |= b << WRITTEN;
            }
        }
        Stmt::Assign {
            dst: Expr::Reg(r), ..
        } => full(r),
        Stmt::Asm { defs, .. } => defs.iter().for_each(|d| full(d)),
        _ => {}
    }
    st
}

/// Arguments are the convention registers that may have been written since the
/// last call on some path, those that still hold a parameter the callee reads,
/// plus contiguous outgoing stack slots. Arguments stay
/// register reads so later propagation can only inline values it has proven
/// unchanged. Where a slot's integer and float registers were both written, the
/// call lists both in `also` and [`settle_values`] decides.
fn recover_args(func: &mut LiftedFunction, graph: &Graph) {
    // Slots read or address-taken anywhere must keep their stores.
    let mut seen: Vec<i64> = Vec::new();
    for s in func.blocks.iter().flat_map(|b| &b.stmts) {
        match s {
            Stmt::Store { addr, src, .. } => {
                if !matches!(addr, Expr::StackAddr(_)) {
                    collect_stack(addr, &mut seen);
                }
                collect_stack(src, &mut seen);
            }
            other => stmt_stack(other, &mut seen),
        }
    }
    let read_slots: HashSet<i64> = seen.into_iter().collect();

    let input = {
        let blocks = &func.blocks;
        graph.forward(0xff << ENTRY, &|i, st| {
            blocks[i].stmts.iter().fold(st, |st, s| step_arg_state(s, st))
        })
    };

    let LiftedFunction { blocks, moved, .. } = func;
    for (b, &first) in blocks.iter_mut().zip(&input) {
        let mut st = first;
        // Registers whose only write since the last call was to a low part.
        let mut partial: [Option<String>; 4] = Default::default();
        let mut slots: BTreeMap<i64, (usize, Expr)> = BTreeMap::new();
        let mut emptied = false;
        for i in 0..b.stmts.len() {
            let before = st;
            st = step_arg_state(&b.stmts[i], st);
            let (call_sp, reads) = match &b.stmts[i] {
                Stmt::Call { ret: Some(_), sp, reads, .. } => (*sp, *reads as u32),
                Stmt::Store {
                    addr: Expr::StackAddr(o),
                    src,
                    ..
                } => {
                    slots.insert(*o, (i, src.clone()));
                    continue;
                }
                Stmt::Assign {
                    dst: Expr::Reg(r), ..
                } => {
                    if let Some(k) = ARG_REGS.iter().position(|a| *a == key(r)) {
                        let fresh = before & (1 << k) == 0 || partial[k].as_deref() == Some(r);
                        partial[k] = (is_partial_reg(r) && fresh).then(|| r.clone());
                    }
                    continue;
                }
                Stmt::Asm { .. } => {
                    partial = Default::default();
                    continue;
                }
                _ => continue,
            };

            let mut stack_args = Vec::new();
            if let Some(sp) = call_sp {
                let mut off = sp + FIRST_STACK_ARG;
                while let Some((at, val)) = slots.get(&off) {
                    let settled = match val {
                        Expr::Imm(_) | Expr::Str(_) | Expr::Sym(_) | Expr::StackAddr(_) => true,
                        Expr::Reg(r) => !b.stmts[at + 1..i].iter().any(|s| writes_reg(s, key(r))),
                        _ => false,
                    };
                    if settled && !read_slots.contains(&off) {
                        stack_args.push((Some(*at), val.clone()));
                    } else {
                        stack_args.push((
                            None,
                            Expr::Mem {
                                addr: Box::new(Expr::StackAddr(off)),
                                size: 8,
                            },
                        ));
                    }
                    off += 8;
                }
            }

            // An older value that the callee reads is passed on, such as a
            // parameter of this function.
            let held = reads & before >> ENTRY & !(before >> RESULT) & 0xff;
            let written = before & 0xff;
            // Where the callee reads one register of a slot, that one counts.
            let wanted = |k: usize| match (reads >> k & 1, reads >> (k + 4) & 1) {
                (1, 0) => Some(true),
                (0, 1) => Some(false),
                _ => None,
            };
            let given = |k: usize, float: bool| {
                let (own, other) = if float { (k + 4, k) } else { (k, k + 4) };
                let has = |set: u32, i: usize| set >> i & 1 != 0;
                has(written, own)
                    || match wanted(k) {
                        // If the other one was written, this one still counts.
                        Some(int) => int != float && (has(held, own) || has(written, other)),
                        // It reads both: the integer one, unless only the other
                        // was written.
                        None => has(held, own) && !has(written, other) && !(float && has(reads, k)),
                    }
            };
            let int = |k: usize| given(k, false);
            let float = |k: usize| given(k, true);
            let n = if stack_args.is_empty() {
                (0..4).rev().find(|&k| int(k) || float(k)).map_or(0, |k| k + 1)
            } else {
                4
            };
            let mut new_args: Vec<Expr> = Vec::with_capacity(n + stack_args.len());
            let mut both: Vec<&'static str> = Vec::new();
            for k in 0..n {
                let reg = match (int(k), float(k)) {
                    (true, true) => {
                        both.extend([ARG_REGS[k], FLOAT_ARG_REGS[k]]);
                        // Not a read until settle_values has decided.
                        new_args.push(Expr::Raw(String::new()));
                        continue;
                    }
                    (true, false) => partial[k].as_deref().unwrap_or(ARG_REGS[k]),
                    (false, true) => FLOAT_ARG_REGS[k],
                    // `f(g(x), y)` with floats: the result of the last call is
                    // already where the next one wants it.
                    (false, false)
                        if k == 0
                            && before & (1 << ENTRY | 1 << RESULT) == 1 << RESULT
                            && (1..n).any(float)
                            && !(1..n).any(int) =>
                    {
                        FLOAT_ARG_REGS[0]
                    }
                    (false, false) if wanted(k) == Some(false) => FLOAT_ARG_REGS[k],
                    (false, false) => ARG_REGS[k],
                };
                new_args.push(Expr::reg(reg));
            }
            for (at, val) in stack_args {
                if let Some(at) = at {
                    b.stmts[at] = Stmt::Nop;
                    emptied = true;
                    moved.push((b.ips[at], b.ips[i]));
                }
                new_args.push(val);
            }
            if let Stmt::Call { args, also, .. } = &mut b.stmts[i] {
                *args = new_args;
                *also = both;
            }
            partial = Default::default();
            slots.clear();
        }
        if emptied {
            b.retain(|s, _| !matches!(s, Stmt::Nop));
        }
    }
}

/// Does `s` write any part of `reg`?
fn writes_reg(s: &Stmt, reg: &str) -> bool {
    defines(s, reg) || matches!(s, Stmt::Assign { dst: Expr::Reg(r), .. } if key(r) == reg)
}

// ---------------------------------------------------------------------------
// Parameters, returns, and the integer/float choice
// ---------------------------------------------------------------------------

/// Registers that carry arguments and return values.
const TRACKED: [&str; 9] = [
    "rax", "rcx", "rdx", "r8", "r9", "xmm0", "xmm1", "xmm2", "xmm3",
];
const RAX: u32 = 1 << 0;
const XMM0: u32 = 1 << 5;
/// Second group of state bits for [`settle_values`]: written at all, whether or
/// not the value has another use.
const ANY: u32 = 16;
/// rax was written in full, not only through al/ah/ax.
const RAX_FULL: u32 = 1 << 30;

fn tracked_bit(reg: &str) -> Option<u32> {
    TRACKED.iter().position(|r| *r == reg).map(|i| 1 << i)
}

/// Decide what each return carries and which register each doubtful argument
/// slot uses. Compilers do not emit writes nothing reads, so a value with no
/// other use that reaches a return or a call is what that return or call takes.
/// Where that settles nothing, both registers are named.
fn settle_values(func: &mut LiftedFunction, graph: &Graph, intern: &Interner) {
    // Returns read nothing yet, so that only other uses count.
    let mut undecided = false;
    for s in func.blocks.iter_mut().flat_map(|b| &mut b.stmts) {
        match s {
            Stmt::Return(r) => {
                *r = None;
                undecided = true;
            }
            Stmt::Call { also, .. } => undecided |= !also.is_empty(),
            _ => {}
        }
    }
    if !undecided {
        func.ret = RetKind::Void;
        return;
    }

    // Writes of tracked registers that nothing reads: (statement, bit).
    let live_out = liveness(func, graph, intern).1;
    let unread: Vec<Vec<(usize, u32)>> = func
        .blocks
        .iter()
        .zip(live_out)
        .map(|(b, mut live)| {
            let mut out = Vec::new();
            for (i, s) in b.stmts.iter().enumerate().rev() {
                let is_live = |r: &str| intern.get(r).is_some_and(|id| live.contains(id));
                match s {
                    Stmt::Assign {
                        dst: Expr::Reg(r), ..
                    } => {
                        if let Some(bit) = tracked_bit(key(r)).filter(|_| !is_live(key(r))) {
                            out.push((i, bit));
                            continue;
                        }
                    }
                    Stmt::Asm { defs, .. } => {
                        for d in defs {
                            if let Some(bit) = tracked_bit(key(d)).filter(|_| !is_live(key(d))) {
                                out.push((i, bit));
                            }
                        }
                    }
                    _ => {}
                }
                step_live(s, &mut live, intern);
            }
            out.reverse();
            out
        })
        .collect();

    // Low bits: an unread write reaches here. `ANY` bits: some write does.
    let step = |s: &Stmt, lost: u32, mut st: u32| {
        match s {
            Stmt::Call { ret: Some(_), clobbers, .. } => {
                // What an earlier write left in a register the callee does not
                // touch is still there.
                let mut keep = 0;
                if clobbers & clobber::RAX == 0 {
                    keep |= RAX | RAX << ANY | RAX_FULL;
                }
                if clobbers & clobber::XMM0 == 0 {
                    keep |= XMM0 | XMM0 << ANY;
                }
                let result = if clobbers & clobber::RAX != 0 { RAX << ANY | RAX_FULL } else { 0 };
                return st & keep | result;
            }
            Stmt::Assign {
                dst: Expr::Reg(r), ..
            } => {
                if let Some(b) = tracked_bit(key(r)) {
                    if !is_partial_reg(r) {
                        st &= !b;
                        if b == RAX {
                            st |= RAX_FULL;
                        }
                    }
                    st |= b << ANY;
                }
            }
            Stmt::Asm { defs, .. } => {
                for d in defs {
                    if let Some(b) = tracked_bit(key(d)) {
                        st = (st & !b) | b << ANY;
                        if b == RAX {
                            st |= RAX_FULL;
                        }
                    }
                }
            }
            _ => {}
        }
        st | lost
    };
    let lost_at = |block: usize, i: usize, next: &mut usize| {
        let mut bits = 0;
        while let Some(&(_, b)) = unread[block].get(*next).filter(|(at, _)| *at == i) {
            bits |= b;
            *next += 1;
        }
        bits
    };
    let input = {
        let blocks = &func.blocks;
        graph.forward(0, &|bi, mut st| {
            let mut next = 0;
            for (i, s) in blocks[bi].stmts.iter().enumerate() {
                let lost = lost_at(bi, i, &mut next);
                st = step(s, lost, st);
            }
            st
        })
    };

    // Settle the calls, and collect the state at every return.
    let mut returns: Vec<(usize, usize, u32, Option<String>)> = Vec::new();
    for (bi, b) in func.blocks.iter_mut().enumerate() {
        let mut st = input[bi];
        let mut next = 0;
        let mut low: Option<String> = None;
        for i in 0..b.stmts.len() {
            let lost = lost_at(bi, i, &mut next);
            match &mut b.stmts[i] {
                Stmt::Call { args, also, extra, reads, may_read, .. } if !also.is_empty() => {
                    let pairs = std::mem::take(also);
                    for p in pairs.chunks(2) {
                        let (int, float) = (p[0], p[1]);
                        let has = |r: &str| tracked_bit(r).is_some_and(|b| st & b != 0);
                        let k = ARG_REGS.iter().position(|r| *r == int).unwrap_or(0);
                        args[k] = match (has(int), has(float)) {
                            // The callee reads one of them.
                            (i, f) if (*reads >> k ^ *reads >> (k + 4)) & 1 != 0 => {
                                let (arg, other, at, unread) = match *reads >> k & 1 {
                                    1 => (int, float, k + 4, f),
                                    _ => (float, int, k, i),
                                };
                                if unread && *may_read >> at & 1 != 0 {
                                    extra.push(other);
                                }
                                Expr::reg(arg)
                            }
                            (true, true) => Expr::either(Expr::reg(int), Expr::reg(float)),
                            (false, true) => {
                                also.push(int);
                                Expr::reg(float)
                            }
                            _ => {
                                also.push(float);
                                Expr::reg(int)
                            }
                        };
                    }
                }
                Stmt::Return(_) => returns.push((bi, i, st, low.clone())),
                Stmt::Assign {
                    dst: Expr::Reg(r), ..
                } if key(r) == "rax" => low = is_partial_reg(r).then(|| r.clone()),
                _ => {}
            }
            st = step(&b.stmts[i], lost, st);
        }
    }

    let sure = returns.iter().fold(0, |acc, r| acc | r.2) & (RAX | XMM0);
    let (mut ints, mut floats, mut eithers) = (false, false, false);
    for (bi, i, st, low) in returns {
        let any = |b: u32| st & (b << ANY) != 0;
        let int = || {
            // Only al was ever written: the function returns a byte.
            let name = low.as_deref().filter(|_| st & RAX_FULL == 0).unwrap_or("rax");
            Expr::reg(name)
        };
        let value = match (st & RAX != 0, st & XMM0 != 0) {
            (true, true) => {
                eithers = true;
                Some(Expr::either(int(), Expr::reg("xmm0")))
            }
            (false, true) => Some(Expr::reg("xmm0")),
            (true, false) => Some(int()),
            _ if sure == XMM0 => (any(XMM0) || any(RAX)).then(|| Expr::reg("xmm0")),
            _ if any(RAX) => Some(int()),
            _ => any(XMM0).then(|| Expr::reg("xmm0")),
        };
        match &value {
            Some(Expr::Reg(r)) if r == "xmm0" => floats = true,
            Some(Expr::Reg(_)) => ints = true,
            _ => {}
        }
        func.blocks[bi].stmts[i] = Stmt::Return(value);
    }
    func.ret = match (ints, floats) {
        _ if eithers => RetKind::Either,
        (true, true) => RetKind::Either,
        (true, false) => RetKind::Int,
        (false, true) => RetKind::Float,
        (false, false) => RetKind::Void,
    };
    if sure == 0 && (ints || floats) {
        func.notes.push("may return nothing: what is returned also has another use".into());
    }
    if func.ret == RetKind::Either {
        func.limitations
            .push("the return value is in rax or xmm0; the code does not say which".into());
    }
}

/// Convention registers that are live on entry are the function's parameters.
fn entry_params(entry: Option<&Bits>, intern: &Interner) -> Vec<String> {
    let Some(entry) = entry else {
        return Vec::new();
    };
    ARG_REGS
        .iter()
        .chain(FLOAT_ARG_REGS.iter())
        .filter(|r| intern.get(r).is_some_and(|id| entry.contains(id)))
        .map(|r| r.to_string())
        .collect()
}

/// A call leaves nothing of the old value in xmm0, so a later read of it means
/// the call returned a float.
fn name_call_results(b: &mut LiftedBlock, live_out: &Bits, intern: &Interner) {
    let mut live = live_out.clone();
    let is_live = |live: &Bits, r: &str| intern.get(r).is_some_and(|id| live.contains(id));
    for s in b.stmts.iter_mut().rev() {
        if let Stmt::Call { ret: Some(ret), clobbers, .. } = s {
            if *clobbers & clobber::XMM0 != 0 && is_live(&live, "xmm0") {
                *ret = if *clobbers & clobber::RAX != 0 && is_live(&live, "rax") {
                    Expr::either(ret.clone(), Expr::reg("xmm0"))
                } else {
                    Expr::reg("xmm0")
                };
            }
        }
        step_live(s, &mut live, intern);
    }
}

// ---------------------------------------------------------------------------
// Copy / expression propagation (single use, within a block)
// ---------------------------------------------------------------------------

fn propagate(
    b: &mut LiftedBlock,
    live_out: &Bits,
    intern: &Interner,
    moved: &mut Vec<(u64, u64)>,
) -> bool {
    let mut changed = false;
    let mut i = 0;
    while i < b.stmts.len() {
        // Candidate: reg = pure_expr
        let candidate = match &b.stmts[i] {
            Stmt::Assign {
                dst: Expr::Reg(r),
                src,
            } if !is_call_expr(src) && expr_nodes(src) <= MAX_INLINE_NODES => Some((r.clone(), src.clone())),
            _ => None,
        };
        if let Some((name, val)) = candidate {
            let reg = key(&name);
            // A partial write can only replace a read of that same part.
            let fits = |u: usize| !is_partial_reg(&name) || reads_only_as(&b.stmts[u], reg, &name);
            if let Some(u) = single_use(&b.stmts, i, reg, &val, live_out, intern).filter(|&u| fits(u)) {
                subst_stmt(&mut b.stmts[u], reg, &val, &name);
                moved.push((b.ips[i], b.ips[u]));
                b.stmts.remove(i);
                b.ips.remove(i);
                changed = true;
                continue; // re-examine at same index
            }
        }
        i += 1;
    }
    changed
}

/// Is every read of `reg` in `s` spelled `name`?
fn reads_only_as(s: &Stmt, reg: &str, name: &str) -> bool {
    let mut ok = true;
    let mut check = |r: &str| ok &= key(r) != reg || r == name;
    match s {
        Stmt::Assign { dst, src } => {
            match dst {
                Expr::Mem { addr, .. } => each_reg(addr, &mut check),
                Expr::Reg(r) if is_partial_reg(r) => check(r),
                _ => {}
            }
            each_reg(src, &mut check);
        }
        Stmt::Store { addr, src, .. } => {
            each_reg(addr, &mut check);
            each_reg(src, &mut check);
        }
        Stmt::Call { target, args, .. } => {
            each_reg(target, &mut check);
            args.iter().for_each(|a| each_reg(a, &mut check));
        }
        Stmt::Branch { cond, .. } => each_reg(cond, &mut check),
        Stmt::Switch { value, .. } => each_reg(value, &mut check),
        Stmt::Return(Some(e)) => each_reg(e, &mut check),
        _ => {}
    }
    ok
}

/// The one statement that reads this definition, if inlining there is safe: the
/// value's inputs must be unchanged up to that point and the definition must not
/// be read again, including by a later block.
fn single_use(
    stmts: &[Stmt],
    def: usize,
    reg: &str,
    val: &Expr,
    live_out: &Bits,
    intern: &Interner,
) -> Option<usize> {
    let mut inputs = Vec::new();
    collect_regs(val, &mut inputs);
    let inputs: Vec<String> = inputs.iter().map(|r| key(r).to_string()).collect();
    let mem = contains_mem(val);
    let limit = (def + 1 + PROPAGATE_WINDOW).min(stmts.len());

    let mut found = None;
    for (j, s) in stmts.iter().enumerate().take(limit).skip(def + 1) {
        let n = count_uses(s, reg);
        if n > 0 {
            let partial_self = matches!(s, Stmt::Assign { dst: Expr::Reg(r), .. }
                if is_partial_reg(r) && key(r) == reg);
            // These name a register instead of a value.
            let by_name = match s {
                Stmt::Asm { .. } => true,
                Stmt::Call { extra, .. } => extra.contains(&reg),
                _ => false,
            };
            if found.is_some() || n != 1 || partial_self || by_name {
                return None;
            }
            found = Some(j);
        } else if found.is_none() {
            if inputs.iter().any(|r| defines(s, r)) {
                return None;
            }
            if inputs.iter().any(|r| {
                matches!(s, Stmt::Assign { dst: Expr::Reg(d), .. } if is_partial_reg(d) && key(d) == r)
            }) {
                return None;
            }
            if mem && writes_memory(s) {
                return None;
            }
        }
        if defines(s, reg) {
            return found;
        }
    }
    if limit < stmts.len() {
        return None; // not proven dead past the window
    }
    let live = intern.get(reg).is_some_and(|id| live_out.contains(id));
    if live {
        return None;
    }
    found
}

fn is_call_expr(e: &Expr) -> bool {
    matches!(e, Expr::Call { .. })
}

// ---------------------------------------------------------------------------
// Dead-store elimination (uses global liveness)
// ---------------------------------------------------------------------------

fn dce(b: &mut LiftedBlock, live_out: &Bits, intern: &Interner, dropped: &mut Vec<Dropped>) -> bool {
    // live-after for each statement, computed backward from live_out.
    let n = b.stmts.len();
    let mut dead = vec![false; n];
    let mut any = false;
    let mut live = live_out.clone();
    for i in (0..n).rev() {
        if let Stmt::Assign {
            dst: Expr::Reg(r), ..
        } = &b.stmts[i]
        {
            let k = key(r);
            let live_k = intern.get(k).is_some_and(|id| live.contains(id));
            if !live_k && k != "?" && k != "rsp" {
                // A dead assignment neither defines nor reads anything.
                dead[i] = true;
                any = true;
                dropped.push(Dropped { ip: b.ips[i], reg: k.to_string(), saved: false });
                continue;
            }
        }
        step_live(&b.stmts[i], &mut live, intern);
    }
    if !any {
        return false;
    }
    let mut i = 0;
    b.retain(|_, _| {
        i += 1;
        !dead[i - 1]
    });
    true
}

/// Move `live` from after `s` to before it.
fn step_live(s: &Stmt, live: &mut Bits, intern: &Interner) {
    for_each_def(s, &mut |d| {
        if let Some(id) = intern.get(key(d)) {
            live.remove(id);
        }
    });
    each_use(s, &mut |u| {
        if let Some(id) = intern.get(u) {
            live.insert(id);
        }
    });
}

// ---------------------------------------------------------------------------
// Global liveness (backward dataflow over the block CFG)
// ---------------------------------------------------------------------------

/// (live-in, live-out) per block, as bitsets over interned register ids. A key
/// not in the interner is not live anywhere, so it is ignored.
fn liveness(func: &LiftedFunction, graph: &Graph, intern: &Interner) -> (Vec<Bits>, Vec<Bits>) {
    let n = intern.len();
    let count = func.blocks.len();
    let mut use_b = Vec::with_capacity(count);
    let mut def_b = Vec::with_capacity(count);
    for b in &func.blocks {
        let mut used = Bits::new(n);
        let mut defined = Bits::new(n);
        for s in &b.stmts {
            each_use(s, &mut |u| {
                if let Some(id) = intern.get(u) {
                    if !defined.contains(id) {
                        used.insert(id);
                    }
                }
            });
            for_each_def(s, &mut |d| {
                if let Some(id) = intern.get(key(d)) {
                    defined.insert(id);
                }
            });
        }
        use_b.push(used);
        def_b.push(defined);
    }

    // live_in = use ∪ (live_out − def)
    let mut live_in = use_b;
    let mut live_out = vec![Bits::new(n); count];
    let mut changed = true;
    while changed {
        changed = false;
        for i in (0..count).rev() {
            let mut grew = false;
            for &t in &graph.succ[i] {
                grew |= live_out[i].union(&live_in[t]);
            }
            if !grew {
                continue;
            }
            for (w, (&o, &d)) in live_in[i].w.iter_mut().zip(live_out[i].w.iter().zip(&def_b[i].w)) {
                let new = *w | (o & !d);
                changed |= new != *w;
                *w = new;
            }
        }
    }
    (live_in, live_out)
}
