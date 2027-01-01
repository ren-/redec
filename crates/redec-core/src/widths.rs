//! Makes register widths explicit. The code reads and writes parts of a
//! register; the C has one variable for all of it. Where reading the variable
//! as declared would give another value, this adds the cast that says so, and
//! it drops casts to the type a variable already has.

use crate::dataflow::{canon, key, part_imm, reg_bytes, value_bytes};
use crate::ir::{BinOp, Expr, Stmt, UnOp, FLOAT};
use crate::lift::LiftedFunction;
use crate::types::Ty;
use std::collections::{HashMap, HashSet};

/// How much of a value its user looks at.
#[derive(Clone, Copy, PartialEq)]
enum Want {
    /// Only the low bytes.
    Low(u8),
    /// All 64 bits, zero-extended the way the processor does.
    Full,
}

struct Widths<'a> {
    types: &'a HashMap<String, Ty>,
    /// 64-bit variables only ever written through 32-bit names.
    zero_upper: HashSet<String>,
    /// Every return value is a 32-bit one.
    returns_32: bool,
    /// Signed 32-bit variables read where the upper half counts.
    widened: HashSet<String>,
}

/// 32-bit variables that would need a cast for being signed.
pub fn read_as_unsigned(f: &LiftedFunction, types: &HashMap<String, Ty>) -> HashSet<String> {
    let mut w = Widths::new(f, types);
    for s in f.blocks.iter().flat_map(|b| &b.stmts) {
        w.stmt(&mut s.clone());
    }
    w.widened
}

/// Returns the type of the return value if all there is to it is 32 bits.
pub fn make_explicit(f: &mut LiftedFunction, types: &HashMap<String, Ty>) -> Option<Ty> {
    let mut w = Widths::new(f, types);
    let mut signed = true;
    for s in f.blocks.iter_mut().flat_map(|b| &mut b.stmts) {
        w.stmt(s);
        if let Stmt::Return(Some(e)) = s {
            signed &= matches!(e, Expr::Imm(_)) || w.ctype(e).1;
        }
    }
    w.returns_32.then_some(if signed { Ty::Int(4) } else { Ty::Uint(4) })
}

/// C type of an integer expression, after promotion: (bytes, signed).
type CType = (u8, bool);

impl<'a> Widths<'a> {
    fn new(f: &LiftedFunction, types: &'a HashMap<String, Ty>) -> Widths<'a> {
        let mut narrow: HashSet<String> = HashSet::new();
        let mut wide: HashSet<String> = f.params.iter().cloned().collect();
        for s in f.blocks.iter().flat_map(|b| &b.stmts) {
            match s {
                Stmt::Assign { dst: Expr::Reg(r), .. } => {
                    if reg_bytes(r) == 4 {
                        narrow.insert(key(r).to_string());
                    } else {
                        wide.insert(key(r).to_string());
                    }
                }
                Stmt::Call { ret: Some(Expr::Reg(r)), .. } => {
                    wide.insert(key(r).to_string());
                }
                Stmt::Asm { defs, .. } => wide.extend(defs.iter().map(|r| key(r).to_string())),
                _ => {}
            }
        }
        narrow.retain(|r| !wide.contains(r));
        let returns_32 = f.blocks.iter().flat_map(|b| &b.stmts).all(|s| match s {
            Stmt::Return(Some(e)) => value_bytes(e) <= 4,
            _ => true,
        });
        Widths { types, zero_upper: narrow, returns_32, widened: HashSet::new() }
    }

    /// (bytes, signed) the variable behind a register name is declared with.
    fn declared(&self, r: &str) -> CType {
        match self.types.get(key(r)) {
            Some(Ty::Int(n)) => (*n, true),
            Some(Ty::Uint(n)) => (*n, false),
            _ => (8, false),
        }
    }

    fn ctype(&self, e: &Expr) -> CType {
        let promote = |(n, s): CType| if n < 4 { (4, true) } else { (n, s) };
        match e {
            Expr::Reg(r) if canon(r) != "?" && reg_bytes(r) < 4 => (4, true),
            Expr::Reg(r) => promote(self.declared(r)),
            Expr::Imm(v) if i32::try_from(*v).is_ok() => (4, true),
            Expr::Imm(v) if u32::try_from(*v).is_ok() => (4, false),
            Expr::Mem { size, .. } if size & FLOAT == 0 => promote((*size, false)),
            Expr::Func { name, .. } => match *name {
                "(int8_t)" | "(int16_t)" | "(int32_t)" | "(uint8_t)" | "(uint16_t)" => (4, true),
                "(uint32_t)" | "__umulh32" => (4, false),
                "__mulh32" | "isunordered" | "__sub_overflow" | "__add_overflow" | "__mul_overflow" => (4, true),
                "(int64_t)" => (8, true),
                _ => (8, false),
            },
            Expr::Bin { op, .. } if op.is_cmp() => (4, true),
            Expr::Bin { op: BinOp::Shl | BinOp::Shr | BinOp::Sar, l, .. } => self.ctype(l),
            Expr::Bin { l, r, .. } | Expr::Ternary { a: l, b: r, .. } => {
                let ((n, s), (m, t)) = (self.ctype(l), self.ctype(r));
                match n.cmp(&m) {
                    std::cmp::Ordering::Equal => (n, s && t),
                    std::cmp::Ordering::Greater => (n, s),
                    std::cmp::Ordering::Less => (m, t),
                }
            }
            Expr::Un { e, .. } => self.ctype(e),
            Expr::LNot(_) => (4, true),
            _ => (8, false),
        }
    }

    fn stmt(&mut self, s: &mut Stmt) {
        match s {
            Stmt::Assign { dst, src } => {
                if let Expr::Reg(r) = dst {
                    let wide = self.declared(r).0 == 8;
                    match reg_bytes(r) {
                        // Writing the lower half clears the upper one.
                        4 if wide => self.zero_extend(src),
                        8 => self.expr(src, Want::Full),
                        n => self.expr(src, Want::Low(n)),
                    }
                } else {
                    self.expr(dst, Want::Full);
                    self.expr(src, Want::Full);
                }
            }
            Stmt::Store { addr, size, src } => {
                self.expr(addr, Want::Full);
                let n = *size & !FLOAT;
                self.expr(src, if n == 8 { Want::Full } else { Want::Low(n) });
            }
            Stmt::Call { target, args, .. } => {
                self.expr(target, Want::Full);
                args.iter_mut().for_each(|a| self.passed(a));
            }
            Stmt::Branch { cond: e, .. } | Stmt::Switch { value: e, .. } => self.expr(e, Want::Full),
            Stmt::Return(Some(e)) => self.expr(e, if self.returns_32 { Want::Low(4) } else { Want::Full }),
            _ => {}
        }
    }

    /// An argument: nobody here knows how much of it is used.
    fn passed(&mut self, e: &mut Expr) {
        self.expr(e, if value_bytes(e) <= 4 { Want::Low(4) } else { Want::Full });
    }

    fn zero_extend(&mut self, e: &mut Expr) {
        if let Expr::Imm(v) = e {
            *v = part_imm(*v, 4);
        } else if value_bytes(e) <= 4 {
            self.expr(e, Want::Full);
        } else if let Expr::Ternary { cond, a, b } = e {
            self.expr(cond, Want::Full);
            self.zero_extend(a);
            self.zero_extend(b);
        } else if !matches!(e, Expr::Raw(_) | Expr::Call { .. } | Expr::Str(_) | Expr::Sym(_)) {
            self.expr(e, Want::Low(4));
            if self.ctype(e) != (4, false) {
                *e = Expr::cast(false, 4, std::mem::replace(e, Expr::Imm(0)));
            }
        }
    }

    fn expr(&mut self, e: &mut Expr, want: Want) {
        match e {
            Expr::Reg(r) if reg_bytes(r) == 4 && want == Want::Full => {
                let (n, signed) = self.declared(r);
                if n == 4 && signed {
                    self.widened.insert(key(r).to_string());
                }
                if n == 4 && signed || n == 8 && !self.zero_upper.contains(key(r)) {
                    *e = Expr::cast(false, 4, e.clone());
                }
            }
            Expr::Mem { addr, .. } => self.expr(addr, Want::Full),
            Expr::Field { base, .. } => self.expr(base, Want::Full),
            Expr::Ternary { cond, a, b } => {
                self.expr(cond, Want::Full);
                self.expr(a, want);
                self.expr(b, want);
            }
            Expr::LNot(e) => self.expr(e, Want::Full),
            Expr::Func { name, args } => {
                let size = match *name {
                    "(int8_t)" | "(uint8_t)" => Want::Low(1),
                    "(int16_t)" | "(uint16_t)" => Want::Low(2),
                    "(int32_t)" | "(uint32_t)" | "__umulh32" | "__mulh32" => Want::Low(4),
                    _ => Want::Full,
                };
                args.iter_mut().for_each(|a| self.expr(a, size));
                // Nor does one to more bytes than are used.
                if let (Want::Low(used), Want::Low(n), true) = (want, size, name.starts_with('(')) {
                    if used <= n && !self.is_float(&args[0]) {
                        *e = args.remove(0);
                        return;
                    }
                }
                // A cast to the declared type says nothing.
                if let ("(int32_t)" | "(uint32_t)" | "(int64_t)" | "(uint64_t)", [Expr::Reg(r)]) =
                    (*name, args.as_slice())
                {
                    let to = (if name.contains("64") { 8 } else { 4 }, !name.contains('u'));
                    let typed = matches!(self.types.get(key(r)), Some(Ty::Int(_) | Ty::Uint(_)));
                    if typed && reg_bytes(r) == to.0 && self.declared(r) == to {
                        *e = args.remove(0);
                    }
                }
            }
            Expr::Un { e: inner, .. } => {
                self.expr(inner, want);
                if want == Want::Full && self.ctype(inner).0 < 8 && value_bytes(inner) > 2 {
                    self.widen(inner);
                }
            }
            Expr::Bin { op, l, r } if op.is_cmp() => {
                // In a comparison of two 32-bit values the sign does not matter
                // for equality, and the others state it.
                let equality = matches!(op, BinOp::Eq | BinOp::Ne);
                let small = |e: &Expr| value_bytes(e) <= 4 || self.ctype(e).0 <= 4;
                if equality && small(l) && small(r) {
                    for e in [l, r] {
                        self.expr(e, Want::Low(4));
                        if self.ctype(e).0 > 4 {
                            **e = Expr::cast(false, 4, std::mem::replace(&mut **e, Expr::Imm(0)));
                        }
                    }
                } else {
                    self.expr(l, Want::Full);
                    self.expr(r, Want::Full);
                }
            }
            Expr::Bin { op, l, r } => {
                use BinOp::*;
                match op {
                    Shr | Sar | Div | Rem => {
                        self.expr(l, Want::Full);
                        self.expr(r, Want::Full);
                    }
                    Shl => {
                        self.expr(l, want);
                        self.expr(r, Want::Full);
                    }
                    And => {
                        // Bits outside a constant mask do not matter.
                        let mask = |e: &Expr| match e {
                            Expr::Imm(v) if *v >= 0 => Some(value_bytes(e).max(4)),
                            _ => None,
                        };
                        let want = match mask(l).or(mask(r)) {
                            Some(n) if n < 8 => Want::Low(4),
                            _ => want,
                        };
                        self.expr(l, want);
                        self.expr(r, want);
                    }
                    _ => {
                        self.expr(l, want);
                        self.expr(r, want);
                    }
                }
                let negative = |e: &Expr| matches!(e, Expr::Imm(v) if *v < 0);
                let grows = matches!(op, Add | Sub | Mul | Shl)
                    || matches!(op, Or | Xor) && (negative(l) || negative(r));
                if grows && want == Want::Full && !self.is_float(l) && !self.is_float(r) {
                    let t = if *op == Shl { self.ctype(l).0 } else { self.ctype(l).0.max(self.ctype(r).0) };
                    if t < 8 && !fits_int(op, l, r) {
                        if matches!(**l, Expr::Imm(_)) && *op != Shl {
                            self.widen(r);
                        } else {
                            self.widen(l);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn widen(&self, e: &mut Expr) {
        *e = Expr::cast(false, 8, std::mem::replace(e, Expr::Imm(0)));
    }

    fn is_float(&self, e: &Expr) -> bool {
        match e {
            Expr::Reg(r) => r.contains("mm"),
            Expr::Mem { size, .. } => size & FLOAT != 0,
            Expr::Raw(_) => true,
            Expr::Func { name, args } => {
                matches!(*name, "(float)" | "(double)" | "fabs" | "__merge_low" | "__bits_to_float" | "__bits_to_double")
                    || (!name.starts_with('(') && args.iter().any(|a| self.is_float(a)))
            }
            Expr::Bin { op, l, r } => !op.is_cmp() && (self.is_float(l) || self.is_float(r)),
            Expr::Un { op: UnOp::Neg, e } => self.is_float(e),
            Expr::Ternary { a, b, .. } => self.is_float(a) || self.is_float(b),
            _ => false,
        }
    }
}

/// Is `l op r` the same when computed in an `int`, and not negative?
fn fits_int(op: &BinOp, l: &Expr, r: &Expr) -> bool {
    let bytes = |e: &Expr| match e {
        Expr::Imm(v) if *v < 0 => 8,
        e => value_bytes(e),
    };
    match op {
        BinOp::Add => bytes(l) <= 2 && bytes(r) <= 2,
        BinOp::Mul => bytes(l) + bytes(r) <= 3,
        BinOp::Shl => matches!(r, Expr::Imm(n) if bytes(l) as i64 * 8 + n < 32),
        _ => false,
    }
}
