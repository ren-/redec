//! What the last flag-setting instruction compared, and the C condition each
//! jcc, setcc or cmovcc takes from it. A condition that cannot be proven from
//! the operands is not produced at all: the caller prints it as unknown.

use crate::dataflow::{collect_regs, contains_mem, key, subst};
use crate::ir::{BinOp, Expr};
use iced_x86::ConditionCode;

/// Operands read before the instruction ran, or its result after it did.
#[derive(Clone, Debug)]
pub enum Kind {
    /// `a - b`: cmp, sub, neg, dec. `res` is where the difference went.
    Sub { a: Expr, b: Expr, res: Option<Expr>, carry: bool },
    /// `a + b`: add, inc.
    Add { a: Expr, b: Expr, res: Expr, carry: bool },
    /// CF and OF are clear: test (`val` is read before), and/or/xor (after).
    Logic { val: Expr, after: bool },
    /// ZF and SF follow the result; `cf` is the bit shifted out, if known.
    Value { res: Expr, cf: Option<Expr> },
    /// ZF says whether `src` was zero; nothing else is defined.
    Zero { src: Expr },
    /// mul, imul: CF and OF say that the product did not fit, which for an
    /// unsigned one means that its upper half `high` is not zero.
    Mul { a: Expr, b: Expr, high: Option<Expr> },
    /// Only CF is defined.
    Carry { cf: Expr },
    /// Whatever these blocks left.
    Join(Vec<usize>),
    /// comiss and friends.
    Float { a: Expr, b: Expr },
}

#[derive(Clone, Debug)]
pub struct Flags {
    /// The instruction that set them, and the index of its block.
    pub ip: u64,
    pub block: usize,
    pub kind: Kind,
    /// Operand size in bytes.
    pub size: u8,
    /// Registers and memory the setter itself changed.
    pub own: Vec<String>,
    pub own_mem: bool,
    /// Changed since.
    pub later: Vec<String>,
    pub later_mem: bool,
    /// A jp before this point has ruled NaN out.
    pub ordered: bool,
}

/// A value to copy right before or after the flag-setting instruction, because
/// it is overwritten before the condition is used.
pub struct Capture {
    pub after: bool,
    pub dst: String,
    pub src: Expr,
}

fn bin(op: BinOp, l: Expr, r: Expr) -> Expr {
    Expr::Bin { op, l: Box::new(l), r: Box::new(r) }
}

fn sign_extend(v: i64, size: u8) -> i64 {
    let shift = 64 - 8 * size.clamp(1, 8) as u32;
    (v << shift) >> shift
}

fn zero_extend(v: i64, size: u8) -> i64 {
    let shift = 64 - 8 * size.clamp(1, 8) as u32;
    ((v as u64) << shift >> shift) as i64
}

/// An operand read as a signed or unsigned integer of `size` bytes.
pub fn typed(e: Expr, signed: bool, size: u8) -> Expr {
    match e {
        Expr::Imm(v) if signed => Expr::Imm(sign_extend(v, size)),
        Expr::Imm(v) => Expr::Imm(zero_extend(v, size)),
        e => Expr::cast(signed, size, e),
    }
}

/// `a op b` on integers of `size` bytes, with the signedness spelled out.
pub fn compare(op: BinOp, a: Expr, b: Expr, size: u8) -> Expr {
    use BinOp::*;
    match op {
        Ult | Ule | Ugt | Uge => bin(op, typed(a, false, size), typed(b, false, size)),
        Slt | Sle | Sgt | Sge => bin(op, typed(a, true, size), typed(b, true, size)),
        _ => {
            let negative = |e: &Expr| matches!(e, Expr::Imm(v) if sign_extend(*v, size) < 0);
            let force = negative(&a) || negative(&b);
            let side = |e: Expr| match e {
                Expr::Imm(v) if force => Expr::Imm(sign_extend(v, size)),
                e if size < 8 && !matches!(e, Expr::Imm(_)) && (force || may_be_wider(&e, size)) => {
                    Expr::cast(true, size, e)
                }
                e => e,
            };
            bin(op, side(a), side(b))
        }
    }
}

/// Can the C value of `e` have bits above `size` bytes?
fn may_be_wider(e: &Expr, size: u8) -> bool {
    match e {
        Expr::Mem { .. } | Expr::Raw(_) => false,
        // 8- and 16-bit names are printed as they are.
        Expr::Reg(r) => size == 4 && !r.starts_with("mem_"),
        Expr::Imm(v) => zero_extend(*v, size) != *v,
        Expr::Func { name, .. } => !name.starts_with('('),
        Expr::Bin { op: BinOp::And, l, r } => may_be_wider(l, size) && may_be_wider(r, size),
        _ => true,
    }
}

impl Flags {
    pub fn joined(preds: Vec<usize>, block: usize) -> Flags {
        Flags {
            ip: 0,
            block,
            kind: Kind::Join(preds),
            size: 0,
            own: Vec::new(),
            own_mem: false,
            later: Vec::new(),
            later_mem: false,
            ordered: false,
        }
    }

    /// Record what an instruction after the setter changed.
    pub fn touch(&mut self, regs: &[String], mem: bool) {
        for r in regs {
            let k = key(r);
            if !self.later.iter().any(|x| x == k) {
                self.later.push(k.to_string());
            }
        }
        self.later_mem |= mem;
    }

    /// `e` as it was before (or right after) the setter ran, copied there when
    /// something has changed it since.
    fn read(&self, e: &Expr, after: bool, caps: &mut Vec<Capture>) -> Expr {
        let suffix = if after { "after" } else { "before" };
        let mut regs = Vec::new();
        collect_regs(e, &mut regs);
        let changed = |k: &str| {
            self.later.iter().any(|x| x == k) || (!after && self.own.iter().any(|x| x == k))
        };
        let moved: Vec<String> = {
            let mut m: Vec<String> =
                regs.iter().map(|r| key(r).to_string()).filter(|k| changed(k)).collect();
            m.sort();
            m.dedup();
            m
        };
        let mem = contains_mem(e);
        if mem && (!moved.is_empty() || self.later_mem || (!after && self.own_mem)) {
            let dst = format!("mem_{suffix}");
            caps.push(Capture { after, dst: dst.clone(), src: e.clone() });
            return Expr::Reg(dst);
        }
        let mut e = e.clone();
        for k in moved {
            let dst = format!("{k}_{suffix}");
            subst(&mut e, &k, &Expr::reg(dst.clone()), &k);
            caps.push(Capture { after, src: Expr::reg(k), dst });
        }
        e
    }

    pub fn cond(&self, cc: ConditionCode, caps: &mut Vec<Capture>) -> Option<Expr> {
        use BinOp::*;
        use ConditionCode as C;
        let n = self.size;
        let zero = || Expr::Imm(0);
        // Conditions that only look at a result and its sign.
        let by_result = |cc: C, v: Expr| {
            let op = match cc {
                C::e => Eq,
                C::ne => Ne,
                C::s => Slt,
                C::ns => Sge,
                _ => return None,
            };
            Some(compare(op, v, zero(), n))
        };
        match &self.kind {
            Kind::Sub { a, b, res, carry } => {
                if let (Some(res), C::e | C::ne | C::s | C::ns) = (res, cc) {
                    return by_result(cc, self.read(res, true, caps));
                }
                if matches!(cc, C::b | C::ae | C::be | C::a) && !carry {
                    return None;
                }
                let op = match cc {
                    C::e => Eq,
                    C::ne => Ne,
                    C::l => Slt,
                    C::le => Sle,
                    C::g => Sgt,
                    C::ge => Sge,
                    C::b => Ult,
                    C::be => Ule,
                    C::a => Ugt,
                    C::ae => Uge,
                    C::s | C::ns | C::o | C::no => Eq, // decided below
                    _ => return None,
                };
                let a = self.read(a, false, caps);
                let b = self.read(b, false, caps);
                Some(match cc {
                    C::s | C::ns => {
                        let diff = if b == Expr::Imm(0) { a } else { bin(Sub, a, b) };
                        return by_result(cc, diff);
                    }
                    C::o | C::no => overflow("__sub_overflow", cc, a, b, n),
                    _ => compare(op, a, b, n),
                })
            }
            Kind::Add { a, b, res, carry } => match cc {
                C::e | C::ne | C::s | C::ns => by_result(cc, self.read(res, true, caps)),
                C::b | C::ae if *carry => {
                    let sum = self.read(res, true, caps);
                    let b = self.read(b, false, caps);
                    Some(compare(if cc == C::b { Ult } else { Uge }, sum, b, n))
                }
                C::l | C::le | C::g | C::ge => {
                    // a + imm < 0 without wrapping is a < -imm.
                    let Expr::Imm(v) = b else { return None };
                    let v = sign_extend(*v, n);
                    let neg = v.checked_neg().filter(|m| sign_extend(*m, n) == *m)?;
                    let op = match cc {
                        C::l => Slt,
                        C::le => Sle,
                        C::g => Sgt,
                        _ => Sge,
                    };
                    Some(compare(op, self.read(a, false, caps), Expr::Imm(neg), n))
                }
                C::o | C::no => {
                    let a = self.read(a, false, caps);
                    let b = self.read(b, false, caps);
                    Some(overflow("__add_overflow", cc, a, b, n))
                }
                _ => None,
            },
            Kind::Logic { val, after } => {
                let op = match cc {
                    C::e | C::be => Eq,
                    C::ne | C::a => Ne,
                    C::s | C::l => Slt,
                    C::ns | C::ge => Sge,
                    C::le => Sle,
                    C::g => Sgt,
                    C::b | C::o => return Some(Expr::Imm(0)),
                    C::ae | C::no => return Some(Expr::Imm(1)),
                    _ => return None,
                };
                Some(compare(op, self.read(val, *after, caps), zero(), n))
            }
            Kind::Value { res, cf } => match (cc, cf) {
                (C::b | C::ae, Some(cf)) => {
                    let bit = self.read(cf, false, caps);
                    Some(bin(if cc == C::b { Ne } else { Eq }, bit, zero()))
                }
                (C::e | C::ne | C::s | C::ns, _) => by_result(cc, self.read(res, true, caps)),
                _ => None,
            },
            Kind::Join(_) => None,
            Kind::Mul { a, b, high } => {
                let fits = match cc {
                    C::o | C::b => false,
                    C::no | C::ae => true,
                    _ => return None,
                };
                Some(match high {
                    Some(h) => {
                        let h = self.read(h, true, caps);
                        compare(if fits { Eq } else { Ne }, h, zero(), n)
                    }
                    None => {
                        let a = self.read(a, false, caps);
                        let b = self.read(b, false, caps);
                        overflow("__mul_overflow", if fits { C::no } else { C::o }, a, b, n)
                    }
                })
            }
            Kind::Zero { src } => match cc {
                C::e | C::ne => by_result(cc, self.read(src, false, caps)),
                _ => None,
            },
            Kind::Carry { cf } => match cc {
                C::b | C::ae => {
                    let bit = self.read(cf, false, caps);
                    Some(bin(if cc == C::b { Ne } else { Eq }, bit, zero()))
                }
                _ => None,
            },
            Kind::Float { a, b } => {
                // comiss clears OF and SF.
                let cc = match cc {
                    C::o | C::s | C::l => return Some(zero()),
                    C::no | C::ns | C::ge => return Some(Expr::Imm(1)),
                    C::le => C::e,
                    C::g => C::ne,
                    cc => cc,
                };
                let a = self.read(a, false, caps);
                let b = self.read(b, false, caps);
                let op = match (cc, self.ordered) {
                    (C::a, _) => Fgt,
                    (C::ae, _) => Fge,
                    (C::b, true) => Flt,
                    (C::be, true) => Fle,
                    (C::b, false) => FltNan,
                    (C::be, false) => FleNan,
                    (C::e, true) => Eq,
                    (C::ne, true) => Ne,
                    (C::e, false) => FeqNan,
                    (C::ne, false) => FneNum,
                    (C::p | C::np, true) => return Some(Expr::Imm((cc == C::np) as i64)),
                    (C::p, _) => return Some(Expr::func("isunordered", vec![a, b])),
                    (C::np, _) => {
                        return Some(Expr::LNot(Box::new(Expr::func("isunordered", vec![a, b]))))
                    }
                    _ => return None,
                };
                Some(bin(op, a, b))
            }
        }
    }
}

fn overflow(name: &'static str, cc: ConditionCode, a: Expr, b: Expr, size: u8) -> Expr {
    let f = Expr::func(name, vec![typed(a, true, size), typed(b, true, size)]);
    if cc == ConditionCode::o {
        f
    } else {
        Expr::LNot(Box::new(f))
    }
}
