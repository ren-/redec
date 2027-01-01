//! Runs small generated functions on the processor and compares what they leave
//! behind with what the lifted statements say. Anything the lifter prints as
//! unknown counts as "no answer"; a wrong answer fails.
#![cfg(all(windows, target_arch = "x86_64"))]

mod common;
use common::*;
use iced_x86::{Code, Instruction, MemoryOperand, Register};
use redec_core::ir::{BinOp, Expr, Stmt, UnOp, FLOAT};
use redec_core::DecompiledFunction;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Native side

extern "system" {
    fn VirtualAlloc(at: *mut u8, size: usize, kind: u32, protect: u32) -> *mut u8;
}

struct Native(*mut u8);

impl Native {
    fn new() -> Native {
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), 0x1000, 0x3000, 0x40) };
        assert!(!p.is_null());
        Native(p)
    }
    fn load(&self, code: &[u8]) {
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), self.0, code.len()) };
    }
    /// rcx, rdx, r8 = memory, r9.
    fn run(&self, a: u64, b: u64, mem: *mut u64, c: u64) -> u64 {
        let f: extern "win64" fn(u64, u64, *mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(self.0) };
        f(a, b, mem, c)
    }
}

// ---------------------------------------------------------------------------
// C side: values with C types and the usual conversions

#[derive(Clone, Copy, Debug, PartialEq)]
enum V {
    /// `v` is kept extended to 64 bits according to `signed`.
    Int { v: u64, size: u8, signed: bool },
    F32(f32),
    F64(f64),
    /// The raw low bits of a vector register.
    Bits(u64),
    Unknown,
}

fn int(v: u64, size: u8, signed: bool) -> V {
    let shift = 64 - 8 * size as u32;
    let v = if signed {
        (((v << shift) as i64) >> shift) as u64
    } else {
        v << shift >> shift
    };
    V::Int { v, size, signed }
}

impl V {
    /// Bits as stored into `size` bytes.
    fn bits(self) -> Option<u64> {
        match self {
            V::Int { v, .. } | V::Bits(v) => Some(v),
            V::F32(f) => Some(f.to_bits() as u64),
            V::F64(f) => Some(f.to_bits()),
            V::Unknown => None,
        }
    }
    fn float(self, double: bool) -> Option<f64> {
        match self {
            V::F32(f) => Some(f as f64),
            V::F64(f) => Some(f),
            V::Bits(b) if double => Some(f64::from_bits(b)),
            V::Bits(b) => Some(f32::from_bits(b as u32) as f64),
            V::Int { v, signed: true, .. } => Some(v as i64 as f64),
            V::Int { v, .. } => Some(v as f64),
            V::Unknown => None,
        }
    }
    fn is_double(self) -> bool {
        matches!(self, V::F64(_))
    }
}

fn split(r: &str) -> (&str, u8, bool) {
    const NAMES: [(&str, &str, &str, &str, &str); 6] = [
        ("rax", "eax", "ax", "al", "ah"),
        ("rcx", "ecx", "cx", "cl", "ch"),
        ("rdx", "edx", "dx", "dl", "dh"),
        ("r8", "r8d", "r8w", "r8l", "-"),
        ("r9", "r9d", "r9w", "r9l", "-"),
        ("r10", "r10d", "r10w", "r10l", "-"),
    ];
    for (q, d, w, b, h) in NAMES {
        for (name, size) in [(q, 8), (d, 4), (w, 2), (b, 1)] {
            if r == name {
                return (q, size, false);
            }
        }
        if r == h {
            return (q, 1, true);
        }
    }
    (r, 8, false)
}

struct State {
    /// Bits of every variable, and the (bytes, signed) it is declared with.
    regs: HashMap<String, V>,
    types: HashMap<String, (u8, bool)>,
    /// Size of each struct field of the memory argument.
    fields: HashMap<String, u8>,
    base: u64,
    mem: Vec<u8>,
}

impl State {
    fn get(&self, r: &str) -> V {
        let (full, size, high) = split(r);
        match self.regs.get(full).copied().unwrap_or(V::Unknown) {
            V::Int { v, .. } if r == full => {
                let (size, signed) = self.types.get(r).copied().unwrap_or((8, false));
                int(v, size, signed)
            }
            V::Int { v, .. } => int(if high { v >> 8 } else { v }, size, false),
            v => v,
        }
    }
    fn set(&mut self, r: &str, v: V) {
        let (full, size, high) = split(r);
        if r.starts_with("xmm") || matches!(v, V::F32(_) | V::F64(_) | V::Bits(_)) {
            self.regs.insert(r.into(), v);
            return;
        }
        if r == full {
            let size = self.types.get(r).map_or(8, |t| t.0);
            self.regs.insert(r.into(), v.bits().map_or(V::Unknown, |v| int(v, size, false)));
            return;
        }
        let old = self.regs.get(full).and_then(|v| v.bits());
        let new = v.bits().and_then(|v| match (size, high) {
            (2, _) => Some(old? & !0xffff | v & 0xffff),
            (_, false) => Some(old? & !0xff | v & 0xff),
            _ => Some(old? & !0xff00 | (v & 0xff) << 8),
        });
        self.regs.insert(full.into(), new.map_or(V::Unknown, |v| int(v, 8, false)));
    }
    fn slot(&self, addr: &Expr, size: u8) -> Option<std::ops::Range<usize>> {
        let at = self.eval(addr).bits()?.wrapping_sub(self.base) as usize;
        let n = (size & !FLOAT) as usize;
        (at + n <= self.mem.len()).then_some(at..at + n)
    }
    fn store(&mut self, addr: &Expr, size: u8, src: &Expr) -> bool {
        let (Some(r), Some(v)) = (self.slot(addr, size), self.eval(src).bits()) else {
            return false;
        };
        let n = r.len();
        self.mem[r].copy_from_slice(&v.to_le_bytes()[..n]);
        true
    }
    fn field(&self, base: &Expr, field: &str) -> Option<(Expr, u8)> {
        let at = match field.strip_prefix("field_m") {
            Some(n) => -i64::from_str_radix(n, 16).ok()?,
            None => i64::from_str_radix(field.strip_prefix("field_")?, 16).ok()?,
        };
        let addr = Expr::Bin {
            op: BinOp::Add,
            l: Box::new(Expr::cast(false, 8, base.clone())),
            r: Box::new(Expr::Imm(at)),
        };
        Some((addr, *self.fields.get(field)?))
    }
    fn eval(&self, e: &Expr) -> V {
        self.try_eval(e).unwrap_or(V::Unknown)
    }

    fn try_eval(&self, e: &Expr) -> Option<V> {
        Some(match e {
            Expr::Reg(r) => self.get(r),
            Expr::Imm(v) if i32::try_from(*v).is_ok() => int(*v as u64, 4, true),
            Expr::Imm(v) => int(*v as u64, 8, true),
            Expr::Field { base, field } => {
                let (addr, size) = self.field(base, field)?;
                self.eval(&Expr::Mem { addr: Box::new(addr), size })
            }
            Expr::Mem { addr, size } => {
                let mut b = [0u8; 8];
                let r = self.slot(addr, *size)?;
                b[..r.len()].copy_from_slice(&self.mem[r]);
                let v = u64::from_le_bytes(b);
                match *size {
                    0x84 => V::F32(f32::from_bits(v as u32)),
                    0x88 => V::F64(f64::from_bits(v)),
                    n => int(v, n, false),
                }
            }
            Expr::Un { op, e } => match (op, promote(self.eval(e))) {
                (UnOp::Neg, V::F32(f)) => V::F32(-f),
                (UnOp::Neg, V::F64(f)) => V::F64(-f),
                (UnOp::Neg, V::Int { v, size, signed }) => int(v.wrapping_neg(), size, signed),
                (UnOp::Not, V::Int { v, size, signed }) => int(!v, size, signed),
                _ => return None,
            },
            Expr::LNot(e) => int((self.eval(e).bits()? == 0) as u64, 4, true),
            Expr::Ternary { cond, a, b } => {
                // Both branches decide the type: add a zero of the other's.
                let (a, b) = (self.eval(a), self.eval(b));
                let (v, other) = if self.eval(cond).bits()? != 0 { (a, b) } else { (b, a) };
                match other {
                    V::Int { size, signed, .. } => binary(&BinOp::Add, v, int(0, size, signed))?,
                    _ => v,
                }
            }
            Expr::Bin { op, l, r } => binary(op, self.eval(l), self.eval(r))?,
            Expr::Func { name, args } => self.call(name, args)?,
            _ => return None,
        })
    }

    fn call(&self, name: &str, args: &[Expr]) -> Option<V> {
        let a: Vec<V> = args.iter().map(|a| self.eval(a)).collect();
        let cast = |size, signed| match a[0] {
            // Out of range conversions give the "integer indefinite" value.
            V::F32(_) | V::F64(_) | V::Bits(_) => {
                let f = a[0].float(a[0].is_double())?.trunc();
                let limit = 2f64.powi(8 * size as i32 - 1);
                let v = if f >= -limit && f < limit { f as i64 as u64 } else { 1 << (8 * size as u32 - 1) };
                Some(int(v, size, signed))
            }
            v => Some(int(v.bits()?, size, signed)),
        };
        Some(match name {
            "(int8_t)" => cast(1, true)?,
            "(int16_t)" => cast(2, true)?,
            "(int32_t)" => cast(4, true)?,
            "(int64_t)" => cast(8, true)?,
            "(uint8_t)" => cast(1, false)?,
            "(uint16_t)" => cast(2, false)?,
            "(uint32_t)" => cast(4, false)?,
            "(uint64_t)" => cast(8, false)?,
            "(float)" => match a[0] {
                V::Int { v, signed: true, .. } => V::F32(v as i64 as f32),
                v => V::F32(v.float(true)? as f32),
            },
            "(double)" => V::F64(a[0].float(false)?),
            "__bits_to_float" => V::F32(f32::from_bits(a[0].bits()? as u32)),
            "__bits_to_double" => V::F64(f64::from_bits(a[0].bits()?)),
            "either" => a[0],
            "__float_to_bits" => int(a[0].bits()?, 8, false),
            "__umulh" => int(((a[0].bits()? as u128 * a[1].bits()? as u128) >> 64) as u64, 8, false),
            "__mulh" => {
                let m = |v: V| Some(v.bits()? as i64 as i128);
                int(((m(a[0])? * m(a[1])?) >> 64) as u64, 8, true)
            }
            "__umulh32" => {
                let m = |v: V| Some(v.bits()? as u32 as u64);
                int((m(a[0])? * m(a[1])?) >> 32, 4, false)
            }
            "__mulh32" => {
                let m = |v: V| Some(v.bits()? as i32 as i64);
                int(((m(a[0])? * m(a[1])?) >> 32) as u64, 4, true)
            }
            "isunordered" => {
                let d = a[0].is_double() || a[1].is_double();
                int((a[0].float(d)?.is_nan() || a[1].float(d)?.is_nan()) as u64, 4, true)
            }
            "__sub_overflow" | "__add_overflow" | "__mul_overflow" => {
                let (V::Int { v: x, size: n, .. }, V::Int { v: y, size: m, .. }) = (a[0], a[1]) else {
                    return None;
                };
                let n = match (&args[0], &args[1]) {
                    (Expr::Imm(_), _) => m,
                    (_, Expr::Imm(_)) => n,
                    _ => n.max(m),
                };
                let (x, y) = (x as i64 as i128, y as i64 as i128);
                let r = match name {
                    "__sub_overflow" => x - y,
                    "__add_overflow" => x + y,
                    _ => x * y,
                };
                let limit = 1i128 << (8 * n as u32 - 1);
                int((r < -limit || r >= limit) as u64, 4, true)
            }
            "fabs" => match a[0] {
                V::F32(f) => V::F32(f.abs()),
                V::F64(f) => V::F64(f.abs()),
                _ => return None,
            },
            _ => return None,
        })
    }
}

fn promote(v: V) -> V {
    match v {
        V::Int { v, size, .. } if size < 4 => int(v, 4, true),
        v => v,
    }
}

fn binary(op: &BinOp, a: V, b: V) -> Option<V> {
    use BinOp::*;
    let truth = |t: bool| Some(int(t as u64, 4, true));
    let ints = matches!((a, b), (V::Int { .. }, V::Int { .. }));
    if !ints {
        let double = a.is_double() || b.is_double();
        let (x, y) = (a.float(double)?, b.float(double)?);
        let nan = x.is_nan() || y.is_nan();
        let wrap = |v: f64| Some(if double { V::F64(v) } else { V::F32(v as f32) });
        return match op {
            Add => wrap(x + y),
            Sub => wrap(x - y),
            Mul => wrap(x * y),
            Div => wrap(x / y),
            Flt | Slt | Ult => truth(x < y),
            Fle | Sle | Ule => truth(x <= y),
            Fgt | Sgt | Ugt => truth(x > y),
            Fge | Sge | Uge => truth(x >= y),
            Eq => truth(x == y),
            Ne => truth(x != y),
            FltNan => truth(nan || x < y),
            FleNan => truth(nan || x <= y),
            FeqNan => truth(nan || x == y),
            FneNum => truth(!nan && x != y),
            _ => None,
        };
    }
    let (a, b) = (promote(a), promote(b));
    let (V::Int { v: x, size: n, signed: s }, V::Int { v: y, size: m, signed: t }) = (a, b) else {
        return None;
    };
    if matches!(op, Shl | Shr | Sar) {
        // Shifting by the width or more is undefined in C.
        if y >= 8 * n as u64 {
            return None;
        }
        return Some(match (op, s) {
            (Shl, _) => int(x << y, n, s),
            (_, true) => int(((x as i64) >> y) as u64, n, s),
            _ => int(x >> y, n, s),
        });
    }
    let size = n.max(m);
    let signed = match n.cmp(&m) {
        std::cmp::Ordering::Equal => s && t,
        std::cmp::Ordering::Greater => s,
        std::cmp::Ordering::Less => t,
    };
    let (V::Int { v: x, .. }, V::Int { v: y, .. }) = (int(x, size, signed), int(y, size, signed)) else {
        return None;
    };
    let (p, q) = (x as i64, y as i64);
    let less = if signed { p < q } else { x < y };
    Some(match op {
        Add => int(x.wrapping_add(y), size, signed),
        Sub => int(x.wrapping_sub(y), size, signed),
        Mul => int(x.wrapping_mul(y), size, signed),
        Div if signed => int(p.checked_div(q)? as u64, size, signed),
        Rem if signed => int(p.checked_rem(q)? as u64, size, signed),
        Div => int(x.checked_div(y)?, size, signed),
        Rem => int(x.checked_rem(y)?, size, signed),
        And => int(x & y, size, signed),
        Or => int(x | y, size, signed),
        Xor => int(x ^ y, size, signed),
        Eq => return truth(x == y),
        Ne => return truth(x != y),
        Slt | Ult => return truth(less),
        Sge | Uge => return truth(!less),
        Sle | Ule => return truth(less || x == y),
        Sgt | Ugt => return truth(!less && x != y),
        _ => return None,
    })
}

/// Follow the lifted statements from the entry to a return.
fn interpret(d: &DecompiledFunction, s: &mut State) -> V {
    let blocks = &d.lifted.blocks;
    let find = |va: u64| blocks.iter().position(|b| b.start == va);
    let mut at = find(TEXT).expect("entry block");
    for _ in 0..64 {
        let b = &blocks[at];
        let mut next = None;
        for st in &b.stmts {
            match st {
                Stmt::Assign { dst: Expr::Reg(r), src } => {
                    let v = s.eval(src);
                    s.set(r, v);
                }
                Stmt::Store { addr, size, src } => {
                    if !s.store(addr, *size, src) {
                        return V::Unknown;
                    }
                }
                Stmt::Assign { dst: Expr::Field { base, field }, src } => {
                    let (addr, size) = s.field(base, field).expect("a declared field");
                    if !s.store(&addr, size, src) {
                        return V::Unknown;
                    }
                }
                Stmt::Asm { defs, .. } => defs.iter().for_each(|r| {
                    s.regs.insert(split(r).0.into(), V::Unknown);
                }),
                Stmt::Branch { cond, target } => match s.eval(cond).bits() {
                    None => return V::Unknown,
                    Some(0) => {}
                    Some(_) => next = Some(*target),
                },
                Stmt::Goto(t) => next = Some(*t),
                Stmt::Return(Some(e)) => return s.eval(e),
                Stmt::Nop => {}
                other => panic!("unexpected {other:?}"),
            }
        }
        let taken = b.stmts.iter().find_map(|s| match s {
            Stmt::Branch { target, .. } => Some(*target),
            _ => None,
        });
        let next = next.or_else(|| {
            b.succ.iter().copied().find(|t| Some(*t) != taken).or(b.succ.first().copied())
        });
        at = match next.and_then(find) {
            Some(i) => i,
            None => panic!("{:#x} leads nowhere\n{}\n{:#?}", b.start, d.structured_c, b),
        };
    }
    panic!("does not end");
}

// ---------------------------------------------------------------------------
// Comparison

const VALUES: [u64; 30] = [
    0, 1, 2, 3, 0x7f, 0x80, 0x81, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x7fff_ffff, 0x8000_0000,
    0x8000_0001, 0xffff_ffff, 0x1_0000_0000, 0x7fff_ffff_ffff_ffff, 0x8000_0000_0000_0000,
    0x8000_0000_0000_0001, u64::MAX, u64::MAX - 1, 0xffff_ffff_0000_0000, 0xffff_ff80,
    // 1.0f, -1.5f, -0.0f, NaN, infinity
    0x3f80_0000, 0xbfc0_0000, 0x1234_5678_9abc_def0, 0x7fc0_0000, 0x7f80_0000, 0x40,
];
const MEMORY: [u64; 4] = [0xffff_ffff_8000_007f, 5, 0x0000_0001_bf80_0000, 0x8000_8080_3f80_0000];

#[derive(Default)]
struct Tally {
    right: usize,
    unknown: usize,
}

/// Field sizes, variable types and the size of the return type, from the C.
fn declarations(c: &str) -> (HashMap<String, u8>, HashMap<String, (u8, bool)>, u8) {
    let parse = |ty: &str| match ty {
        "uint8_t" => (1, false),
        "uint16_t" => (2, false),
        "uint32_t" => (4, false),
        "int8_t" => (1, true),
        "int16_t" => (2, true),
        "int32_t" => (4, true),
        "int64_t" => (8, true),
        "float" => (0x84, false),
        "double" => (0x88, false),
        _ => (8, false),
    };
    let (mut fields, mut types, mut ret) = (HashMap::new(), HashMap::new(), 8);
    for l in c.lines() {
        if let Some((head, params)) = l.split_once(" sub_140001000(").filter(|_| l.ends_with('{')) {
            ret = parse(head).0;
            for p in params.trim_end_matches(") {").split(", ") {
                if let Some((ty, name)) = p.rsplit_once(' ') {
                    types.insert(name.to_string(), parse(ty));
                }
            }
        } else if let Some((ty, name)) = l.strip_prefix("    ").and_then(|l| l.split_once(' ')) {
            let Some((name, _)) = name.split_once(';') else { continue };
            if name.starts_with("field_") {
                fields.insert(name.to_string(), parse(ty).0);
            } else if !name.contains(' ') && !ty.ends_with(':') {
                types.entry(name.to_string()).or_insert(parse(ty));
            }
        }
    }
    (fields, types, ret)
}

fn show(insns: &[Instruction], d: &DecompiledFunction) -> String {
    let asm: String = insns.iter().map(|i| format!("    {i}\n")).collect();
    format!("{asm}{}", d.structured_c)
}

fn check(native: &Native, insns: &[Instruction], inputs: &[(u64, u64)], tally: &mut Tally) {
    let code = assemble(insns);
    native.load(&code);
    let d = decompile(&code);
    let (fields, types, ret) = declarations(&d.structured_c);
    for &(a, b) in inputs {
        let mut real = MEMORY;
        let c = a.rotate_left(17) ^ b;
        let want = native.run(a, b, real.as_mut_ptr(), c);
        let base = 0x10_0000;
        let mut s = State {
            regs: HashMap::new(),
            fields: fields.clone(),
            types: types.clone(),
            base,
            mem: MEMORY.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        for (r, v) in [("rcx", a), ("rdx", b), ("r8", base), ("r9", c)] {
            s.regs.insert(r.into(), int(v, 8, false));
        }
        let got = interpret(&d, &mut s);
        let want = want << (64 - 8 * ret as u32) >> (64 - 8 * ret as u32);
        let Some(got) = got.bits().map(|v| v << (64 - 8 * ret as u32) >> (64 - 8 * ret as u32)) else {
            tally.unknown += 1;
            continue;
        };
        let got_mem: Vec<u64> =
            s.mem.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        // The sign and payload of a NaN are nobody's business.
        let same_half = |x: u32, y: u32| x == y || f32::from_bits(x).is_nan() && f32::from_bits(y).is_nan();
        let same = |x: u64, y: u64| {
            same_half(x as u32, y as u32) && same_half((x >> 32) as u32, (y >> 32) as u32)
        };
        assert!(
            got == want && got_mem.iter().zip(real).all(|(x, y)| same(*x, y)),
            "inputs {a:#x} {b:#x}: the processor gives {want:#x} {real:x?}, the C {got:#x} {got_mem:x?}\n{}",
            show(insns, &d)
        );
        tally.right += 1;
    }
}

fn pairs() -> Vec<(u64, u64)> {
    VALUES.iter().flat_map(|&a| VALUES.iter().map(move |&b| (a, b))).collect()
}

fn rr(c: Code, a: Register, b: Register) -> Instruction {
    Instruction::with2(c, a, b).unwrap()
}
fn ri(c: Code, a: Register, v: i32) -> Instruction {
    Instruction::with2(c, a, v).unwrap()
}
fn labelled(mut i: Instruction, label: u64) -> Instruction {
    i.set_ip(label);
    i
}

const SETCC: [Code; 16] = [
    Code::Seto_rm8, Code::Setno_rm8, Code::Setb_rm8, Code::Setae_rm8, Code::Sete_rm8,
    Code::Setne_rm8, Code::Setbe_rm8, Code::Seta_rm8, Code::Sets_rm8, Code::Setns_rm8,
    Code::Setp_rm8, Code::Setnp_rm8, Code::Setl_rm8, Code::Setge_rm8, Code::Setle_rm8,
    Code::Setg_rm8,
];
const JCC: [Code; 16] = [
    Code::Jo_rel8_64, Code::Jno_rel8_64, Code::Jb_rel8_64, Code::Jae_rel8_64, Code::Je_rel8_64,
    Code::Jne_rel8_64, Code::Jbe_rel8_64, Code::Ja_rel8_64, Code::Js_rel8_64, Code::Jns_rel8_64,
    Code::Jp_rel8_64, Code::Jnp_rel8_64, Code::Jl_rel8_64, Code::Jge_rel8_64, Code::Jle_rel8_64,
    Code::Jg_rel8_64,
];
const CMOV: [Code; 16] = [
    Code::Cmovo_r32_rm32, Code::Cmovno_r32_rm32, Code::Cmovb_r32_rm32, Code::Cmovae_r32_rm32,
    Code::Cmove_r32_rm32, Code::Cmovne_r32_rm32, Code::Cmovbe_r32_rm32, Code::Cmova_r32_rm32,
    Code::Cmovs_r32_rm32, Code::Cmovns_r32_rm32, Code::Cmovp_r32_rm32, Code::Cmovnp_r32_rm32,
    Code::Cmovl_r32_rm32, Code::Cmovge_r32_rm32, Code::Cmovle_r32_rm32, Code::Cmovg_r32_rm32,
];

/// Instructions that set flags from rcx and rdx, at every width.
fn setters() -> Vec<Vec<Instruction>> {
    use Register::*;
    let mut v: Vec<Vec<Instruction>> = Vec::new();
    let widths = [
        (CL, DL, [Code::Cmp_r8_rm8, Code::Sub_r8_rm8, Code::Add_r8_rm8, Code::And_r8_rm8, Code::Or_r8_rm8, Code::Xor_r8_rm8]),
        (CX, DX, [Code::Cmp_r16_rm16, Code::Sub_r16_rm16, Code::Add_r16_rm16, Code::And_r16_rm16, Code::Or_r16_rm16, Code::Xor_r16_rm16]),
        (ECX, EDX, [Code::Cmp_r32_rm32, Code::Sub_r32_rm32, Code::Add_r32_rm32, Code::And_r32_rm32, Code::Or_r32_rm32, Code::Xor_r32_rm32]),
        (RCX, RDX, [Code::Cmp_r64_rm64, Code::Sub_r64_rm64, Code::Add_r64_rm64, Code::And_r64_rm64, Code::Or_r64_rm64, Code::Xor_r64_rm64]),
    ];
    for (a, b, codes) in widths {
        v.extend(codes.iter().map(|&c| vec![rr(c, a, b)]));
    }
    for (c, a) in [(Code::Test_rm8_r8, CL), (Code::Test_rm16_r16, CX), (Code::Test_rm32_r32, ECX), (Code::Test_rm64_r64, RCX)] {
        v.push(vec![rr(c, a, a)]);
    }
    v.push(vec![rr(Code::Test_rm8_r8, CL, DL)]);
    v.push(vec![rr(Code::Test_rm32_r32, ECX, EDX)]);
    for (c, a) in [
        (Code::Inc_rm8, CL), (Code::Inc_rm32, ECX), (Code::Inc_rm64, RCX), (Code::Dec_rm8, CL),
        (Code::Dec_rm32, ECX), (Code::Dec_rm64, RCX), (Code::Neg_rm8, CL), (Code::Neg_rm32, ECX),
        (Code::Neg_rm64, RCX),
    ] {
        v.push(vec![Instruction::with1(c, a).unwrap()]);
    }
    for imm in [-128, -1, 0, 1, 127] {
        for (c, a) in [
            (Code::Cmp_rm8_imm8, CL), (Code::Cmp_rm16_imm8, CX), (Code::Cmp_rm32_imm8, ECX),
            (Code::Cmp_rm64_imm8, RCX), (Code::Sub_rm32_imm8, ECX), (Code::Add_rm8_imm8, CL),
            (Code::Add_rm32_imm8, ECX), (Code::Add_rm64_imm8, RCX), (Code::And_rm32_imm8, ECX),
        ] {
            v.push(vec![ri(c, a, imm)]);
        }
    }
    for n in [1, 4, 31] {
        for (c, a) in [
            (Code::Shl_rm32_imm8, ECX), (Code::Shr_rm32_imm8, ECX), (Code::Sar_rm32_imm8, ECX),
            (Code::Shl_rm64_imm8, RCX), (Code::Shr_rm64_imm8, RCX), (Code::Sar_rm64_imm8, RCX),
            (Code::Bt_rm32_imm8, ECX), (Code::Bt_rm64_imm8, RCX),
        ] {
            v.push(vec![ri(c, a, n)]);
        }
    }
    v.push(vec![ri(Code::Shr_rm8_imm8, CL, 3)]);
    v.push(vec![rr(Code::Shl_rm32_CL, EDX, CL)]);
    v.push(vec![rr(Code::Bt_rm32_r32, ECX, EDX)]);
    for c in [Code::Imul_r32_rm32, Code::Imul_r64_rm64] {
        let (a, b) = if c == Code::Imul_r32_rm32 { (ECX, EDX) } else { (RCX, RDX) };
        v.push(vec![rr(c, a, b)]);
    }
    v.push(vec![rr(Code::Mov_r64_rm64, RAX, RCX), Instruction::with1(Code::Mul_rm64, R9).unwrap()]);
    v.push(vec![rr(Code::Mov_r32_rm32, EAX, ECX), Instruction::with1(Code::Mul_rm32, R9D).unwrap()]);
    v.push(vec![rr(Code::Mov_r32_rm32, EAX, ECX), Instruction::with1(Code::Imul_rm32, R9D).unwrap()]);
    v.push(vec![rr(Code::Bt_rm64_r64, RCX, RDX)]);
    // Borrow into a second subtraction, carry into a second addition.
    v.push(vec![rr(Code::Cmp_r32_rm32, ECX, EDX), rr(Code::Sbb_r32_rm32, R9D, R9D)]);
    v.push(vec![rr(Code::Cmp_r64_rm64, RCX, RDX), rr(Code::Sbb_r64_rm64, R9, RDX)]);
    v.push(vec![rr(Code::Add_r64_rm64, RCX, RDX), ri(Code::Adc_rm64_imm8, R9, 0)]);
    v.push(vec![rr(Code::Add_r32_rm32, ECX, EDX), rr(Code::Adc_r32_rm32, R9D, EDX)]);
    // Memory operands, read only and read-write.
    let m = |at| MemoryOperand::with_base_displ(R8, at);
    for c in [Code::Cmp_r32_rm32, Code::Sub_r32_rm32, Code::Add_r32_rm32] {
        v.push(vec![Instruction::with2(c, ECX, m(4)).unwrap()]);
    }
    for c in [Code::Cmp_rm32_r32, Code::Sub_rm32_r32, Code::Add_rm32_r32, Code::And_rm32_r32] {
        v.push(vec![Instruction::with2(c, m(4), ECX).unwrap()]);
    }
    v.push(vec![Instruction::with1(Code::Dec_rm32, m(8)).unwrap()]);
    v.push(vec![Instruction::with2(Code::Cmp_rm8_imm8, m(0), 0x7f).unwrap()]);
    // Float compares on the input bits.
    for c in [Code::Comiss_xmm_xmmm32, Code::Ucomiss_xmm_xmmm32] {
        v.push(vec![
            rr(Code::Movd_xmm_rm32, XMM0, ECX),
            rr(Code::Movd_xmm_rm32, XMM1, EDX),
            rr(c, XMM0, XMM1),
        ]);
    }
    v.push(vec![
        rr(Code::Movq_xmm_rm64, XMM0, RCX),
        rr(Code::Movq_xmm_rm64, XMM1, RDX),
        rr(Code::Comisd_xmm_xmmm64, XMM0, XMM1),
    ]);
    v
}

/// Every flag setter with every condition and boundary values, where the
/// operands are still there, overwritten since, and where a jump lies between.
#[test]
fn conditions_agree_with_the_processor() {
    use Register::*;
    let native = Native::new();
    let inputs = pairs();
    let mut tally = Tally::default();
    let mut without = Vec::new();
    for setter in setters() {
        for cc in 0..16 {
            let before = tally.right;
            let clear = ri(Code::Mov_r32_imm32, EAX, 0);
            let mut plain = vec![clear];
            plain.extend(&setter);
            let spoiled = {
                let mut v = plain.clone();
                v.push(rr(Code::Mov_r64_rm64, RCX, R9));
                v.push(ri(Code::Mov_r32_imm32, EDX, 77));
                v.push(Instruction::with2(Code::Mov_rm32_imm32, MemoryOperand::with_base_displ(R8, 4), 9).unwrap());
                v
            };
            // Every pair of values once, and a sample in the other settings.
            let sample: Vec<(u64, u64)> = inputs.iter().copied().skip(cc % 7).step_by(7).collect();
            for (start, inputs) in [(&plain, &inputs), (&spoiled, &sample)] {
                let mut v = start.clone();
                v.push(Instruction::with1(SETCC[cc], AL).unwrap());
                v.push(Instruction::with(Code::Retnq));
                check(&native, &v, inputs, &mut tally);

                let mut v = start.clone();
                v.push(Instruction::with_branch(JCC[cc], 1).unwrap());
                v.push(ri(Code::Mov_r32_imm32, EAX, 5));
                v.push(labelled(Instruction::with(Code::Retnq), 1));
                check(&native, &v, &sample, &mut tally);
            }
            // The flags cross into another block, and one that two paths reach.
            let mut v = vec![rr(Code::Mov_r32_rm32, EAX, R9D)];
            v.push(ri(Code::Test_rm32_imm32, R9D, 1));
            v.push(Instruction::with_branch(Code::Je_rel8_64, 1).unwrap());
            v.extend(&setter);
            v.push(Instruction::with_branch(Code::Jmp_rel8_64, 2).unwrap());
            v.push(labelled(rr(Code::Cmp_r32_rm32, EDX, ECX), 1));
            v.push(labelled(rr(CMOV[cc], EAX, ECX), 2));
            v.push(Instruction::with(Code::Retnq));
            check(&native, &v, &sample, &mut tally);
            if tally.right == before {
                without.push(format!("{} / {:?}", setter.last().unwrap(), SETCC[cc]));
            }
        }
    }
    println!("{} right, {} without an answer", tally.right, tally.unknown);
    // The parity of an integer result has no C operator.
    without.retain(|w| !w.contains("Setp") && !w.contains("Setnp"));
    assert!(without.is_empty(), "never answered: {without:#?}");
}

struct Random(u64);
impl Random {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 20) % n as u64) as usize
    }
    fn of<T: Copy>(&mut self, v: &[T]) -> T {
        v[self.next(v.len())]
    }
}

const R64: [Register; 5] = [Register::RAX, Register::RCX, Register::RDX, Register::R9, Register::R10];
const R32: [Register; 5] = [Register::EAX, Register::ECX, Register::EDX, Register::R9D, Register::R10D];
const R16: [Register; 5] = [Register::AX, Register::CX, Register::DX, Register::R9W, Register::R10W];
const R8L: [Register; 5] = [Register::AL, Register::CL, Register::DL, Register::R9L, Register::R10L];
const R8H: [Register; 3] = [Register::AH, Register::CH, Register::DH];

fn random_step(r: &mut Random, out: &mut Vec<Instruction>, no_flags: bool) {
    use Code::*;
    let (a, b) = (r.next(5), r.next(5));
    let at = r.next(24) as i64;
    let m = MemoryOperand::with_base_displ(Register::R8, at);
    let small = r.of(&[-128, -2, -1, 0, 1, 2, 7, 8, 16, 127]);
    let amount = r.of(&[1, 3, 7, 8, 16, 31]);
    let two = |c: Code, x: Register, y: Register| rr(c, x, y);
    let pick = r.next(if no_flags { 22 } else { 26 });
    // Mostly give a condition a compare to look at.
    if matches!(pick, 22 | 23) && r.next(4) != 0 {
        let c = r.next(4);
        let (x, y) = (r.next(5), r.next(5));
        out.push(match c {
            0 => two(Cmp_r64_rm64, R64[x], R64[y]),
            1 => two(Cmp_r32_rm32, R32[x], R32[y]),
            2 => two(r.of(&[Cmp_r8_rm8, Add_r8_rm8, Sub_r8_rm8]), R8L[x], R8L[y]),
            _ => ri(Cmp_rm32_imm8, R32[x], small),
        });
    }
    let step = match pick {
        0 | 1 => two(r.of(&[Mov_r64_rm64, Add_r64_rm64, Sub_r64_rm64, And_r64_rm64, Or_r64_rm64, Xor_r64_rm64, Imul_r64_rm64, Cmp_r64_rm64]), R64[a], R64[b]),
        2 | 3 => two(r.of(&[Mov_r32_rm32, Add_r32_rm32, Sub_r32_rm32, And_r32_rm32, Or_r32_rm32, Xor_r32_rm32, Imul_r32_rm32, Cmp_r32_rm32]), R32[a], R32[b]),
        4 => two(r.of(&[Mov_r16_rm16, Add_r16_rm16, Sub_r16_rm16, Xor_r16_rm16, Cmp_r16_rm16]), R16[a], R16[b]),
        5 => two(r.of(&[Mov_r8_rm8, Add_r8_rm8, Sub_r8_rm8, Or_r8_rm8, Cmp_r8_rm8]), R8L[a], R8L[b]),
        6 => two(r.of(&[Movzx_r32_rm8, Movsx_r32_rm8]), R32[a], R8L[b]),
        7 => two(r.of(&[Movzx_r32_rm16, Movsx_r32_rm16]), R32[a], R16[b]),
        8 => two(r.of(&[Movsx_r64_rm8, Movzx_r64_rm8]), R64[a], R8L[b]),
        9 => two(Movsxd_r64_rm32, R64[a], R32[b]),
        10 => two(r.of(&[Movzx_r32_rm8, Movsx_r32_rm8]), R32[a % 3], R8H[b % 3]),
        11 => two(Mov_r8_rm8, R8H[a % 3], R8L[b % 3]),
        12 => ri(r.of(&[Shl_rm32_imm8, Shr_rm32_imm8, Sar_rm32_imm8]), R32[a], amount),
        13 => ri(r.of(&[Shl_rm64_imm8, Shr_rm64_imm8, Sar_rm64_imm8]), R64[a], amount),
        14 => ri(r.of(&[Shr_rm8_imm8, Sar_rm8_imm8, Shl_rm8_imm8]), R8L[a], amount & 7),
        15 => ri(r.of(&[Add_rm32_imm8, Sub_rm32_imm8, And_rm32_imm8, Or_rm32_imm8, Cmp_rm32_imm8]), R32[a], small),
        16 => ri(r.of(&[Add_rm64_imm8, Sub_rm64_imm8, And_rm64_imm8, Cmp_rm64_imm8]), R64[a], small),
        17 => Instruction::with1(r.of(&[Neg_rm32, Not_rm32, Inc_rm32, Dec_rm32]), R32[a]).unwrap(),
        18 => Instruction::with(r.of(&[Cdqe, Cwde, Cbw, Cdq, Cqo])),
        19 => Instruction::with2(
            r.of(&[Lea_r64_m, Lea_r32_m]),
            R64[a],
            MemoryOperand::with_base_index_scale_displ_size(R64[b], R64[r.next(5)], r.of(&[1, 2, 4, 8]), small as i64, 1),
        )
        .map(|mut i| {
            if i.code() == Lea_r32_m {
                i.set_op0_register(R32[a]);
            }
            i
        })
        .unwrap(),
        20 => match r.next(5) {
            0 => Instruction::with2(Mov_r64_rm64, R64[a], m),
            1 => Instruction::with2(Mov_r32_rm32, R32[a], m),
            2 => Instruction::with2(Movzx_r32_rm8, R32[a], m),
            3 => Instruction::with2(Movsx_r32_rm16, R32[a], m),
            _ => Instruction::with2(Movsxd_r64_rm32, R64[a], m),
        }
        .unwrap(),
        21 => match r.next(5) {
            0 => Instruction::with2(Mov_rm64_r64, m, R64[a]),
            1 => Instruction::with2(Mov_rm32_r32, m, R32[a]),
            2 => Instruction::with2(Mov_rm8_r8, m, R8L[a]),
            3 => Instruction::with2(Add_rm32_r32, m, R32[a]),
            _ => Instruction::with2(Sub_rm8_r8, m, R8L[a]),
        }
        .unwrap(),
        22 => Instruction::with1(SETCC[r.next(16)], R8L[a]).unwrap(),
        23 => two(CMOV[r.next(16)], R32[a], R32[b]),
        24 => Instruction::with1(r.of(&[Mul_rm32, Imul_rm32, Mul_rm64, Imul_rm64]), R64[a])
            .map(|mut i| {
                if matches!(i.code(), Mul_rm32 | Imul_rm32) {
                    i.set_op0_register(R32[a]);
                }
                i
            })
            .unwrap(),
        // Division by a constant that cannot trap.
        _ => {
            out.push(ri(Mov_r32_imm32, Register::R10D, r.of(&[2, 3, 7, 10, 1000])));
            let (extend, divide, by) = match r.next(3) {
                0 => (Instruction::with(Cdq), Idiv_rm32, Register::R10D),
                1 => (Instruction::with(Cqo), Idiv_rm64, Register::R10),
                _ => (two(Xor_r32_rm32, Register::EDX, Register::EDX), Div_rm32, Register::R10D),
            };
            out.push(extend);
            if r.next(4) == 0 {
                out.push(two(Mov_r32_rm32, Register::R9D, Register::EDX));
            }
            Instruction::with1(divide, by).unwrap()
        }
    };
    out.push(step);
}

/// Random functions, with the registers folded into the result at the end.
#[test]
fn random_functions_agree_with_the_processor() {
    use Register::{R10, R9, RAX, RCX, RDX};
    let native = Native::new();
    let setting = |name: &str| std::env::var(name).ok().and_then(|v| v.parse().ok());
    let mut r = Random(0x9e37_79b9_7f4a_7c15 ^ setting("REDEC_SEED").unwrap_or(0));
    let inputs: Vec<(u64, u64)> = (0..40).map(|_| (r.of(&VALUES), r.of(&VALUES))).collect();
    let mut tally = Tally::default();
    for _ in 0..setting("REDEC_ROUNDS").unwrap_or(6000) {
        let mut v = vec![
            rr(Code::Mov_r64_rm64, RAX, R9),
            rr(Code::Mov_r64_rm64, R10, RCX),
        ];
        let steps = 2 + r.next(8);
        let jump = (r.next(2) == 0 && steps > 1).then(|| (1 + r.next(steps - 1), r.next(16)));
        let mut label = None;
        for i in 0..steps {
            if let Some((at, cc)) = jump {
                if i == at {
                    let (x, y) = (r.next(5), r.next(5));
                    v.push(rr(r.of(&[Code::Cmp_r32_rm32, Code::Sub_r32_rm32]), R32[x], R32[y]));
                    v.push(Instruction::with_branch(JCC[cc], 1).unwrap());
                    label = Some(i + 1 + r.next(3));
                }
            }
            let first = v.len();
            random_step(&mut r, &mut v, i == 0);
            if label == Some(i) {
                v[first].set_ip(1);
                label = None;
            }
        }
        let mut end = rr(Code::Xor_r64_rm64, RAX, RCX);
        if label.is_some() {
            end.set_ip(1);
        }
        v.push(end);
        v.push(rr(Code::Add_r64_rm64, RAX, RDX));
        v.push(rr(Code::Xor_r64_rm64, RAX, R9));
        v.push(rr(Code::Add_r64_rm64, RAX, R10));
        v.push(Instruction::with(Code::Retnq));
        check(&native, &v, &inputs, &mut tally);
    }
    println!("{} right, {} without an answer", tally.right, tally.unknown);
    assert!(tally.right > 3 * tally.unknown, "{} of {}", tally.unknown, tally.right);
}

/// Random float arithmetic and conversions between the register files.
#[test]
fn random_float_functions_agree_with_the_processor() {
    use Code::*;
    use Register::{EAX, ECX, EDX, R8, R9D, RAX, RCX, RDX, XMM0, XMM1, XMM2, XMM3};
    const X: [Register; 4] = [XMM0, XMM1, XMM2, XMM3];
    const G: [Register; 3] = [EAX, ECX, EDX];
    let bits = [0f32, -0.0, 1.0, -1.5, 3.25, 1e10, -7e-5, 255.5, f32::INFINITY, f32::NAN, 2147483648.0, -2147483648.0];
    let native = Native::new();
    let mut r = Random(0x2545_f491_4f6c_dd1d);
    let inputs: Vec<(u64, u64)> = bits
        .iter()
        .flat_map(|a| bits.iter().map(move |b| (a.to_bits() as u64, b.to_bits() as u64)))
        .collect();
    let mut tally = Tally::default();
    for _ in 0..2500 {
        let mut v = vec![
            rr(Movd_xmm_rm32, XMM0, ECX),
            rr(Movd_xmm_rm32, XMM1, EDX),
            rr(Cvtsi2ss_xmm_rm32, XMM2, R9D),
            rr(Movaps_xmm_xmmm128, XMM3, XMM1),
            ri(Mov_r32_imm32, EAX, 3),
        ];
        for _ in 0..2 + r.next(6) {
            let (a, b, g) = (r.of(&X), r.of(&X), r.of(&G));
            let m = MemoryOperand::with_base_displ(R8, 4 * r.next(4) as i64);
            let arithmetic = r.of(&[Addss_xmm_xmmm32, Subss_xmm_xmmm32, Mulss_xmm_xmmm32, Divss_xmm_xmmm32]);
            match r.next(9) {
                0..=2 => v.push(rr(arithmetic, a, b)),
                3 => v.push(Instruction::with2(arithmetic, a, m).unwrap()),
                4 => v.push(Instruction::with2(Movss_xmmm32_xmm, m, a).unwrap()),
                5 => v.push(rr(Cvttss2si_r32_xmmm32, g, a)),
                6 => v.push(rr(Cvtsi2ss_xmm_rm32, a, g)),
                7 => {
                    v.push(rr(r.of(&[Comiss_xmm_xmmm32, Ucomiss_xmm_xmmm32]), a, b));
                    v.push(rr(CMOV[r.next(16)], g, r.of(&G)));
                }
                // Through double and back.
                _ => {
                    v.push(rr(Cvtss2sd_xmm_xmmm32, a, b));
                    v.push(rr(r.of(&[Addsd_xmm_xmmm64, Mulsd_xmm_xmmm64]), a, a));
                    v.push(rr(Cvtsd2ss_xmm_xmmm64, a, a));
                }
            }
        }
        v.push(Instruction::with2(Movss_xmmm32_xmm, MemoryOperand::with_base_displ(R8, 16), XMM0).unwrap());
        v.push(Instruction::with2(Movss_xmmm32_xmm, MemoryOperand::with_base_displ(R8, 20), r.of(&X)).unwrap());
        v.push(rr(Mov_r64_rm64, RDX, RDX));
        v.push(ri(Shl_rm64_imm8, RDX, 20));
        v.push(rr(Add_r64_rm64, RAX, RCX));
        v.push(rr(Xor_r64_rm64, RAX, RDX));
        v.push(Instruction::with(Retnq));
        check(&native, &v, &inputs, &mut tally);
    }
    println!("{} right, {} without an answer", tally.right, tally.unknown);
    assert!(tally.right > 3 * tally.unknown, "{} of {}", tally.unknown, tally.right);
}
