//! A small, readability-oriented intermediate representation. It is not a
//! faithful machine-semantics IR (no flag modelling beyond conditions); its job
//! is to carry enough structure that the emitter can print legible pseudo-C.

use serde::Serialize;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr, // logical
    Sar, // arithmetic
    // comparisons
    Eq,
    Ne,
    Slt,
    Sle,
    Sgt,
    Sge,
    Ult,
    Ule,
    Ugt,
    Uge,
    // float comparisons, false when an operand is NaN
    Flt,
    Fle,
    Fgt,
    Fge,
    /// True when an operand is NaN.
    FltNan,
    FleNan,
    FeqNan,
    /// `a != b`, but false when an operand is NaN.
    FneNum,
}

impl BinOp {
    pub fn c_op(&self) -> &'static str {
        use BinOp::*;
        match self {
            Add => "+",
            Sub => "-",
            Mul => "*",
            Div => "/",
            Rem => "%",
            And => "&",
            Or => "|",
            Xor => "^",
            Shl => "<<",
            Shr => ">>",
            Sar => ">>",
            Eq => "==",
            Ne => "!=",
            Slt | Ult | Flt => "<",
            Sle | Ule | Fle => "<=",
            Sgt | Ugt | Fgt => ">",
            Sge | Uge | Fge => ">=",
            FltNan => "< /*or NaN*/",
            FleNan => "<= /*or NaN*/",
            FeqNan => "== /*or NaN*/",
            FneNum => "!= /*not NaN*/",
        }
    }

    pub fn is_cmp(&self) -> bool {
        use BinOp::*;
        matches!(
            self,
            Eq | Ne | Slt | Sle | Sgt | Sge | Ult | Ule | Ugt | Uge | Flt | Fle | Fgt | Fge
                | FltNan | FleNan | FeqNan | FneNum
        )
    }
}

/// Marks a memory access size as a scalar float (4) or double (8).
pub const FLOAT: u8 = 0x80;

#[derive(Clone, Debug, Serialize, PartialEq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub enum Expr {
    Reg(String),
    Imm(i64),
    /// A resolved string literal (from a data reference).
    Str(String),
    /// A named global / symbol address.
    Sym(String),
    /// Address of a stack slot, as an offset from the stack pointer at function
    /// entry (the return address is at 0, locals are negative).
    StackAddr(i64),
    /// Memory access: *(sizeN*)(addr). `size` has [`FLOAT`] set for a scalar
    /// float or double.
    Mem { addr: Box<Expr>, size: u8 },
    Bin {
        op: BinOp,
        l: Box<Expr>,
        r: Box<Expr>,
    },
    Un {
        op: UnOp,
        e: Box<Expr>,
    },
    /// Logical negation of a boolean condition: !(e).
    LNot(Box<Expr>),
    /// Struct field access: base->field. Produced by struct recovery from a
    /// `*(T*)(base + const)` memory access.
    Field { base: Box<Expr>, field: String },
    /// Conditional value: cond ? a : b (from cmovcc).
    Ternary {
        cond: Box<Expr>,
        a: Box<Expr>,
        b: Box<Expr>,
    },
    /// A value function of its operands that C has no operator for, or a cast
    /// (`name` is then the parenthesized type). `either(a, b)` means the code
    /// does not say which of the two registers carries the value.
    Func {
        name: &'static str,
        args: Vec<Expr>,
    },
    /// A call used as a value (its return in rax/eax).
    Call {
        target: Box<Expr>,
        name: Option<String>,
    },
    /// Fallback: raw instruction text we did not lift.
    Raw(String),
}

impl Expr {
    pub fn reg(name: impl Into<String>) -> Expr {
        Expr::Reg(name.into())
    }
    pub fn func(name: &'static str, args: Vec<Expr>) -> Expr {
        Expr::Func { name, args }
    }
    /// `e` read as a signed or unsigned integer of `size` bytes.
    pub fn cast(signed: bool, size: u8, e: Expr) -> Expr {
        let name = match (signed, size) {
            (true, 1) => "(int8_t)",
            (true, 2) => "(int16_t)",
            (true, 4) => "(int32_t)",
            (true, _) => "(int64_t)",
            (false, 1) => "(uint8_t)",
            (false, 2) => "(uint16_t)",
            (false, 4) => "(uint32_t)",
            (false, _) => "(uint64_t)",
        };
        match e {
            Expr::Func { name: n, .. } if n == name => e,
            e => Expr::func(name, vec![e]),
        }
    }
    pub fn either(a: Expr, b: Expr) -> Expr {
        Expr::func("either", vec![a, b])
    }
    pub fn boxed(self) -> Box<Expr> {
        Box::new(self)
    }
}

/// C name of the stack slot at `off` from the entry stack pointer.
pub fn stack_name(off: i64) -> String {
    if off < 0 {
        format!("var_{:x}", off.unsigned_abs())
    } else if off < 8 {
        format!("retaddr_{:x}", off)
    } else {
        format!("arg_{:x}", off)
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub enum Stmt {
    /// dst = src
    Assign { dst: Expr, src: Expr },
    /// *(sizeN*)(addr) = src
    Store { addr: Expr, size: u8, src: Expr },
    /// call target; optional return destination; recovered arguments.
    Call {
        target: Expr,
        name: Option<String>,
        ret: Option<Expr>,
        args: Vec<Expr>,
        /// Argument registers written before the call that are not in `args`,
        /// because the value has another use and the slot another register.
        also: Vec<&'static str>,
        /// The same where the callee may still read the register, so the write
        /// has to stay.
        extra: Vec<&'static str>,
        /// Stack pointer at the call, relative to function entry, when known.
        sp: Option<i64>,
        /// Volatile registers the callee may change, as a [`crate::clobber::Set`].
        clobbers: u64,
        /// Argument registers the callee reads, as [`crate::clobber::Callee::reads`].
        reads: u8,
        /// Those it may read in code that was not followed.
        may_read: u8,
    },
    /// if (cond) goto target;
    Branch { cond: Expr, target: u64 },
    Goto(u64),
    /// Jump table dispatch: `targets[value]`.
    Switch { value: Expr, targets: Vec<u64> },
    Return(Option<Expr>),
    /// Untranslated instruction, kept verbatim as a comment-like statement. The
    /// registers it reads and writes keep dataflow honest around it.
    Asm {
        va: u64,
        text: String,
        defs: Vec<String>,
        uses: Vec<String>,
    },
    Nop,
}
