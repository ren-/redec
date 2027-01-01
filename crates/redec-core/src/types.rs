//! Light type recovery. Infers a type per register-variable from how it is used
//! (dereferenced => pointer, signed/unsigned compares => signedness, xmm / float
//! ops => float, assigned a string => char*), detects parameters and the return
//! type from the x64 convention, and canonicalizes sub-registers to one variable.

use crate::dataflow::{canon, is_partial_reg, reg_bytes};
use crate::ir::{stack_name, BinOp, Expr, Stmt};
use crate::lift::{LiftedFunction, RetKind};
use crate::widths;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, PartialEq, Debug)]
pub enum Ty {
    Int(u8),
    Uint(u8),
    Float(u8),
    /// A whole vector register of this many bytes.
    Vector(u8),
    Ptr,
    Str,
    Void,
    /// Pointer to a recovered struct.
    StructPtr(String),
}

impl Ty {
    pub fn c(&self) -> String {
        match self {
            Ty::Int(n) => format!("int{}_t", n * 8),
            Ty::Uint(n) => format!("uint{}_t", n * 8),
            Ty::Float(4) => "float".into(),
            Ty::Float(_) => "double".into(),
            Ty::Vector(n) => crate::emit::ctype(*n).into(),
            Ty::Ptr => "void *".into(),
            Ty::Str => "char *".into(),
            Ty::Void => "void".into(),
            Ty::StructPtr(s) => format!("struct {} *", s),
        }
    }

    /// A plain scalar type for a field of the given size in bytes.
    fn scalar_for(size: u8) -> Ty {
        match size {
            1 => Ty::Uint(1),
            2 => Ty::Uint(2),
            4 => Ty::Uint(4),
            0x84 => Ty::Float(4),
            0x88 => Ty::Float(8),
            10 | 16 | 32 | 64 => Ty::Vector(size),
            _ => Ty::Uint(8),
        }
    }
}

#[derive(Clone)]
pub struct StructDef {
    pub name: String,
    /// (offset, field type), sorted by offset.
    pub fields: Vec<(i64, Ty)>,
}

pub struct TypeInfo {
    pub ret: Ty,
    pub params: Vec<(String, Ty)>,
    pub locals: Vec<(String, Ty)>,
    pub var_ty: HashMap<String, Ty>,
    pub structs: Vec<StructDef>,
}

impl TypeInfo {
    /// Recovered struct definitions, emitted before the function.
    pub fn struct_defs(&self) -> String {
        let mut s = String::new();
        for sd in &self.structs {
            s.push_str(&format!("struct {} {{\n", sd.name));
            for (off, ty) in &sd.fields {
                s.push_str(&format!("    {} {};  // +0x{:x}\n", ty.c(), field_name(*off), off));
            }
            s.push_str("};\n\n");
        }
        s
    }

    /// `int64_t name(char *rcx, int32_t rdx)`
    pub fn signature(&self, name: &str) -> String {
        let params = self
            .params
            .iter()
            .map(|(n, t)| format!("{} {}", t.c(), n))
            .collect::<Vec<_>>()
            .join(", ");
        format!("{} {}({})", self.ret.c(), name, params)
    }

    /// Local variable declarations, one per line, each prefixed with `indent`.
    pub fn decl_block(&self, indent: &str) -> String {
        let mut s = String::new();
        for (n, t) in &self.locals {
            s.push_str(&format!("{}{} {};\n", indent, t.c(), n));
        }
        s
    }
}

/// Infer types and parameters, then canonicalize register names in place.
pub fn analyze(func: &mut LiftedFunction) -> TypeInfo {
    let mut ev: HashMap<String, Evidence> = HashMap::new();

    for b in &func.blocks {
        for s in &b.stmts {
            collect_stmt(s, &mut ev);
        }
    }

    // Synthesize structs for pointers accessed at structured offsets.
    let mut var_ty: HashMap<String, Ty> = HashMap::new();
    let mut structs: Vec<StructDef> = Vec::new();
    let mut struct_regs: BTreeSet<String> = BTreeSet::new();
    for (reg, e) in &ev {
        let structy = !e.string
            && !e.float
            && (e.fields.len() >= 2 || e.fields.keys().any(|&o| o != 0));
        if structy {
            let sname = format!("{}_t", reg);
            let fields = e
                .fields
                .iter()
                .map(|(off, sz)| (*off, Ty::scalar_for(*sz)))
                .collect();
            structs.push(StructDef {
                name: sname.clone(),
                fields,
            });
            struct_regs.insert(reg.clone());
            var_ty.insert(reg.clone(), Ty::StructPtr(sname));
        } else {
            var_ty.insert(reg.clone(), e.resolve());
        }
    }
    structs.sort_by(|a, b| a.name.cmp(&b.name));

    // A 32-bit variable whose sign nothing tells is unsigned if that saves casts.
    for r in widths::read_as_unsigned(func, &var_ty) {
        if ev.get(&r).is_some_and(|e| e.signed.is_none()) {
            var_ty.insert(r, Ty::Uint(4));
        }
    }
    let narrow_ret = widths::make_explicit(func, &var_ty);

    // Rewrite clean field accesses to base->field_off.
    let fields = Fields {
        sizes: ev
            .iter()
            .filter(|(reg, _)| struct_regs.contains(*reg))
            .map(|(reg, e)| (reg.clone(), e.fields.clone()))
            .collect(),
    };
    for b in &mut func.blocks {
        for s in &mut b.stmts {
            fields.stmt(s);
        }
    }

    // Parameters: convention registers live at entry (from dataflow).
    let params: Vec<(String, Ty)> = func
        .params
        .iter()
        .map(|r| {
            // The register may hold whole vectors later; that says nothing about
            // the parameter.
            let ty = match var_ty.get(r) {
                None | Some(Ty::Vector(_)) if r.starts_with("xmm") => Ty::Float(4),
                t => t.cloned().unwrap_or(Ty::Int(8)),
            };
            (r.clone(), ty)
        })
        .collect();
    let param_names: BTreeSet<String> = params.iter().map(|(n, _)| n.clone()).collect();

    let returns_value = func
        .blocks
        .iter()
        .flat_map(|b| &b.stmts)
        .any(|s| matches!(s, Stmt::Return(Some(_))));
    let ret = match func.ret {
        _ if !returns_value => Ty::Void,
        RetKind::Float => Ty::Float(4),
        _ => match (narrow_ret, var_ty.get("rax")) {
            (Some(t), _) => t,
            (None, Some(t @ (Ty::Ptr | Ty::Str | Ty::StructPtr(_) | Ty::Uint(8)))) => t.clone(),
            _ => Ty::Int(8),
        },
    };

    // Locals: everything else used, except the stack pointer and the params.
    let mut locals = Vec::new();
    let mut seen = BTreeSet::new();
    for b in &func.blocks {
        for s in &b.stmts {
            for u in stmt_uses(s).into_iter().chain(stmt_def(s)) {
                if u == "rsp" || param_names.contains(&u) || !seen.insert(u.clone()) {
                    continue;
                }
                let ty = var_ty.get(&u).cloned().unwrap_or(Ty::Int(8));
                locals.push((u, ty));
            }
        }
    }

    // Stack slots, declared at the widest size they are accessed with.
    let mut slots: BTreeMap<i64, u8> = BTreeMap::new();
    for b in &func.blocks {
        for s in &b.stmts {
            stmt_slots(s, &mut slots);
        }
    }
    for (off, size) in &mut slots {
        // Only its address is known.
        if *size == 0 {
            *size = 8;
        }
        locals.push((stack_name(*off), Ty::scalar_for(*size)));
    }
    // An access of another size than the declared one says so.
    for s in func.blocks.iter_mut().flat_map(|b| &mut b.stmts) {
        slot_sizes(s, &slots);
    }

    // Canonicalize register names in the IR for consistent output.
    for b in &mut func.blocks {
        for s in &mut b.stmts {
            rename_stmt(s);
        }
    }

    TypeInfo {
        ret,
        params,
        locals,
        var_ty,
        structs,
    }
}

/// Record every stack slot a statement touches, with its access size.
fn stmt_slots(s: &Stmt, out: &mut BTreeMap<i64, u8>) {
    let mut note = |o: i64, size: u8| {
        let e = out.entry(o).or_insert(size);
        // A float mark only holds when nothing wider is there.
        let plain = crate::ir::FLOAT - 1;
        if size & plain > *e & plain {
            *e = size;
        }
    };
    fn walk(e: &Expr, note: &mut dyn FnMut(i64, u8)) {
        match e {
            Expr::StackAddr(o) => note(*o, 0),
            Expr::Mem { addr, size } => match addr.as_ref() {
                Expr::StackAddr(o) => note(*o, *size),
                other => walk(other, note),
            },
            Expr::Bin { l, r, .. } => {
                walk(l, note);
                walk(r, note);
            }
            Expr::Un { e, .. } | Expr::LNot(e) => walk(e, note),
            Expr::Field { base, .. } => walk(base, note),
            Expr::Ternary { cond, a, b } => {
                walk(cond, note);
                walk(a, note);
                walk(b, note);
            }
            Expr::Func { args, .. } => args.iter().for_each(|a| walk(a, note)),
            _ => {}
        }
    }
    match s {
        Stmt::Assign { dst, src } => {
            walk(dst, &mut note);
            walk(src, &mut note);
        }
        Stmt::Store { addr, size, src } => {
            match addr {
                Expr::StackAddr(o) => note(*o, *size),
                other => walk(other, &mut note),
            }
            walk(src, &mut note);
        }
        Stmt::Call { target, args, .. } => {
            walk(target, &mut note);
            args.iter().for_each(|a| walk(a, &mut note));
        }
        Stmt::Branch { cond, .. } => walk(cond, &mut note),
        Stmt::Switch { value, .. } => walk(value, &mut note),
        Stmt::Return(Some(e)) => walk(e, &mut note),
        _ => {}
    }
}

fn slot_sizes(s: &mut Stmt, slots: &BTreeMap<i64, u8>) {
    let explicit = |addr: &mut Expr, size: u8| {
        if let Expr::StackAddr(o) = addr {
            if slots.get(o).is_some_and(|&n| n != size) {
                *addr = Expr::func("(char *)", vec![addr.clone()]);
            }
        }
    };
    if let Stmt::Store { addr, size, .. } = s {
        explicit(addr, *size);
    }
    each_expr_mut(s, &mut |e| {
        if let Expr::Mem { addr, size } = e {
            explicit(addr, *size);
        }
    });
}

/// Visit every expression of a statement, outermost first.
fn each_expr_mut(s: &mut Stmt, f: &mut dyn FnMut(&mut Expr)) {
    fn walk(e: &mut Expr, f: &mut dyn FnMut(&mut Expr)) {
        f(e);
        match e {
            Expr::Mem { addr: e, .. } | Expr::Un { e, .. } | Expr::LNot(e) | Expr::Field { base: e, .. } => {
                walk(e, f)
            }
            Expr::Bin { l, r, .. } => {
                walk(l, f);
                walk(r, f);
            }
            Expr::Ternary { cond, a, b } => {
                walk(cond, f);
                walk(a, f);
                walk(b, f);
            }
            Expr::Func { args, .. } => args.iter_mut().for_each(|a| walk(a, f)),
            _ => {}
        }
    }
    match s {
        Stmt::Assign { dst: a, src: b } | Stmt::Store { addr: a, src: b, .. } => {
            walk(a, f);
            walk(b, f);
        }
        Stmt::Call { target, args, .. } => {
            walk(target, f);
            args.iter_mut().for_each(|a| walk(a, f));
        }
        Stmt::Branch { cond: e, .. } | Stmt::Switch { value: e, .. } | Stmt::Return(Some(e)) => walk(e, f),
        _ => {}
    }
}

pub(crate) fn field_name(off: i64) -> String {
    if off < 0 {
        format!("field_m{:x}", -off)
    } else {
        format!("field_{:x}", off)
    }
}

/// Field sizes of the registers that hold struct pointers.
struct Fields {
    sizes: HashMap<String, BTreeMap<i64, u8>>,
}

impl Fields {
    /// `base->field` for an access of exactly the field's size.
    fn field(&self, addr: &Expr, size: u8) -> Option<Expr> {
        let (base, off) = field_access(addr)?;
        (self.sizes.get(&canon_name(base))?.get(&off) == Some(&size)).then(|| Expr::Field {
            base: Box::new(Expr::Reg(base.to_string())),
            field: field_name(off),
        })
    }

    fn stmt(&self, s: &mut Stmt) {
        if let Stmt::Store { addr, size, src } = s {
            if let Some(dst) = self.field(addr, *size) {
                self.expr(src);
                *s = Stmt::Assign { dst, src: src.clone() };
                return;
            }
        }
        match s {
            Stmt::Assign { dst: a, src: b } | Stmt::Store { addr: a, src: b, .. } => {
                self.expr(a);
                self.expr(b);
            }
            Stmt::Call { target, args, .. } => {
                self.expr(target);
                args.iter_mut().for_each(|a| self.expr(a));
            }
            Stmt::Branch { cond: e, .. } | Stmt::Switch { value: e, .. } | Stmt::Return(Some(e)) => {
                self.expr(e)
            }
            _ => {}
        }
    }

    fn expr(&self, e: &mut Expr) {
        if let Expr::Mem { addr, size } = e {
            if let Some(f) = self.field(addr, *size) {
                *e = f;
                return;
            }
        }
        match e {
            Expr::Mem { addr: e, .. } | Expr::Un { e, .. } | Expr::LNot(e) | Expr::Field { base: e, .. } => {
                self.expr(e)
            }
            Expr::Bin { l, r, .. } => {
                self.expr(l);
                self.expr(r);
            }
            Expr::Ternary { cond, a, b } => {
                self.expr(cond);
                self.expr(a);
                self.expr(b);
            }
            Expr::Func { args, .. } => args.iter_mut().for_each(|a| self.expr(a)),
            _ => {}
        }
    }
}

#[derive(Default)]
struct Evidence {
    ptr: bool,
    float: bool,
    string: bool,
    /// Moved to or from memory as a whole vector of this size.
    vector: u8,
    signed: Option<bool>,
    width: u8,
    /// Constant-offset field accesses: offset -> access size. Populated when the
    /// register is the base of a `*(T*)(reg + const)` memory access.
    fields: std::collections::BTreeMap<i64, u8>,
}

impl Evidence {
    fn resolve(&self) -> Ty {
        if self.string {
            Ty::Str
        } else if self.float && self.vector != 0 {
            Ty::Vector(self.vector)
        } else if self.float {
            Ty::Float(4)
        } else if self.ptr {
            Ty::Ptr
        } else {
            let w = if self.width == 0 { 8 } else { self.width };
            match self.signed {
                Some(false) => Ty::Uint(w),
                _ => Ty::Int(w),
            }
        }
    }
}

fn note(ev: &mut HashMap<String, Evidence>, reg: &str, f: impl FnOnce(&mut Evidence)) {
    let e = ev.entry(canon_name(reg)).or_default();
    let w = reg_width(reg);
    if w > e.width {
        e.width = w;
    }
    if reg.starts_with("xmm") {
        e.float = true;
    }
    f(e);
}

fn note_vector(ev: &mut HashMap<String, Evidence>, reg: &str, size: u8) {
    if size >= 16 && size & crate::ir::FLOAT == 0 {
        note(ev, reg, |e| e.vector = e.vector.max(size));
    }
}

fn collect_stmt(s: &Stmt, ev: &mut HashMap<String, Evidence>) {
    match s {
        Stmt::Assign { dst, src } => {
            if let Expr::Reg(r) = dst {
                if matches!(src, Expr::Str(_)) {
                    note(ev, r, |e| e.string = true);
                }
                if let Expr::Mem { size, .. } = src {
                    note_vector(ev, r, *size);
                }
            }
            collect_expr(dst, ev);
            collect_expr(src, ev);
        }
        Stmt::Store { addr, src, size } => {
            if let Some((base, off)) = field_access(addr) {
                let sz = *size;
                note(ev, base, |e| {
                    e.ptr = true;
                    e.fields.entry(off).or_insert(sz);
                });
            } else {
                mark_ptr_base(addr, ev);
                collect_expr(addr, ev);
            }
            if let Expr::Reg(r) = src {
                note_vector(ev, r, *size);
            }
            collect_expr(src, ev);
        }
        Stmt::Call { target, args, .. } => {
            collect_expr(target, ev);
            for a in args {
                collect_expr(a, ev);
            }
        }
        Stmt::Branch { cond, .. } => collect_expr(cond, ev),
        Stmt::Switch { value, .. } => collect_expr(value, ev),
        Stmt::Return(Some(e)) => collect_expr(e, ev),
        _ => {}
    }
}

fn collect_expr(e: &Expr, ev: &mut HashMap<String, Evidence>) {
    match e {
        Expr::Reg(r) => {
            note(ev, r, |_| {});
        }
        Expr::Mem { addr, size } => {
            if let Some((base, off)) = field_access(addr) {
                let sz = *size;
                note(ev, base, |e| {
                    e.ptr = true;
                    e.fields.entry(off).or_insert(sz);
                });
            } else {
                mark_ptr_base(addr, ev);
            }
            collect_expr(addr, ev);
        }
        Expr::Bin { l, r, .. } => {
            collect_expr(l, ev);
            collect_expr(r, ev);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => collect_expr(e, ev),
        Expr::Field { base, .. } => collect_expr(base, ev),
        Expr::Ternary { cond, a, b } => {
            collect_expr(cond, ev);
            collect_expr(a, ev);
            collect_expr(b, ev);
        }
        Expr::Func { name, args } => {
            // The lifter states the signedness of every operation that has one.
            let cast = match *name {
                "(int32_t)" => Some((4, true)),
                "(uint32_t)" => Some((4, false)),
                "(int64_t)" => Some((8, true)),
                "(uint64_t)" => Some((8, false)),
                _ => None,
            };
            if let (Some((size, signed)), [Expr::Reg(r)]) = (cast, args.as_slice()) {
                if reg_bytes(r) == size {
                    note(ev, r, |e| {
                        e.signed.get_or_insert(signed);
                    });
                }
            }
            args.iter().for_each(|a| collect_expr(a, ev));
        }
        _ => {}
    }
}

/// The base register of an address expression is a pointer.
fn mark_ptr_base(addr: &Expr, ev: &mut HashMap<String, Evidence>) {
    if let Some(r) = base_reg(addr) {
        note(ev, r, |e| e.ptr = true);
    }
}

fn base_reg(e: &Expr) -> Option<&str> {
    match e {
        Expr::Reg(r) => Some(r),
        Expr::Bin { l, r, .. } => base_reg(l).or_else(|| base_reg(r)),
        _ => None,
    }
}

/// A clean `reg` or `reg + const` address: returns (base register, offset).
/// Anything with an index or nested arithmetic is not a struct field.
fn field_access(addr: &Expr) -> Option<(&str, i64)> {
    match addr {
        Expr::Reg(r) => Some((r, 0)),
        Expr::Bin {
            op: BinOp::Add,
            l,
            r,
        } => match (l.as_ref(), r.as_ref()) {
            (Expr::Reg(reg), Expr::Imm(off)) => Some((reg, *off)),
            (Expr::Imm(off), Expr::Reg(reg)) => Some((reg, *off)),
            _ => None,
        },
        _ => None,
    }
}

// --- name canonicalization ---

fn canon_name(r: &str) -> String {
    let c = canon(r);
    if c == "?" {
        r.to_string()
    } else {
        c.to_string()
    }
}

fn rename_stmt(s: &mut Stmt) {
    match s {
        Stmt::Assign { dst, src } => {
            rename_expr(dst);
            rename_expr(src);
        }
        Stmt::Store { addr, src, .. } => {
            rename_expr(addr);
            rename_expr(src);
        }
        Stmt::Call { target, args, ret, .. } => {
            rename_expr(target);
            if let Some(r) = ret {
                rename_expr(r);
            }
            for a in args {
                rename_expr(a);
            }
        }
        Stmt::Branch { cond, .. } => rename_expr(cond),
        Stmt::Switch { value, .. } => rename_expr(value),
        Stmt::Return(Some(e)) => rename_expr(e),
        _ => {}
    }
}

fn rename_expr(e: &mut Expr) {
    match e {
        // 8/16-bit names stay: they are not the whole register.
        Expr::Reg(r) if !is_partial_reg(r) => *r = canon_name(r),
        Expr::Mem { addr, .. } => rename_expr(addr),
        Expr::Bin { l, r, .. } => {
            rename_expr(l);
            rename_expr(r);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => rename_expr(e),
        Expr::Field { base, .. } => rename_expr(base),
        Expr::Ternary { cond, a, b } => {
            rename_expr(cond);
            rename_expr(a);
            rename_expr(b);
        }
        Expr::Func { args, .. } => args.iter_mut().for_each(rename_expr),
        _ => {}
    }
}

fn reg_width(r: &str) -> u8 {
    if r.starts_with("xmm") {
        return 4;
    }
    match r {
        "al" | "bl" | "cl" | "dl" | "ah" | "bh" | "ch" | "dh" | "sil" | "dil" | "bpl" | "spl" => 1,
        "ax" | "bx" | "cx" | "dx" | "si" | "di" | "bp" | "sp" => 2,
        _ if r.starts_with('r') && r.ends_with('d') => 4,
        _ if r.starts_with('r') && r.ends_with('w') => 2,
        _ if r.starts_with('r') && (r.ends_with('b') || r.ends_with('l')) => 1,
        _ if r.starts_with('e') => 4,
        _ => 8,
    }
}

// --- statement use/def (canonical) ---

fn stmt_def(s: &Stmt) -> Vec<String> {
    let mut out = Vec::new();
    match s {
        Stmt::Assign {
            dst: dst @ Expr::Reg(_), ..
        } => collect_reg_names(dst, &mut out),
        Stmt::Call { ret: Some(r), .. } => collect_reg_names(r, &mut out),
        _ => {}
    }
    out
}

fn stmt_uses(s: &Stmt) -> Vec<String> {
    let mut out = Vec::new();
    let go = |e: &Expr, out: &mut Vec<String>| collect_reg_names(e, out);
    match s {
        Stmt::Assign { dst, src } => {
            match dst {
                Expr::Mem { addr, .. } => go(addr, &mut out),
                Expr::Field { base, .. } => go(base, &mut out),
                _ => {}
            }
            go(src, &mut out);
        }
        Stmt::Store { addr, src, .. } => {
            go(addr, &mut out);
            go(src, &mut out);
        }
        Stmt::Call { target, args, .. } => {
            go(target, &mut out);
            for a in args {
                go(a, &mut out);
            }
        }
        Stmt::Branch { cond, .. } => go(cond, &mut out),
        Stmt::Switch { value, .. } => go(value, &mut out),
        Stmt::Return(Some(e)) => go(e, &mut out),
        _ => {}
    }
    out
}

fn collect_reg_names(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Reg(r) => out.push(canon_name(r)),
        Expr::Mem { addr, .. } => collect_reg_names(addr, out),
        Expr::Bin { l, r, .. } => {
            collect_reg_names(l, out);
            collect_reg_names(r, out);
        }
        Expr::Un { e, .. } | Expr::LNot(e) => collect_reg_names(e, out),
        Expr::Field { base, .. } => collect_reg_names(base, out),
        Expr::Ternary { cond, a, b } => {
            collect_reg_names(cond, out);
            collect_reg_names(a, out);
            collect_reg_names(b, out);
        }
        Expr::Func { args, .. } => args.iter().for_each(|a| collect_reg_names(a, out)),
        _ => {}
    }
}
