//! Everything known about one function in one text: what leads to it, what it
//! calls, its constants, strings and globals, what stayed open, and the C.

use crate::account::{self, AccountStats};
use crate::disasm::Flow;
use crate::ir::Stmt;
use crate::program::Program;
use crate::refs::{How, Ref};
use crate::DecompiledFunction;
use iced_x86::{FlowControl, Formatter, Instruction, NasmFormatter, OpKind, Register};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// Entries of a list that is only context.
const SHOWN: usize = 12;

#[derive(Default)]
struct Facts {
    /// Direct callees: how often, and whether by a jump out of the function.
    calls: BTreeMap<u64, (usize, bool)>,
    /// Calls through an import slot or another fixed slot.
    slots: BTreeMap<u64, usize>,
    /// Calls and jumps to an address only known while the program runs.
    open: Vec<(u64, String)>,
    /// Data addresses: how this function uses them, with the access size.
    data: BTreeMap<u64, BTreeSet<(How, usize)>>,
    /// Functions whose address is taken.
    taken: BTreeSet<u64>,
}

impl Program {
    /// The reading pack for the function that holds `va`.
    pub fn read(&self, va: u64) -> String {
        let owner = self.owner(va).unwrap_or(va);
        let f = self.find_function(owner);
        let d = self.decompile(&f);
        let facts = self.facts(&d);
        let mut s = String::new();
        let insns = d.cfg.instruction_count();
        let _ = writeln!(s, "{} @ {:#x}, {insns} instructions, {} blocks", self.name_of(owner), owner, d.cfg.blocks.len());
        if owner != va {
            let _ = writeln!(s, "{va:#x} is inside it");
        }
        for (start, end) in f.chunks.iter().filter(|c| c.0 != owner) {
            let _ = writeln!(s, "a part of it sits at {start:#x}..{end:#x}");
        }
        for t in &d.cfg.switches {
            let _ = writeln!(s, "jump table at {:#x}, {} entries, used at {:#x}", t.table, t.targets.len(), t.dispatch);
        }
        self.write_sources(&mut s, owner);
        self.write_calls(&mut s, &facts);
        self.write_data(&mut s, owner, &facts);
        self.write_open(&mut s, &d, &facts);
        let _ = writeln!(s, "\n== C\n{}", d.structured_c);
        s
    }

    fn facts(&self, d: &DecompiledFunction) -> Facts {
        let mut out = Facts::default();
        let mut factory = iced_x86::InstructionInfoFactory::new();
        let mut text = NasmFormatter::new();
        let inside: BTreeSet<u64> = d.cfg.blocks.iter().map(|b| b.start).collect();
        let dispatches: BTreeSet<u64> = d.cfg.switches.iter().map(|s| s.dispatch).collect();
        for i in d.cfg.blocks.iter().flat_map(|b| &b.insns) {
            let Some(insn) = self.decode_at(i.va) else {
                continue;
            };
            let data = self.data_operand(&insn);
            let indirect = matches!(insn.flow_control(), FlowControl::IndirectCall | FlowControl::IndirectBranch);
            match (i.flow, i.target) {
                (Flow::Call, Some(t)) => out.calls.entry(t).or_default().0 += 1,
                (Flow::Jump | Flow::CondJump, Some(t)) if !inside.contains(&t) => {
                    let c = out.calls.entry(t).or_default();
                    *c = (c.0 + 1, true);
                }
                _ if indirect && !dispatches.contains(&i.va) => {
                    let fixed = data.filter(|_| insn.memory_index() == Register::None);
                    match fixed.filter(|t| !self.bin.guard_dispatch.contains(t)) {
                        Some(t) => *out.slots.entry(t).or_default() += 1,
                        None => {
                            let mut line = String::new();
                            text.format(&insn, &mut line);
                            out.open.push((i.va, line));
                        }
                    }
                }
                _ => {}
            }
            if let Some(t) = data.filter(|_| !indirect) {
                let access = crate::refs::data_access(&insn, &mut factory);
                if self.bin.section_at(t).is_some_and(|s| s.executable) {
                    if access.0 == How::Address {
                        out.taken.insert(t);
                    }
                } else if t != self.bin.image_base {
                    out.data.entry(t).or_default().insert(access);
                }
            }
            if insn.op_count() == 2 && insn.op1_kind() == OpKind::Immediate64 && self.bin.section_at(insn.immediate64()).is_some() {
                out.data.entry(insn.immediate64()).or_default().insert((How::Address, 0));
            }
        }
        out
    }

    /// The fixed address in the memory operand.
    fn data_operand(&self, insn: &Instruction) -> Option<u64> {
        if insn.is_ip_rel_memory_operand() {
            return Some(insn.ip_rel_memory_address());
        }
        if insn.memory_displ_size() < 4 {
            return None;
        }
        let t = self.bin.image_base.wrapping_add(insn.memory_displacement64());
        self.xref.refs_to(t).contains(&(insn.ip(), 0)).then_some(t)
    }

    fn write_sources(&self, s: &mut String, f: u64) {
        let refs: Vec<Ref> = self.references(f).into_iter().filter(|r| r.func != Some(f) || matches!(r.how, How::Pointer | How::Offset | How::ExceptionTable)).collect();
        let _ = writeln!(s, "\n== Leads to it");
        let mut code: BTreeMap<(u64, How), usize> = BTreeMap::new();
        for r in &refs {
            if matches!(r.how, How::Call | How::TailJump | How::Address | How::Read) {
                *code.entry((r.func.unwrap_or(r.src), r.how)).or_default() += 1;
            }
        }
        for ((from, how), n) in code.iter().take(4 * SHOWN) {
            let _ = writeln!(s, "{from:#x}  {}  {}{}", self.name_of(*from), how.text(), times(*n));
        }
        more(s, code.len(), 4 * SHOWN);
        let pointers: Vec<u64> = refs.iter().filter(|r| r.how == How::Pointer).map(|r| r.src).collect();
        for &at in pointers.iter().take(SHOWN) {
            let _ = writeln!(s, "{at:#x}  pointer in data{}", self.table_note(at));
        }
        more(s, pointers.len(), SHOWN);
        let offsets: Vec<u64> = refs.iter().filter(|r| r.how == How::Offset).map(|r| r.src).collect();
        for at in offsets.iter().take(SHOWN) {
            let _ = writeln!(s, "{at:#x}  possible: a 32-bit number equal to its offset in the image, such as in exception data or a jump table");
        }
        more(s, offsets.len(), SHOWN);
        for r in refs.iter().filter(|r| r.how == How::Handler).take(SHOWN) {
            let _ = writeln!(s, "{:#x}  {} that function", r.src, r.how.text());
        }
        for r in refs.iter().filter(|r| r.how == How::ExceptionTable) {
            let _ = writeln!(s, "{:#x}  listed in the exception table, which leads nowhere", r.src);
        }
        if f == self.bin.entry {
            let _ = writeln!(s, "the entry point of the program");
        } else if code.is_empty() && !refs.iter().any(|r| matches!(r.how, How::Pointer | How::Handler)) {
            let certain = if offsets.is_empty() { "nothing found" } else { "nothing certain found" };
            let _ = writeln!(s, "{certain}: unused, or reached in a way the file does not show");
        }
    }

    /// Where in a table of pointers `at` is, and who uses the table.
    fn table_note(&self, at: u64) -> String {
        const LONGEST: u64 = 0x1000;
        if let Some(name) = self.pointer_at(at - 8).and_then(|v| self.strings.get(v)) {
            return format!(", behind a pointer to {name:?}");
        }
        for i in 0..LONGEST {
            let start = at - 8 * i;
            if self.pointer_at(start).is_none() {
                break;
            }
            let users: BTreeSet<u64> = self.xref.refs_to(start).iter().filter_map(|r| self.owner(r.0)).collect();
            if !users.is_empty() {
                let list: Vec<String> = users.iter().take(4).map(|u| self.name_of(*u)).collect();
                let dots = if users.len() > 4 { ", ..." } else { "" };
                return format!(", entry {i} of the table at {start:#x} used by {}{dots}", list.join(", "));
            }
        }
        ", in a table no code refers to directly".into()
    }

    fn pointer_at(&self, va: u64) -> Option<u64> {
        let b = self.bin.bytes_at(va, 8).filter(|b| b.len() == 8)?;
        let v = u64::from_le_bytes(b.try_into().ok()?);
        self.bin.section_at(v).map(|_| v)
    }

    fn write_calls(&self, s: &mut String, facts: &Facts) {
        let total: usize = facts.calls.values().map(|c| c.0).sum::<usize>() + facts.slots.values().sum::<usize>();
        let _ = writeln!(s, "\n== Calls: {total} direct, {} to addresses only known at run time", facts.open.len());
        for (t, (n, jump)) in &facts.calls {
            let how = if *jump { ", leaves by a jump" } else { "" };
            let _ = writeln!(s, "{t:#x}  {}{}{how}", self.name_of(*t), times(*n));
        }
        for (t, n) in &facts.slots {
            let what = self.names.get(t).cloned().unwrap_or_else(|| match self.pointer_at(*t) {
                Some(v) => format!("whatever the slot holds, in the file {}", self.name_of(v)),
                None => "whatever the slot holds".into(),
            });
            let _ = writeln!(s, "{t:#x}  through a slot: {what}{}", times(*n));
        }
        for t in &facts.taken {
            let _ = writeln!(s, "{t:#x}  {}, address taken", self.name_of(*t));
        }
    }

    fn write_data(&self, s: &mut String, f: u64, facts: &Facts) {
        let (mut strings, mut constants, mut globals) = (String::new(), String::new(), String::new());
        for (&va, uses) in &facts.data {
            let size = uses.iter().map(|u| u.1).max().unwrap_or(0);
            let read_only = self.bin.section_at(va).is_some_and(|x| !x.writable);
            let address_only = uses.iter().all(|u| u.0 == How::Address);
            if let Some(text) = self.strings.get(va).filter(|_| address_only) {
                let _ = writeln!(strings, "{va:#x}  {text:?}");
            } else if read_only && !address_only {
                let _ = writeln!(constants, "{va:#x}  {}", self.constant_text(va, size));
            } else {
                self.write_global(&mut globals, f, va, uses);
            }
        }
        for (title, text) in [("Strings", strings), ("Constants", constants), ("Globals", globals)] {
            if !text.is_empty() {
                let _ = write!(s, "\n== {title}\n{text}");
            }
        }
    }

    fn constant_text(&self, va: u64, size: usize) -> String {
        let Some(b) = self.bin.bytes_at(va, size).filter(|b| b.len() == size && size > 0) else {
            return format!("{size} bytes, not in the file");
        };
        let whole = |b: &[u8]| b.iter().rev().fold(0u64, |v, x| v << 8 | *x as u64);
        let float = |b: &[u8]| format!("{}", f32::from_le_bytes(b.try_into().unwrap()));
        let hex = |b: &[u8]| format!("{:#x}", whole(b));
        match size {
            1 | 2 => format!("{} ({})", whole(b), hex(b)),
            4 => format!("{} or as a float {}", hex(b), float(b)),
            8 => {
                let d = f64::from_le_bytes(b.try_into().unwrap());
                let pair: Vec<String> = b.chunks(4).map(float).collect();
                format!("{}, as a double {d}, as two floats {}", hex(b), pair.join(", "))
            }
            _ if size % 4 == 0 => {
                let parts: Vec<String> = b.chunks(4).map(hex).collect();
                let floats: Vec<String> = b.chunks(4).map(float).collect();
                format!("{{{}}} or as floats {{{}}}", parts.join(", "), floats.join(", "))
            }
            _ => b.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(" "),
        }
    }

    fn write_global(&self, s: &mut String, f: u64, va: u64, uses: &BTreeSet<(How, usize)>) {
        let here: Vec<String> = uses
            .iter()
            .map(|(how, size)| match how {
                How::Address => how.text().to_string(),
                _ => format!("{} {size} bytes", how.text()),
            })
            .collect();
        let section = self.bin.section_at(va);
        let kind = if section.is_some_and(|x| x.writable) { "" } else { ", read-only" };
        let start = match self.pointer_at(va) {
            Some(v) if v != 0 => format!(", in the file a pointer to {}", self.names.get(&v).cloned().unwrap_or(format!("{v:#x}"))),
            _ => String::new(),
        };
        let _ = writeln!(s, "{va:#x}  here: {}{kind}{start}", here.join(", "));
        let mut others: BTreeMap<How, BTreeSet<u64>> = BTreeMap::new();
        for r in self.code_references(va) {
            if let Some(g) = r.func.filter(|&g| g != f) {
                others.entry(r.how).or_default().insert(g);
            }
        }
        for how in [How::Write, How::ReadWrite, How::Address, How::Read] {
            let Some(list) = others.get(&how) else {
                continue;
            };
            let shown = if how == How::Read { SHOWN / 2 } else { 2 * SHOWN };
            let names: Vec<String> = list.iter().take(shown).map(|g| self.name_of(*g)).collect();
            let dots = if list.len() > shown { ", ..." } else { "" };
            let _ = writeln!(s, "    {} in {} others: {}{dots}", how.text(), list.len(), names.join(", "));
        }
        let written = uses.iter().any(|u| matches!(u.0, How::Write | How::ReadWrite));
        let address = others.contains_key(&How::Address) || uses.iter().any(|u| u.0 == How::Address);
        if section.is_some_and(|x| x.writable) && !written && !others.contains_key(&How::Write) && !others.contains_key(&How::ReadWrite) {
            let _ = writeln!(s, "    no direct write found{}", if address { ", but its address is taken" } else { "" });
        }
    }

    fn write_open(&self, s: &mut String, d: &DecompiledFunction, facts: &Facts) {
        let _ = writeln!(s, "\n== Not resolved");
        let before = s.len();
        for (va, text) in &facts.open {
            let _ = writeln!(s, "{va:#x}  {text}");
        }
        for l in &d.limitations {
            let _ = writeln!(s, "{l}");
        }
        let unknown = d.structured_c.matches("__unknown(").count();
        if unknown > 0 {
            let _ = writeln!(s, "{unknown} conditions the code does not prove, printed as __unknown");
        }
        let mut kept = BTreeMap::new();
        for st in d.lifted.blocks.iter().flat_map(|b| &b.stmts) {
            if let Stmt::Asm { va, text, .. } = st {
                kept.insert(va, text);
            }
        }
        for (va, text) in &kept {
            let _ = writeln!(s, "{va:#x}  {text}  (only a comment in the C)");
        }
        for l in account::check(&self.bin, d, self.resolver().clobbers, &mut AccountStats::default()) {
            let _ = writeln!(s, "{:#x}  {} is not in the C ({})", l.ip, l.text, l.what);
        }
        if s.len() == before {
            let _ = writeln!(s, "nothing");
        }
    }
}

fn times(n: usize) -> String {
    if n > 1 { format!(", {n} times") } else { String::new() }
}

fn more(s: &mut String, all: usize, shown: usize) {
    if all > shown {
        let _ = writeln!(s, "{} more", all - shown);
    }
}
