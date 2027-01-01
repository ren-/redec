//! Follow a function from one build of a program to another.
//!
//! Functions whose code is the same apart from addresses, and unique in both
//! builds, are the start. What they call and which data they use must then
//! correspond too, which tells copies of the same code apart and leads to the
//! functions that did change. Nothing is reported on likeness alone.

use crate::program::Program;
use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Shorter code says too little to stand on its own.
const TELLING: u32 = 6;
/// Code this long that occurs once in each build hardly does so by chance.
const LONG: u32 = 50;
/// Displacements this large are addresses in the image, not field offsets.
const FAR: u64 = 0x1_0000;
/// Share of the links that must agree.
const AGREE: f64 = 0.9;

#[derive(Default)]
pub struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0; 8];
            b[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b) ^ (c.len() as u64) << 56);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
}

type Map<K, V> = HashMap<K, V, BuildHasherDefault<Mix>>;

/// A function of the new build that may be the one asked for.
struct Candidate {
    va: u64,
    like: f64,
    same: bool,
    /// Known addresses it uses as it should, and does not.
    kept: u32,
    lost: u32,
    /// Matching functions and tables that lead to it.
    led: u32,
    /// Sits where the old one sat.
    near: bool,
    /// Uses an address as it should that hardly any function uses.
    rare: bool,
    /// Calls functions that sit where the old callees sat.
    callees_near: bool,
}

/// A function without the addresses in it.
#[derive(Clone, Default)]
struct Body {
    hash: u64,
    /// Without constants: functions generated from one pattern share it.
    pattern: u64,
    insns: u32,
    /// The addresses, in order.
    refs: Vec<u64>,
}

struct Side<'a> {
    p: &'a Program,
    /// Parallel to `p.funcs`.
    bodies: Vec<Body>,
    by_hash: Map<u64, Vec<u32>>,
    by_pattern: Map<u64, Vec<u32>>,
}

/// Why two functions are taken for the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Proof {
    /// The code is the same and occurs once in each build.
    OnlyOne,
    /// Of several copies, the one that uses the matching addresses.
    Uses,
    /// Of several copies, the one matching code leads to.
    LedTo,
    /// Of several copies, the one between the same neighbours.
    Place,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Sure {
    Certain,
    Likely,
    NotFound,
}

#[derive(Clone, Debug, Serialize)]
pub struct Match {
    pub old: u64,
    /// Start of the function holding `old`; `None` for data.
    pub function: Option<u64>,
    pub new: Option<u64>,
    pub new_function: Option<u64>,
    pub sure: Sure,
    /// The code is the same apart from addresses.
    pub same_code: bool,
    pub reasons: Vec<String>,
    /// Functions it calls directly whose code changed or that were not found.
    pub changed_callees: Vec<u64>,
    /// Best guesses when nothing is proven: (address, likeness in percent).
    pub candidates: Vec<(u64, u32)>,
}

impl Match {
    pub fn text(&self) -> String {
        let show = |v: Option<u64>| v.map_or("not found".to_string(), |v| format!("{v:#x}"));
        let sure = match (self.sure, self.same_code) {
            (Sure::Certain, _) => "certain",
            (Sure::Likely, _) => "likely, check it",
            (Sure::NotFound, _) => "not found",
        };
        let mut s = match self.sure {
            Sure::NotFound => format!("{:#x} -> not found\n", self.old),
            // The function is known, the place inside it is not.
            _ if self.new.is_none() => match (self.function, self.new_function) {
                (Some(f), Some(to)) => {
                    format!("{:#x} -> not found inside its function {f:#x} -> {to:#x}  (the function is {sure})\n", self.old)
                }
                _ => format!("{:#x} -> not found\n", self.old),
            },
            _ => format!("{:#x} -> {}  ({sure})\n", self.old, show(self.new)),
        };
        if let (Some(f), Some(to)) = (self.function.filter(|f| *f != self.old && self.new.is_some()), self.new_function) {
            s += &format!("  in the function {f:#x} -> {to:#x}\n");
        }
        for r in &self.reasons {
            s += &format!("  {r}\n");
        }
        for (va, like) in &self.candidates {
            s += &format!("  unproven candidate {va:#x}, {like} % alike\n");
        }
        if !self.changed_callees.is_empty() {
            let list: Vec<String> = self.changed_callees.iter().take(8).map(|c| format!("{c:#x}")).collect();
            let more = self.changed_callees.len().saturating_sub(8);
            s += &format!("  calls {} that changed or were not found: {}", self.changed_callees.len(), list.join(", "));
            s += &if more > 0 { format!(", {more} more\n") } else { "\n".into() };
        }
        s
    }
}

pub struct Matcher<'a> {
    old: Side<'a>,
    new: Side<'a>,
    /// Same code: index in old to (index in new, why).
    pairs: Map<u32, (u32, Proof)>,
    taken: Map<u32, u32>,
    /// Address in old to the addresses matching code uses in its place, with
    /// the number of functions or tables that do.
    links: Map<u64, Vec<(u64, u32)>>,
    /// The same from new to old.
    back: Map<u64, Vec<(u64, u32)>>,
}

impl<'a> Side<'a> {
    fn new(p: &'a Program) -> Side<'a> {
        let bodies: Vec<Body> = p.funcs.par_iter().map(|f| body(p, f.va, &f.chunks)).collect();
        let mut by_hash: Map<u64, Vec<u32>> = Map::default();
        let mut by_pattern: Map<u64, Vec<u32>> = Map::default();
        for (i, b) in bodies.iter().enumerate() {
            by_hash.entry(b.hash).or_default().push(i as u32);
            by_pattern.entry(b.pattern).or_default().push(i as u32);
        }
        Side { p, bodies, by_hash, by_pattern }
    }

    fn index(&self, va: u64) -> Option<u32> {
        self.p.funcs.binary_search_by_key(&va, |f| f.va).ok().map(|i| i as u32)
    }

    fn va(&self, i: u32) -> u64 {
        self.p.funcs[i as usize].va
    }

    fn copies(&self, hash: u64) -> &[u32] {
        self.by_hash.get(&hash).map_or(&[], |v| v)
    }

    /// No other function differs from it in constants alone.
    fn is_one_of_a_kind(&self, i: u32) -> bool {
        self.by_pattern[&self.bodies[i as usize].pattern].len() == 1
    }

    fn hash_at(&self, va: u64) -> Option<u64> {
        Some(self.bodies[self.index(va)? as usize].hash)
    }

    fn pointer(&self, va: u64) -> Option<u64> {
        let s = self.p.bin.section_at(va).filter(|s| !s.executable)?;
        let at = (va - s.va) as usize;
        let v = u64::from_le_bytes(s.data.get(at..at + 8)?.try_into().ok()?);
        self.p.bin.section_at(v).map(|_| v)
    }

    /// Functions whose address stands in a table right behind a pointer to
    /// their name. `None` for a name given to several.
    fn named(&self) -> Map<&'a str, Option<u64>> {
        let p = self.p;
        let mut found: Vec<(&str, u64)> = p
            .bin
            .sections
            .par_iter()
            .filter(|s| !s.executable)
            .flat_map_iter(|s| {
                let word = |at: usize| s.data.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
                let code = move |at: usize| word(at).filter(|&v| self.is_code(v));
                let name = move |at: usize| word(at).filter(|&v| v != 0).and_then(|v| p.strings.get(v));
                (0..s.data.len() / 8).map(|i| i * 8).filter_map(move |at| {
                    let f = code(at + 8)?;
                    let n = name(at)?;
                    // A table of (function, name) would pair each name with the
                    // next function.
                    let name_first = at < 8 || code(at - 8).is_none() || at >= 16 && name(at - 16).is_some();
                    name_first.then_some((n, f))
                })
            })
            .collect();
        found.sort_unstable();
        found.dedup();
        let mut out: Map<&str, Option<u64>> = Map::default();
        for (n, f) in found {
            out.entry(n).and_modify(|v| *v = None).or_insert(Some(f));
        }
        out
    }

    fn is_code(&self, va: u64) -> bool {
        self.p.bin.section_at(va).is_some_and(|s| s.executable)
    }
}

/// Parts of a function: those the exception table lists, or up to the end of
/// the code when the table says nothing.
fn parts(p: &Program, va: u64, chunks: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let listed = p.bin.pdata.binary_search_by_key(&va, |e| e.0).is_ok();
    match chunks {
        [] => vec![(va, p.code_end(va, va + 0x1000))],
        [(s, e)] if !listed => vec![(*s, p.code_end(*s, *e))],
        _ => chunks.to_vec(),
    }
}

fn body(p: &Program, va: u64, chunks: &[(u64, u64)]) -> Body {
    let mut h = Mix::default();
    let mut pattern = Mix::default();
    let mut out = Body::default();
    for (start, end) in parts(p, va, chunks) {
        h.write_u64(end - start);
        let Some(code) = p.bin.bytes_at(start, (end - start) as usize) else {
            continue;
        };
        let tables = jump_tables(p, start, code);
        let stop = tables.first().map_or(code.len(), |&t| t);
        let mut dec = Decoder::with_ip(64, &code[..stop], start, DecoderOptions::NONE);
        let mut insn = Instruction::default();
        let mut at = 0;
        while dec.can_decode() {
            dec.decode_out(&mut insn);
            let mut b = [0u8; 16];
            let len = insn.len();
            b[..len].copy_from_slice(&code[at..at + len]);
            out.insns += 1;
            pattern.write_u32(insn.code() as u32);
            for (offset, size, target) in addresses(p, &insn, &dec, start, end) {
                b[offset..offset + size].fill(0);
                out.refs.push(target);
            }
            h.write_u64(u64::from_le_bytes(b[..8].try_into().unwrap()));
            if len > 8 {
                h.write_u64(u64::from_le_bytes(b[8..].try_into().unwrap()));
            }
            at += len;
        }
        // Byte tables stay, address tables go.
        let mut rest = code[stop..].to_vec();
        for t in tables {
            rest[t - stop..t - stop + 4].fill(0);
        }
        h.write(&rest);
    }
    out.hash = h.finish();
    out.pattern = pattern.finish();
    out
}

/// Offsets of the entries of address tables behind the code: runs of four or
/// more aligned code addresses.
fn jump_tables(p: &Program, start: u64, code: &[u8]) -> Vec<usize> {
    let Some(s) = p.bin.section_at(start) else {
        return Vec::new();
    };
    let base = p.bin.image_base;
    let (lo, hi) = (s.va - base, s.va + s.size - base);
    let (mut run, mut out) = (Vec::new(), Vec::new());
    let first = (4 - start as usize % 4) % 4;
    for at in (first..code.len()).step_by(4) {
        let v = code.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as u64);
        if (lo..hi).contains(&v) {
            run.push(at);
            continue;
        }
        if run.len() >= 4 {
            out.append(&mut run);
        }
        run.clear();
    }
    if run.len() >= 4 {
        out.append(&mut run);
    }
    out
}

/// Operand bytes that hold an address outside `start..end`: (offset, size,
/// address).
fn addresses(p: &Program, insn: &Instruction, dec: &Decoder, start: u64, end: u64) -> Vec<(usize, usize, u64)> {
    let mut out = Vec::new();
    if insn.is_invalid() {
        return out;
    }
    let inside = |t: u64| (start..end).contains(&t);
    let at = dec.get_constant_offsets(insn);
    if at.has_displacement() && at.displacement_size() == 4 {
        let target = if insn.is_ip_rel_memory_operand() {
            Some(insn.ip_rel_memory_address())
        } else {
            let d = insn.memory_displacement64();
            let va = p.bin.image_base.wrapping_add(d);
            (d >= FAR && p.bin.section_at(va).is_some()).then_some(va)
        };
        if let Some(t) = target {
            out.push((at.displacement_offset(), 4, t));
        }
    }
    if at.has_immediate() {
        let target = match insn.op0_kind() {
            OpKind::NearBranch64 => Some(insn.near_branch_target()).filter(|&t| !inside(t)),
            _ if at.immediate_size() == 8 => Some(insn.immediate64()).filter(|&v| p.bin.section_at(v).is_some()),
            _ => None,
        };
        if let Some(t) = target {
            out.push((at.immediate_offset(), at.immediate_size(), t));
        }
    }
    out
}

impl<'a> Matcher<'a> {
    pub fn new(old: &'a Program, new: &'a Program) -> Matcher<'a> {
        let (old, new) = rayon::join(|| Side::new(old), || Side::new(new));
        let mut m = Matcher {
            old,
            new,
            pairs: Map::default(),
            taken: Map::default(),
            links: Map::default(),
            back: Map::default(),
        };
        m.link_strings();
        let first: Vec<(u32, u32, Proof)> = m
            .old
            .by_hash
            .par_iter()
            .filter_map(|(hash, a)| match (&a[..], m.new.copies(*hash)) {
                ([a], [b])
                    if m.old.bodies[*a as usize].insns >= TELLING
                        && m.old.is_one_of_a_kind(*a)
                        && m.new.is_one_of_a_kind(*b)
                        && m.uses(*a, *b).1 == 0 =>
                {
                    Some((*a, *b, Proof::OnlyOne))
                }
                _ => None,
            })
            .collect();
        m.accept(first);
        loop {
            let before = m.pairs.len();
            let found = m.led_to();
            m.accept(found);
            let found = m.by_uses();
            m.accept(found);
            let found = m.by_place();
            m.accept(found);
            if m.pairs.len() - before < 50 {
                return m;
            }
        }
    }

    /// Strings that occur once in each build, and functions listed by name.
    fn link_strings(&mut self) {
        const SHORTEST: usize = 6;
        fn texts<'s>(side: &Side<'s>) -> Map<&'s str, Option<u64>> {
            let mut out: Map<&str, Option<u64>> = Map::default();
            for e in side.p.strings.iter().filter(|e| e.text.len() >= SHORTEST) {
                out.entry(&e.text).and_modify(|v| *v = None).or_insert(Some(e.va));
            }
            out
        }
        let (a, b) = (texts(&self.old), texts(&self.new));
        for (text, from) in &a {
            if let (Some(from), Some(Some(to))) = (from, b.get(text)) {
                link(&mut self.links, *from, *to);
                link(&mut self.back, *to, *from);
            }
        }
        let (a, b) = (self.old.named(), self.new.named());
        for (name, from) in &a {
            if let (Some(from), Some(Some(to))) = (from, b.get(name)) {
                link(&mut self.links, *from, *to);
                link(&mut self.back, *to, *from);
            }
        }
    }

    pub fn same_code(&self) -> usize {
        self.pairs.len()
    }

    /// Take these pairs, and link what the two functions of each refer to.
    fn accept(&mut self, mut found: Vec<(u32, u32, Proof)>) {
        found.sort_unstable_by_key(|f| (f.0, f.1));
        let mut tables = Vec::new();
        for (a, b, proof) in found {
            if self.pairs.contains_key(&a) || self.taken.contains_key(&b) {
                continue;
            }
            self.pairs.insert(a, (b, proof));
            self.taken.insert(b, a);
            let (x, y) = (&self.old.bodies[a as usize].refs, &self.new.bodies[b as usize].refs);
            let mut uses: Vec<(u64, u64)> = x.iter().copied().zip(y.iter().copied()).collect();
            uses.sort_unstable();
            uses.dedup();
            for (from, to) in uses {
                link(&mut self.back, to, from);
                if link(&mut self.links, from, to) && !self.old.is_code(from) {
                    tables.push((from, to));
                }
            }
        }
        for (from, to) in tables {
            for (a, b) in self.table(from, to) {
                link(&mut self.back, b, a);
                link(&mut self.links, a, b);
            }
        }
    }

    /// Corresponding entries of two tables of pointers, if they look the same.
    fn table(&self, from: u64, to: u64) -> Vec<(u64, u64)> {
        const LONGEST: u64 = 0x1000;
        let entries = |side: &Side, at: u64| {
            (0..LONGEST)
                .take_while(|&i| i == 0 || side.p.xref.ref_count(at + 8 * i) == 0)
                .map_while(|i| side.pointer(at + 8 * i))
                .collect::<Vec<u64>>()
        };
        let (a, b) = (entries(&self.old, from), entries(&self.new, to));
        if a.len() != b.len() {
            return Vec::new();
        }
        let alike = |x: u64, y: u64| match (self.old.hash_at(x), self.new.hash_at(y)) {
            (None, None) => self.old.is_code(x) == self.new.is_code(y),
            (p, q) => p == q,
        };
        let same = a.iter().zip(&b).filter(|(x, y)| alike(**x, **y)).count();
        if (same as f64) < AGREE * a.len() as f64 {
            return Vec::new();
        }
        a.into_iter().zip(b).collect()
    }

    /// Where matching code says `va` went: (address, for, against).
    fn linked(&self, va: u64) -> Option<(u64, u32, u32)> {
        top(&self.links, va)
    }

    fn agreed(&self, va: u64) -> Option<u64> {
        let pair = self.old.index(va).and_then(|a| self.pairs.get(&a));
        pair.map(|p| self.new.va(p.0)).or_else(|| agreed(&self.links, va))
    }

    fn agreed_back(&self, va: u64) -> Option<u64> {
        let pair = self.new.index(va).and_then(|b| self.taken.get(&b));
        pair.map(|&a| self.old.va(a)).or_else(|| agreed(&self.back, va))
    }

    /// Whether `to` can be what `from` became. `None`: nothing says so yet.
    fn corresponds(&self, from: u64, to: u64) -> Option<bool> {
        if let Some(t) = self.agreed(from) {
            return Some(t == to);
        }
        if let Some(f) = self.agreed_back(to) {
            return Some(f == from);
        }
        if self.old.is_code(from) != self.new.is_code(to) {
            return Some(false);
        }
        let (a, b) = (self.old.index(from)?, self.new.index(to)?);
        if self.old.bodies[a as usize].pattern == self.new.bodies[b as usize].pattern {
            return None;
        }
        // Different code: still one function if most of it is the same.
        let like = likeness(&grams(self.old.p, from), &grams(self.new.p, to));
        (like < 0.5).then_some(false)
    }

    /// Uses of two bodies of one pattern: (agree, disagree).
    fn uses(&self, a: u32, b: u32) -> (u32, u32) {
        let (x, y) = (&self.old.bodies[a as usize].refs, &self.new.bodies[b as usize].refs);
        let (mut yes, mut no) = (0, (x.len() != y.len()) as u32);
        for (from, to) in x.iter().zip(y) {
            match self.corresponds(*from, *to) {
                Some(true) => yes += 1,
                Some(false) => no += 1,
                None => {}
            }
        }
        (yes, no)
    }

    fn open(&self) -> impl ParallelIterator<Item = u32> + '_ {
        (0..self.old.bodies.len() as u32).into_par_iter().filter(|i| !self.pairs.contains_key(i))
    }

    fn led_to(&self) -> Vec<(u32, u32, Proof)> {
        self.open()
            .filter_map(|a| {
                let b = self.new.index(self.agreed(self.old.va(a))?)?;
                let same = self.old.bodies[a as usize].hash == self.new.bodies[b as usize].hash;
                (same && self.uses(a, b).1 == 0).then_some((a, b, Proof::LedTo))
            })
            .collect()
    }

    fn by_uses(&self) -> Vec<(u32, u32, Proof)> {
        let key = |hash: u64, refs: &mut dyn Iterator<Item = Option<u64>>| {
            let mut h = Mix(hash);
            for r in refs {
                h.write_u64(r?);
            }
            Some(h.finish())
        };
        let wanted: Map<u64, Vec<u32>> = self
            .open()
            .filter(|&a| !self.old.bodies[a as usize].refs.is_empty())
            .filter_map(|a| {
                let b = &self.old.bodies[a as usize];
                Some((key(b.pattern, &mut b.refs.iter().map(|r| self.agreed(*r)))?, a))
            })
            .collect::<Vec<_>>()
            .into_iter()
            .fold(Map::default(), |mut m, (k, a)| {
                m.entry(k).or_insert_with(Vec::new).push(a);
                m
            });
        let mut have: Map<u64, Vec<u32>> = Map::default();
        for (i, b) in self.new.bodies.iter().enumerate() {
            if let Some(k) = key(b.pattern, &mut b.refs.iter().map(|r| Some(*r))).filter(|k| wanted.contains_key(k)) {
                have.entry(k).or_default().push(i as u32);
            }
        }
        wanted
            .iter()
            .filter_map(|(k, a)| match (&a[..], have.get(k).map(|v| &v[..])) {
                ([a], Some([b]))
                    if self.old.bodies[*a as usize].hash == self.new.bodies[*b as usize].hash
                        && self.uses(*a, *b).1 == 0 =>
                {
                    Some((*a, *b, Proof::Uses))
                }
                _ => None,
            })
            .collect()
    }

    /// Between two matched functions the same code follows in the same order.
    fn by_place(&self) -> Vec<(u32, u32, Proof)> {
        const LONGEST: u32 = 2000;
        // A function that moved elsewhere does not end a run.
        const SKIP: usize = 6;
        let mut known: Vec<(u32, u32)> = self.pairs.iter().map(|(a, b)| (*a, b.0)).collect();
        known.sort_unstable();
        let runs: Vec<[(u32, u32); 2]> = known
            .iter()
            .enumerate()
            .filter_map(|(i, &(a, b))| {
                let next = known[i + 1..].iter().take(SKIP).find(|n| n.1 > b && n.1 - b < LONGEST)?;
                (next.0 - a > 1 && next.0 - a < LONGEST && next.1 - b > 1).then_some([(a, b), *next])
            })
            .collect();
        runs.par_iter()
            .flat_map_iter(|&[(a, b), (a2, b2)]| {
                // Code that occurs once in each run.
                let mut seen: Map<u64, (Vec<u32>, Vec<u32>)> = Map::default();
                for x in (a + 1..a2).filter(|x| !self.pairs.contains_key(x)) {
                    seen.entry(self.old.bodies[x as usize].hash).or_default().0.push(x);
                }
                for y in (b + 1..b2).filter(|y| !self.taken.contains_key(y)) {
                    if let Some(s) = seen.get_mut(&self.new.bodies[y as usize].hash) {
                        s.1.push(y);
                    }
                }
                let mut pairs: Vec<(u32, u32)> = seen
                    .into_values()
                    .filter_map(|s| match (&s.0[..], &s.1[..]) {
                        ([x], [y]) => Some((*x, *y)),
                        _ => None,
                    })
                    .collect();
                pairs.sort_unstable();
                let ordered = |i: usize| {
                    (i == 0 || pairs[i - 1].1 < pairs[i].1) && pairs.get(i + 1).is_none_or(|n| n.1 > pairs[i].1)
                };
                (0..pairs.len())
                    .filter(|&i| ordered(i))
                    .map(|i| pairs[i])
                    .filter(|&(x, y)| {
                        // One changed callee is no reason to doubt the only
                        // function with this code, in its old place.
                        let hash = self.old.bodies[x as usize].hash;
                        let only = self.old.copies(hash).len() == 1 && self.new.copies(hash).len() == 1;
                        let (_, no) = self.uses(x, y);
                        no <= (only && self.telling(x)) as u32 && (only || self.twins(x, y) == 1)
                    })
                    .map(|(x, y)| (x, y, Proof::Place))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// New functions that are like `a` in every way known, up to two.
    fn twins(&self, a: u32, b: u32) -> usize {
        const MANY: usize = 256;
        let copies = self.new.copies(self.new.bodies[b as usize].hash);
        if copies.len() > MANY {
            return 2;
        }
        copies.iter().filter(|&&c| c == b || self.uses(a, c).1 == 0).take(2).count()
    }

    fn telling(&self, a: u32) -> bool {
        self.old.bodies[a as usize].insns >= TELLING
    }

    /// Where the function or the data at `va` is in the new build.
    pub fn find(&self, va: u64) -> Match {
        let mut out = Match {
            old: va,
            function: None,
            new: None,
            new_function: None,
            sure: Sure::NotFound,
            same_code: false,
            reasons: Vec::new(),
            changed_callees: Vec::new(),
            candidates: Vec::new(),
        };
        if !self.old.is_code(va) {
            self.find_data(va, &mut out);
            return out;
        }
        let Some(f) = self.old.p.owner(va) else {
            out.reasons.push("not inside a function".into());
            return out;
        };
        out.function = Some(f);
        self.judge(f, &mut out);
        if let Some(to) = out.new_function {
            out.new = if f == va { Some(to) } else { self.inside(f, to, va, out.same_code) };
            if out.new.is_none() {
                let starts = listing(self.old.p, f).iter().any(|x| x.0 == va);
                out.reasons.push(match starts {
                    true => "the code around this address changed".into(),
                    false => "this address is not the start of an instruction".into(),
                });
            }
            out.changed_callees = self.changed_callees(f);
        }
        out
    }

    fn find_data(&self, va: u64, out: &mut Match) {
        match self.linked(va) {
            Some((to, n, against)) => {
                out.reasons.push(format!("{n} of {} matching functions and tables use it there", n + against));
                if n as f64 >= AGREE * (n + against) as f64 {
                    out.new = Some(to);
                    out.sure = if n >= 2 && against == 0 { Sure::Certain } else { Sure::Likely };
                }
            }
            None => out.reasons.push("no matching function uses this address".into()),
        }
    }

    /// Every function of the new build something speaks for, with what does.
    fn candidates(&self, f: u64, mine: &Body) -> Vec<Candidate> {
        const COMMON: usize = 64;
        const COPIES: usize = 300;
        let mut found: BTreeSet<u64> = BTreeSet::new();
        let links = self.links.get(&f).map_or(&[][..], |l| l);
        found.extend(links.iter().map(|l| l.0));
        let known: HashSet<u64> = mine.refs.iter().filter_map(|r| self.agreed(*r)).collect();
        for &r in known.iter().filter(|r| self.new.p.xref.ref_count(**r) <= COMMON) {
            found.extend(self.new.p.xref.refs_to(r).iter().filter_map(|x| self.new.p.owner(x.0)));
        }
        if let Some(copies) = self.new.by_pattern.get(&mine.pattern).filter(|c| c.len() <= COPIES) {
            found.extend(copies.iter().map(|&i| self.new.va(i)));
        }
        let place = self.place(f);
        found.extend(place);
        let pair = self.old.index(f).and_then(|a| self.pairs.get(&a));
        found.extend(pair.map(|p| self.new.va(p.0)));

        let words = grams(self.old.p, f);
        let owner = |va: u64| self.new.index(va).and_then(|i| self.taken.get(&i)).map(|&a| self.old.va(a));
        let mut out: Vec<Candidate> = found
            .into_par_iter()
            .filter(|&va| self.new.is_code(va) && owner(va).is_none_or(|o| o == f))
            .map(|va| {
                let b = match self.new.index(va) {
                    Some(i) => self.new.bodies[i as usize].clone(),
                    None => body(self.new.p, va, &[]),
                };
                let like = if b.hash == mine.hash { 1.0 } else { likeness(&words, &grams(self.new.p, va)) };
                let (kept, lost) = if b.pattern == mine.pattern && b.refs.len() == mine.refs.len() {
                    let says = || mine.refs.iter().zip(&b.refs).filter_map(|(x, y)| self.corresponds(*x, *y));
                    (says().filter(|s| *s).count(), says().filter(|s| !*s).count())
                } else {
                    let kept = known.iter().filter(|r| b.refs.contains(r)).count();
                    (kept, known.len() - kept)
                };
                let near = place == Some(va) || pair.is_some_and(|p| p.1 == Proof::Place && self.new.va(p.0) == va);
                let few = |r: &u64| self.new.p.xref.ref_count(*r) <= 3;
                Candidate {
                    rare: known.iter().any(|r| few(r) && b.refs.contains(r)),
                    callees_near: near && b.refs.len() == mine.refs.len() && {
                        let open = mine.refs.iter().zip(&b.refs).find(|(x, y)| {
                            self.old.is_code(**x) && self.corresponds(**x, **y).is_none()
                        });
                        open.is_some_and(|(x, y)| self.place(*x) == Some(*y))
                    },
                    va,
                    like,
                    same: b.hash == mine.hash,
                    kept: kept as u32,
                    lost: lost as u32,
                    led: links.iter().find(|l| l.0 == va).map_or(0, |l| l.1),
                    near,
                }
            })
            .collect();
        out.sort_by(|a, b| b.like.total_cmp(&a.like).then(b.near.cmp(&a.near)).then(a.va.cmp(&b.va)));
        out
    }

    /// Decide which function `f` became. Likeness alone never does, nor does
    /// anything that fits two functions equally well.
    fn judge(&self, f: u64, out: &mut Match) {
        let mine = match self.old.index(f) {
            Some(a) => self.old.bodies[a as usize].clone(),
            None => body(self.old.p, f, &[]),
        };
        let all = self.candidates(f, &mine);
        let led_total: u32 = self.links.get(&f).into_iter().flatten().map(|l| l.1).sum();
        let sole_led = |c: &&Candidate| c.led as f64 >= AGREE * led_total as f64 && c.led > 0;
        let exact: Vec<&Candidate> = all.iter().filter(|c| c.same && c.lost == 0).collect();

        let pick: Option<(&Candidate, Sure)> = if let Some(c) = all.iter().find(|c| sole_led(c) && c.led >= 2 && c.like >= 0.3) {
            Some((c, if c.like >= 0.5 { Sure::Certain } else { Sure::Likely }))
        } else if let [c] = exact[..] {
            let sources = self.old.copies(mine.hash);
            let only = sources.len() == 1
                || sources.len() < 300 && {
                    let b = self.new.index(c.va);
                    let fits = |a: u32| b.is_some_and(|b| self.pairs.get(&a).is_none_or(|p| p.0 == b) && self.uses(a, b).1 == 0);
                    sources.iter().filter(|&&a| fits(a)).count() == 1
                };
            // Another function may have its code now: then the two places differ.
            let moved = || {
                let (there, here) = (self.place(f), self.place_back(c.va));
                !c.near && c.led == 0 && (there.is_some_and(|x| x != c.va) || here.is_some_and(|x| x != f))
            };
            let disputed = led_total > 0 && c.led == 0 || moved();
            let telling = mine.insns >= TELLING || c.kept > 0 || c.near || c.led > 0;
            // A sibling almost like it can have taken over its code.
            let sure = if c.led == 0 && self.has_sibling(f, &mine) { Sure::Likely } else { Sure::Certain };
            (only && telling && !disputed).then_some((c, sure))
        } else if exact.len() > 1 {
            let led = exact.iter().copied().find(sole_led);
            led.or_else(|| exact.iter().copied().find(|c| c.callees_near)).map(|c| (c, Sure::Likely))
        } else {
            let spoken = |c: &&Candidate| sole_led(c) || c.near && c.lost == 0 && c.like >= 0.6 || c.rare && c.lost == 0;
            let close = |c: &Candidate| c.near && c.like >= 0.8 && c.lost <= 1;
            let fits = |c: &&Candidate| (spoken(c) || close(c)) && c.like >= 0.5;
            let best = all.iter().filter(fits).find(sole_led).or_else(|| all.iter().find(fits));
            best.filter(|_| mine.insns >= TELLING).and_then(|c| {
                let rivals = all.iter().filter(|r| r.va != c.va && r.like >= c.like - 0.1 && r.lost <= c.lost).count();
                let doubt = c.lost > c.kept.max(1) || led_total > 0 && c.led == 0;
                let sure = if c.near && sole_led(&c) && c.lost == 0 { Sure::Certain } else { Sure::Likely };
                ((rivals == 0 || sole_led(&c)) && !doubt).then_some((c, sure))
            })
        };
        // One changed callee does not speak against long code that only this
        // function has in each build, when nothing else is near it.
        let pick = pick.or_else(|| {
            let once = self.old.copies(mine.hash).len() == 1 && self.new.copies(mine.hash).len() == 1;
            let c = all.iter().find(|c| c.same)?;
            let agree = c.kept as f64 >= AGREE * (c.kept + c.lost) as f64 && c.kept > 0;
            let alone = all.iter().all(|r| r.va == c.va || r.like < 0.6);
            (once && mine.insns >= LONG && agree && alone && c.led == led_total).then_some((c, Sure::Likely))
        });
        let Some((c, sure)) = pick else {
            out.candidates = all.iter().take(5).filter(|c| c.like >= 0.3).map(|c| (c.va, (c.like * 100.0) as u32)).collect();
            let copies = self.new.copies(mine.hash).len();
            out.reasons.push(match exact.len() {
                1.. if copies > 1 => format!("{copies} functions have this same code"),
                _ if all.is_empty() => "nothing in the new build corresponds to it".into(),
                _ => "no candidate stands out".into(),
            });
            return;
        };
        out.new_function = Some(c.va);
        out.same_code = c.same;
        out.sure = sure;
        out.reasons.push(match c.same {
            false => format!("code changed, {:.0} % of it is the same", c.like * 100.0),
            true => match self.new.copies(mine.hash).len() {
                1 => "same code, and no other function has it".into(),
                n => format!("same code; {n} copies in the new build"),
            },
        });
        if c.kept + c.lost > 0 {
            out.reasons.push(format!("{} of {} known addresses it uses match", c.kept, c.kept + c.lost));
        }
        if led_total > 0 {
            out.reasons.push(format!("{} of {led_total} matching functions and tables lead to it", c.led));
        }
        if c.near {
            out.reasons.push("in the same place among its neighbours".into());
        }
    }

    /// Whether the old build has another function that uses one of the same
    /// addresses and has nearly the same code.
    fn has_sibling(&self, f: u64, mine: &Body) -> bool {
        const COMMON: usize = 2000;
        const ALIKE: f64 = 0.8;
        let users = |r: &u64| -> Vec<u64> {
            self.old.p.xref.refs_to(*r).iter().filter_map(|x| self.old.p.owner(x.0)).collect()
        };
        let few = mine.refs.iter().filter(|r| self.old.p.xref.ref_count(**r) <= COMMON);
        let others: BTreeSet<u64> = few.flat_map(users).filter(|&g| g != f).collect();
        let words = grams(self.old.p, f);
        others.into_par_iter().any(|g| likeness(&words, &grams(self.old.p, g)) >= ALIKE)
    }

    /// The function that sits where `f` sat: both builds have the functions of
    /// one source file in the same order, so the unmatched ones between two
    /// matched neighbours are paired in order by likeness.
    fn place(&self, f: u64) -> Option<u64> {
        let to = |a: u32| self.pairs.get(&a).map(|p| p.0);
        place(&self.old, &self.new, f, &to, &|b| self.taken.get(&b).copied())
    }

    fn place_back(&self, f: u64) -> Option<u64> {
        let to = |b: u32| self.taken.get(&b).copied();
        place(&self.new, &self.old, f, &to, &|a| self.pairs.get(&a).map(|p| p.0))
    }

    /// The instruction in `to` that corresponds to the one at `va` in `f`.
    fn inside(&self, f: u64, to: u64, va: u64, same: bool) -> Option<u64> {
        let (a, b) = (listing(self.old.p, f), listing(self.new.p, to));
        let i = a.iter().position(|x| x.0 == va)?;
        if same {
            return b.get(i).map(|x| x.0);
        }
        for around in [8usize, 5, 3] {
            let lo = i.saturating_sub(around);
            let want: Vec<u64> = a[lo..(i + around).min(a.len())].iter().map(|x| x.1).collect();
            let hits: Vec<usize> = (0..b.len().saturating_sub(want.len() - 1))
                .filter(|&j| b[j..j + want.len()].iter().map(|x| x.1).eq(want.iter().copied()))
                .collect();
            if let [j] = hits[..] {
                return Some(b[j + i - lo].0);
            }
        }
        None
    }

    fn changed_callees(&self, f: u64) -> Vec<u64> {
        self.old
            .p
            .callees(&self.old.p.find_function(f))
            .into_iter()
            .filter(|&c| c != f && self.old.index(c).is_none_or(|i| !self.pairs.contains_key(&i)))
            .collect()
    }
}

fn place(from: &Side, to: &Side, f: u64, pair: &dyn Fn(u32) -> Option<u32>, back: &dyn Fn(u32) -> Option<u32>) -> Option<u64> {
    const LONGEST: usize = 120;
    let at = from.index(f)?;
    let count = from.bodies.len() as u32;
    let before = (0..at).rev().take(LONGEST).find(|&i| pair(i).is_some());
    let after = (at + 1..count).take(LONGEST).find(|&i| pair(i).is_some());
    let here = before.map_or(at.saturating_sub(LONGEST as u32), |b| b + 1)..after.unwrap_or(at + 1);
    let free = |i: &u32| (*i as usize) < to.bodies.len() && back(*i).is_none_or(|a| a == at);
    // The files themselves can move apart: then each side stands alone.
    let mut runs: Vec<Vec<u32>> = Vec::new();
    if let Some(b) = before.and_then(pair) {
        runs.push((b + 1..).take(LONGEST).take_while(free).collect());
    }
    if let Some(a) = after.and_then(pair) {
        let mut run: Vec<u32> = (0..a).rev().take(LONGEST).take_while(free).collect();
        run.reverse();
        runs.push(run);
    }
    let here: Vec<u32> = here.collect();
    let mine: Vec<_> = here.iter().map(|&i| grams(from.p, from.va(i))).collect();
    let me = here.iter().position(|&i| i == at)?;
    let mut found: Vec<(f64, u64)> = Vec::new();
    for run in &runs {
        let theirs: Vec<_> = run.iter().map(|&i| grams(to.p, to.va(i))).collect();
        if let Some((j, like)) = align(&mine, &theirs)[me] {
            found.push((like, to.va(run[j])));
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    match found[..] {
        [(_, x)] => Some(x),
        [(p, x), (q, y)] if x == y || p - q > 0.2 => Some(x),
        _ => None,
    }
}

/// Pair two sequences in order so that the likeness adds up to the most. Pairs
/// less than half alike do not count.
fn align(a: &[Map<u64, u32>], b: &[Map<u64, u32>]) -> Vec<Option<(usize, f64)>> {
    let like: Vec<Vec<f64>> = a.par_iter().map(|x| b.iter().map(|y| likeness(x, y)).collect()).collect();
    let mut best = vec![vec![0.0f64; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            let pair = if like[i][j] >= 0.5 { like[i][j] + best[i + 1][j + 1] } else { 0.0 };
            best[i][j] = pair.max(best[i + 1][j]).max(best[i][j + 1]);
        }
    }
    let mut out = vec![None; a.len()];
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if like[i][j] >= 0.5 && best[i][j] == like[i][j] + best[i + 1][j + 1] {
            out[i] = Some((j, like[i][j]));
            i += 1;
            j += 1;
        } else if best[i][j] == best[i + 1][j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

fn top(links: &Map<u64, Vec<(u64, u32)>>, va: u64) -> Option<(u64, u32, u32)> {
    let l = links.get(&va)?;
    let &(to, n) = l.iter().max_by_key(|x| (x.1, x.0))?;
    Some((to, n, l.iter().map(|x| x.1).sum::<u32>() - n))
}

fn agreed(links: &Map<u64, Vec<(u64, u32)>>, va: u64) -> Option<u64> {
    let (to, n, against) = top(links, va)?;
    (n as f64 >= AGREE * (n + against) as f64).then_some(to)
}

/// Count one more function that uses `to` where the old one used `from`. True
/// the first time the two are linked.
fn link(links: &mut Map<u64, Vec<(u64, u32)>>, from: u64, to: u64) -> bool {
    let l = links.entry(from).or_default();
    match l.iter_mut().find(|x| x.0 == to) {
        Some(x) => {
            x.1 += 1;
            false
        }
        None => {
            l.push((to, 1));
            true
        }
    }
}

/// Instructions of a function with a hash that leaves out addresses, stack
/// offsets and registers.
fn listing(p: &Program, va: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for (start, end) in parts(p, va, &p.find_function(va).chunks) {
        let Some(code) = p.bin.bytes_at(start, (end - start) as usize) else {
            continue;
        };
        let stop = jump_tables(p, start, code).first().map_or(code.len(), |&t| t);
        let mut dec = Decoder::with_ip(64, &code[..stop], start, DecoderOptions::NONE);
        while dec.can_decode() {
            let insn = dec.decode();
            if insn.code() == Code::INVALID || insn.mnemonic() == Mnemonic::Int3 {
                continue;
            }
            let mut h = Mix::default();
            h.write_u32(insn.code() as u32);
            let stack = matches!(insn.memory_base(), Register::RSP | Register::RBP);
            let d = insn.memory_displacement64();
            if !insn.is_ip_rel_memory_operand() && !stack && (d as i64).unsigned_abs() < FAR {
                h.write_u64(d);
            }
            let at = dec.get_constant_offsets(&insn);
            if at.has_immediate() && insn.op0_kind() != OpKind::NearBranch64 && at.immediate_size() < 8 {
                let last = insn.op_count() - 1;
                if insn.op_kind(last) != OpKind::Register && insn.op_kind(last) != OpKind::Memory {
                    h.write_u64(insn.immediate(last));
                }
            }
            out.push((insn.ip(), h.finish()));
        }
    }
    out
}

/// Single instructions and runs of three: what is there, and in what order.
fn grams(p: &Program, va: u64) -> Map<u64, u32> {
    let l = listing(p, va);
    let mut out: Map<u64, u32> = Map::default();
    for n in [1, 3] {
        for w in l.windows(n) {
            let mut h = Mix::default();
            w.iter().for_each(|x| h.write_u64(x.1));
            *out.entry(h.finish()).or_default() += 1;
        }
    }
    out
}

fn likeness(a: &Map<u64, u32>, b: &Map<u64, u32>) -> f64 {
    let total = a.values().sum::<u32>() + b.values().sum::<u32>();
    let common: u32 = a.iter().map(|(k, n)| *n.min(b.get(k).unwrap_or(&0))).sum();
    2.0 * common as f64 / total.max(1) as f64
}

impl Program {
    /// End of the code that starts at `start`: behind the first return or jump
    /// no branch skips.
    pub fn code_end(&self, start: u64, limit: u64) -> u64 {
        let Some(bytes) = self.bin.bytes_at(start, limit.saturating_sub(start) as usize) else {
            return limit;
        };
        let mut dec = Decoder::with_ip(self.bin.arch.bitness(), bytes, start, DecoderOptions::NONE);
        let mut reach = 0;
        while dec.can_decode() {
            let insn = dec.decode();
            if insn.is_invalid() {
                return insn.ip();
            }
            let flow = insn.flow_control();
            if insn.op0_kind() == OpKind::NearBranch64 && flow != FlowControl::Call {
                let t = insn.near_branch_target();
                if t < limit {
                    reach = reach.max(t);
                }
            }
            let ends = match flow {
                FlowControl::Return | FlowControl::UnconditionalBranch => true,
                FlowControl::IndirectBranch => bytes.get((insn.next_ip() - start) as usize).is_none_or(|b| *b == 0xcc),
                _ => false,
            };
            if ends && reach <= insn.ip() {
                return insn.next_ip();
            }
        }
        limit
    }
}
