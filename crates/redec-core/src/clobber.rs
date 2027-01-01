//! Which volatile registers a directly called function can change. Optimized
//! code relies on a small callee leaving some of them alone (the stack cookie
//! check keeps the return value in rax, for one), so assuming that every call
//! destroys all of them would delete values the program still uses.

use crate::loader::Binary;
use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};
use std::collections::HashMap;
use std::sync::RwLock;

/// One bit per register: 0..16 the GPRs, 16..48 the vector registers.
pub type Set = u64;

pub const fn gpr(n: u64) -> Set {
    1 << n
}
pub const fn xmm(n: u64) -> Set {
    1 << (16 + n)
}
pub const RAX: Set = gpr(0);
pub const XMM0: Set = xmm(0);
/// rax rcx rdx r8-r11, xmm0-xmm5
pub const VOLATILE: Set =
    gpr(0) | gpr(1) | gpr(2) | gpr(8) | gpr(9) | gpr(10) | gpr(11) | (0x3f << 16);

/// Instructions looked at per call target, its own callees included.
const MAX_INSNS: usize = 160;
const MAX_DEPTH: usize = 3;

/// Name given to the compiler's stack cookie check.
pub const COOKIE_CHECK: &str = "__security_check_cookie";

pub fn reg_bit(r: Register) -> Set {
    if r.is_gpr() {
        1 << (r.full_register() as u32 - Register::RAX as u32)
    } else if r.is_vector_register() {
        1 << (16 + r.full_register() as u32 - Register::ZMM0 as u32)
    } else {
        0
    }
}

/// What a call does to the caller's registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Callee {
    /// Volatile registers it may change.
    pub clobbers: Set,
    /// Argument registers it reads before writing them: bits 0..4 for rcx rdx
    /// r8 r9, 4..8 for xmm0 to xmm3. Empty when none was found.
    pub reads: u8,
    /// Those it may read in code that was not followed.
    pub may_read: u8,
    pub cookie_check: bool,
}

impl Callee {
    pub const UNKNOWN: Callee = Callee {
        clobbers: VOLATILE,
        reads: 0,
        may_read: 0xff,
        cookie_check: false,
    };
}

/// Results per call target, shared by the threads of a whole-binary run.
#[derive(Default)]
pub struct ClobberCache(RwLock<HashMap<u64, Callee>>, RwLock<HashMap<u64, Set>>);

/// Volatile registers a call to `va` may change.
pub fn changes(bin: &Binary, va: u64, cache: Option<&ClobberCache>) -> Set {
    if let Some(c) = cache.and_then(|c| c.1.read().ok()?.get(&va).copied()) {
        return c;
    }
    // Without the other results, which depend on who asked first.
    let result = explore(bin, va, 0, &mut { MAX_INSNS }, None).unwrap_or(VOLATILE);
    if let Some(mut map) = cache.and_then(|c| c.1.write().ok()) {
        map.insert(va, result);
    }
    result
}

pub fn callee(bin: &Binary, va: u64, cache: Option<&ClobberCache>) -> Callee {
    if bin.arch.bitness() != 64 {
        return Callee::UNKNOWN;
    }
    if let Some(c) = cache.and_then(|c| c.0.read().ok()?.get(&va).copied()) {
        return c;
    }
    let cookie_check = is_cookie_check(bin, va);
    let mut budget = MAX_INSNS;
    let (reads, may_read) = reads(bin, va, 0, &mut { MAX_INSNS }, cache);
    let result = Callee {
        clobbers: if cookie_check {
            gpr(1)
        } else {
            explore(bin, va, 0, &mut budget, cache).unwrap_or(VOLATILE)
        },
        reads,
        may_read: may_read & !reads,
        cookie_check,
    };
    if let Some(mut map) = cache.and_then(|c| c.0.write().ok()) {
        map.insert(va, result);
    }
    result
}

fn is_imm(k: OpKind) -> bool {
    !matches!(k, OpKind::Register | OpKind::Memory)
}

/// `cmp rcx,[cookie]; jne; rol rcx,16; test cx,0xffff; jne; ret`
fn is_cookie_check(bin: &Binary, va: u64) -> bool {
    use Mnemonic::*;
    let Some(bytes) = bin.bytes_at(va, 32) else {
        return false;
    };
    let mut dec = Decoder::with_ip(64, bytes, va, DecoderOptions::NONE);
    [Cmp, Jne, Rol, Test, Jne, Ret].iter().all(|&want| {
        let i = dec.decode();
        i.mnemonic() == want
            && match want {
                Cmp => i.op0_register() == Register::RCX && i.is_ip_rel_memory_operand(),
                Rol => i.op0_register() == Register::RCX && i.immediate8() == 16,
                Test => i.op0_register() == Register::CX && i.immediate16() == 0xffff,
                _ => true,
            }
    })
}

/// Everything the code reachable from `va` may write, or None when it could not
/// be followed to the end.
fn explore(
    bin: &Binary,
    va: u64,
    depth: usize,
    budget: &mut usize,
    cache: Option<&ClobberCache>,
) -> Option<Set> {
    if depth > 0 {
        if let Some(c) = cache.and_then(|c| c.0.read().ok()?.get(&va).copied()) {
            return Some(c.clobbers);
        }
    }
    let mut factory = InstructionInfoFactory::new();
    let mut insn = Instruction::default();
    let mut written: Set = 0;
    let mut seen: Vec<u64> = Vec::new();
    let mut work = vec![va];
    let mut returns = false;
    while let Some(start) = work.pop() {
        if seen.contains(&start) {
            continue;
        }
        seen.push(start);
        let bytes = bin.bytes_at(start, 1024)?;
        let mut dec = Decoder::with_ip(64, bytes, start, DecoderOptions::NONE);
        loop {
            if *budget == 0 || !dec.can_decode() {
                return None;
            }
            *budget -= 1;
            dec.decode_out(&mut insn);
            match insn.flow_control() {
                FlowControl::Return => {
                    returns = true;
                    break;
                }
                FlowControl::Exception => break,
                FlowControl::Interrupt => {
                    // int3 and int 29h end the path.
                    if insn.mnemonic() == Mnemonic::Int3 || insn.immediate8() == 0x29 {
                        break;
                    }
                    return None;
                }
                FlowControl::Call => {
                    if depth == MAX_DEPTH || !is_imm(insn.op0_kind()) {
                        return None;
                    }
                    written |= explore(bin, insn.near_branch_target(), depth + 1, budget, cache)?;
                }
                FlowControl::UnconditionalBranch => {
                    work.push(insn.near_branch_target());
                    break;
                }
                FlowControl::ConditionalBranch => work.push(insn.near_branch_target()),
                FlowControl::Next => {
                    if insn.is_invalid() {
                        return None;
                    }
                    for u in factory.info(&insn).used_registers() {
                        if !matches!(u.access(), OpAccess::Read | OpAccess::CondRead | OpAccess::NoMemAccess) {
                            written |= reg_bit(u.register());
                        }
                    }
                }
                _ => return None,
            }
            if seen.contains(&dec.ip()) {
                break;
            }
        }
        if written & VOLATILE == VOLATILE {
            return Some(VOLATILE);
        }
    }
    // Nothing is known about code that only ever stops.
    returns.then_some(written & VOLATILE)
}

/// Argument registers in the order of [`Callee::reads`].
const ARGS: [Set; 8] = [gpr(1), gpr(2), gpr(8), gpr(9), xmm(0), xmm(1), xmm(2), xmm(3)];

/// The set of the argument registers in `bits`.
pub fn arg_set(bits: u8) -> Set {
    ARGS.iter().enumerate().filter(|(k, _)| bits >> k & 1 != 0).fold(0, |m, (_, r)| m | r)
}

/// The argument registers in a set, as in [`Callee::reads`].
pub fn arg_bits(set: Set) -> u8 {
    ARGS.iter().enumerate().fold(0u8, |m, (k, r)| m | ((set & r != 0) as u8) << k)
}

/// Argument registers that some path from `va` reads before it writes them, and
/// those that code which was not followed may read.
fn reads(bin: &Binary, va: u64, depth: usize, budget: &mut usize, cache: Option<&ClobberCache>) -> (u8, u8) {
    let mut factory = InstructionInfoFactory::new();
    let mut insn = Instruction::default();
    let (mut found, mut open) = (0u8, 0u8);
    // Where a path started, with the registers already written there.
    let mut seen: Vec<(u64, u8)> = Vec::new();
    let mut work = vec![(va, 0u8)];
    while let Some((start, mut written)) = work.pop() {
        if seen.iter().any(|s| s.0 == start && s.1 & !written == 0) {
            continue;
        }
        seen.push((start, written));
        let Some(bytes) = bin.bytes_at(start, 1024) else {
            open |= !written;
            continue;
        };
        let mut dec = Decoder::with_ip(64, bytes, start, DecoderOptions::NONE);
        while found | written != 0xff {
            if *budget == 0 || !dec.can_decode() {
                open |= !written;
                break;
            }
            *budget -= 1;
            dec.decode_out(&mut insn);
            if insn.is_invalid() {
                open |= !written;
                break;
            }
            // `push rcx` only makes room on the stack.
            if insn.mnemonic() != Mnemonic::Push {
                let (mut r, mut w) = (0, 0);
                for u in factory.info(&insn).used_registers() {
                    let bit = arg_bits(reg_bit(u.register()));
                    match u.access() {
                        OpAccess::Read | OpAccess::CondRead => r |= bit,
                        OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                            r |= bit;
                            w |= bit;
                        }
                        OpAccess::Write => w |= bit,
                        _ => {}
                    }
                }
                found |= r & !written;
                written |= w;
            }
            match insn.flow_control() {
                FlowControl::Next => {}
                FlowControl::ConditionalBranch => work.push((insn.near_branch_target(), written)),
                FlowControl::UnconditionalBranch => {
                    work.push((insn.near_branch_target(), written));
                    break;
                }
                FlowControl::Call => {
                    if depth == MAX_DEPTH || !is_imm(insn.op0_kind()) {
                        open |= !written;
                        break;
                    }
                    let to = insn.near_branch_target();
                    let inner = reads(bin, to, depth + 1, budget, cache);
                    found |= inner.0 & !written;
                    open |= inner.1 & !written;
                    // What the inner call leaves alone can still be read.
                    if *budget > 0 && found | written != 0xff {
                        written |= arg_bits(changes(bin, to, cache));
                    }
                }
                FlowControl::Return | FlowControl::Exception => break,
                FlowControl::Interrupt if insn.mnemonic() == Mnemonic::Int3 || insn.immediate8() == 0x29 => break,
                _ => {
                    open |= !written;
                    break;
                }
            }
        }
    }
    (found, open)
}
