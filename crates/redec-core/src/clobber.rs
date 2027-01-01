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
    pub cookie_check: bool,
}

impl Callee {
    pub const UNKNOWN: Callee = Callee {
        clobbers: VOLATILE,
        cookie_check: false,
    };
}

/// Results per call target, shared by the threads of a whole-binary run.
#[derive(Default)]
pub struct ClobberCache(RwLock<HashMap<u64, Callee>>);

pub fn callee(bin: &Binary, va: u64, cache: Option<&ClobberCache>) -> Callee {
    if bin.arch.bitness() != 64 {
        return Callee::UNKNOWN;
    }
    if let Some(c) = cache.and_then(|c| c.0.read().ok()?.get(&va).copied()) {
        return c;
    }
    let cookie_check = is_cookie_check(bin, va);
    let mut budget = MAX_INSNS;
    let result = Callee {
        clobbers: if cookie_check {
            gpr(1)
        } else {
            explore(bin, va, 0, &mut budget, cache).unwrap_or(VOLATILE)
        },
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
