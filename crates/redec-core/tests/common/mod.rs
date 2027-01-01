//! A hand-built image around a few functions.
#![allow(dead_code)]

use iced_x86::{BlockEncoder, BlockEncoderOptions, Instruction, InstructionBlock};
use redec_core::func::{discover, Function};
use redec_core::loader::{Binary, Section};
use redec_core::{decompile_function, Arch, DecompiledFunction, Resolver};
use std::collections::{HashMap, HashSet};

pub const BASE: u64 = 0x1_4000_0000;
pub const TEXT: u64 = BASE + 0x1000;
pub const RDATA: u64 = BASE + 0x2000;

/// A minimal x64 image: code at the given addresses, plus `.rdata`.
pub fn image(code: &[(u64, &[u8])], rdata: &[u8], roots: &[(u64, u64)]) -> Binary {
    let mut text = vec![0xccu8; 0x1000];
    let mut pdata = Vec::new();
    for (va, bytes) in code {
        let at = (*va - TEXT) as usize;
        text[at..at + bytes.len()].copy_from_slice(bytes);
        pdata.push((*va, *va + bytes.len() as u64));
    }
    pdata.sort_unstable();
    Binary {
        path: "fixture".into(),
        arch: Arch::X64,
        image_base: BASE,
        entry: 0,
        sections: vec![
            Section {
                name: ".text".into(),
                va: TEXT,
                size: 0x1000,
                executable: true,
                writable: false,
                data: text,
            },
            Section {
                name: ".rdata".into(),
                va: RDATA,
                size: rdata.len() as u64,
                executable: false,
                writable: false,
                data: rdata.to_vec(),
            },
        ],
        symbols: Vec::new(),
        pdata,
        imports: Vec::new(),
        handlers: Vec::new(),
        chunk_roots: roots.iter().copied().collect::<HashMap<_, _>>(),
        noreturn_slots: HashSet::new(),
        guard_dispatch: Vec::new(),
    }
}

pub fn function(bin: &Binary, va: u64) -> Function {
    discover(bin, None)
        .into_iter()
        .find(|f| f.va == va)
        .expect("function discovered")
}

pub fn decompile(code: &[u8]) -> DecompiledFunction {
    let bin = image(&[(TEXT, code)], &[], &[]);
    let f = function(&bin, TEXT);
    decompile_function(&bin, &f, &Resolver::none())
}

/// Bytes of these instructions at [`TEXT`]. A branch goes to the instruction
/// whose address is set to the branch target.
pub fn assemble(insns: &[Instruction]) -> Vec<u8> {
    assemble_at(TEXT, insns)
}

pub fn assemble_at(va: u64, insns: &[Instruction]) -> Vec<u8> {
    let block = InstructionBlock::new(insns, va);
    BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).expect("encodes").code_buffer
}
