//! Regression tests for decompiler correctness, on small hand-assembled functions.

//     sub rcx, rdx
//     je done
//     inc rdx
// done:
//     mov rax, rcx
//     ret
const LIVE_OUT: &[u8] = &[
    0x48, 0x29, 0xd1, 0x74, 0x03, 0x48, 0xff, 0xc2, 0x48, 0x89, 0xc8, 0xc3,
];

//     add rdx, rcx
//     mov rcx, [rbx]
//     call 0x140001800
//     ret
const STALE_ARG: &[u8] = &[
    0x48, 0x01, 0xca, 0x48, 0x8b, 0x0b, 0xe8, 0xf5, 0x07, 0x00, 0x00, 0xc3,
];

//     div rsi
//     mov r14, rdx
//     mov rax, r14
//     ret
const DIV_REMAINDER: &[u8] = &[
    0x48, 0xf7, 0xf6, 0x49, 0x89, 0xd6, 0x4c, 0x89, 0xf0, 0xc3,
];

//     mov rcx, 7
//     mov r10, rcx
//     call 0x140001800
//     mov rax, rcx
//     ret
const CALL_CLOBBER: &[u8] = &[
    0xb9, 0x07, 0x00, 0x00, 0x00, 0x49, 0x89, 0xca, 0xe8, 0xf3, 0x07, 0x00,
    0x00, 0x48, 0x89, 0xc8, 0xc3,
];

//     push rbx
//     mov rbx, rcx
//     call 0x140001800
//     mov rcx, rbx
//     pop rbx
//     jmp 0x140001900
const TAIL_CALL: &[u8] = &[
    0x53, 0x48, 0x89, 0xcb, 0xe8, 0xf7, 0x07, 0x00, 0x00, 0x48, 0x89, 0xd9,
    0x5b, 0xe9, 0xee, 0x08, 0x00, 0x00,
];

//     test ecx, ecx
//     je 0x140001900
//     mov eax, 1
//     ret
const COND_TAIL_CALL: &[u8] = &[
    0x85, 0xc9, 0x0f, 0x84, 0xf8, 0x08, 0x00, 0x00, 0xb8, 0x01, 0x00, 0x00,
    0x00, 0xc3,
];

//     cmp ecx, 2
//     ja no_case
//     lea rdx, [rel $$ - 0x1000]
//     mov eax, ecx
//     mov eax, [rdx+rax*4+0x2000]
//     add rax, rdx
//     jmp rax
// case0:
//     mov eax, 10
//     ret
// case1:
//     mov eax, 11
//     ret
// case2:
//     mov eax, 12
//     ret
// no_case:
//     xor eax, eax
//     ret
const SWITCH: &[u8] = &[
    0x83, 0xf9, 0x02, 0x77, 0x27, 0x48, 0x8d, 0x15, 0xf4, 0xef, 0xff, 0xff,
    0x89, 0xc8, 0x8b, 0x84, 0x82, 0x00, 0x20, 0x00, 0x00, 0x48, 0x01, 0xd0,
    0xff, 0xe0, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x0b, 0x00, 0x00,
    0x00, 0xc3, 0xb8, 0x0c, 0x00, 0x00, 0x00, 0xc3, 0x31, 0xc0, 0xc3,
];

//     lea eax, [rcx-1]
//     cmp eax, 2
//     ja no_case
//     cdqe
//     lea rdx, [rel $$ - 0x1000]
//     mov eax, [rdx+rax*4+0x2000]
//     add rax, rdx
//     jmp rax
// case0:
//     mov eax, 10
//     ret
// case1:
//     mov eax, 11
//     ret
// case2:
//     mov eax, 12
//     ret
// no_case:
//     xor eax, eax
//     ret
const SWITCH_WIDENED: &[u8] = &[
    0x8d, 0x41, 0xff, 0x83, 0xf8, 0x02, 0x77, 0x27, 0x48, 0x98, 0x48, 0x8d,
    0x15, 0xef, 0xef, 0xff, 0xff, 0x8b, 0x84, 0x82, 0x00, 0x20, 0x00, 0x00,
    0x48, 0x01, 0xd0, 0xff, 0xe0, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0xc3, 0xb8,
    0x0b, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x0c, 0x00, 0x00, 0x00, 0xc3, 0x31,
    0xc0, 0xc3,
];

//     movsx rax, byte [rcx]
//     lea rdx, [rel $$ - 0x1000]
//     mov eax, [rdx+rax*4+0x2000]
//     add rax, rdx
//     jmp rax
// case0:
//     mov eax, 10
//     ret
// case1:
//     mov eax, 11
//     ret
// case2:
//     mov eax, 12
//     ret
const SWITCH_BYTE_INDEX: &[u8] = &[
    0x48, 0x0f, 0xbe, 0x01, 0x48, 0x8d, 0x15, 0xf5, 0xef, 0xff, 0xff, 0x8b,
    0x84, 0x82, 0x00, 0x20, 0x00, 0x00, 0x48, 0x01, 0xd0, 0xff, 0xe0, 0xb8,
    0x0a, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x0b, 0x00, 0x00, 0x00, 0xc3, 0xb8,
    0x0c, 0x00, 0x00, 0x00, 0xc3,
];

//     cmp ecx, 2
//     ja no_case
//     mov eax, ecx
//     mov eax, [rdi+rax*4+0x2000]
//     add rax, rdi
//     jmp rax
// case0:
//     mov eax, 10
//     ret
// case1:
//     mov eax, 11
//     ret
// case2:
//     mov eax, 12
//     ret
// no_case:
//     xor eax, eax
//     ret
const SWITCH_FAR_BASE: &[u8] = &[
    0x83, 0xf9, 0x02, 0x77, 0x20, 0x89, 0xc8, 0x8b, 0x84, 0x87, 0x00, 0x20,
    0x00, 0x00, 0x48, 0x01, 0xf8, 0xff, 0xe0, 0xb8, 0x0a, 0x00, 0x00, 0x00,
    0xc3, 0xb8, 0x0b, 0x00, 0x00, 0x00, 0xc3, 0xb8, 0x0c, 0x00, 0x00, 0x00,
    0xc3, 0x31, 0xc0, 0xc3,
];

//     lea rdx, [rel $$ - 0x1000]
//     mov eax, ecx
//     sub rsp, 8
//     mov eax, [rdx+rax*4+0x2000]
//     add rax, rdx
//     jmp rax
//     mov eax, 10
//     ret
const SWITCH_UNBOUNDED: &[u8] = &[
    0x48, 0x8d, 0x15, 0xf9, 0xef, 0xff, 0xff, 0x89, 0xc8, 0x48, 0x83, 0xec,
    0x08, 0x8b, 0x84, 0x82, 0x00, 0x20, 0x00, 0x00, 0x48, 0x01, 0xd0, 0xff,
    0xe0, 0xb8, 0x0a, 0x00, 0x00, 0x00, 0xc3,
];

//     push rbx
//     sub rsp, 0x40
//     mov qword [rsp+0x20], 5
//     lea rax, [rsp+0x30]
//     mov [rsp+0x28], rax
//     mov ecx, 1
//     mov edx, 2
//     mov r8d, 3
//     mov r9d, 4
//     call 0x140001800
//     add rsp, 0x40
//     pop rbx
//     ret
const STACK_ARGS: &[u8] = &[
    0x53, 0x48, 0x83, 0xec, 0x40, 0x48, 0xc7, 0x44, 0x24, 0x20, 0x05, 0x00,
    0x00, 0x00, 0x48, 0x8d, 0x44, 0x24, 0x30, 0x48, 0x89, 0x44, 0x24, 0x28,
    0xb9, 0x01, 0x00, 0x00, 0x00, 0xba, 0x02, 0x00, 0x00, 0x00, 0x41, 0xb8,
    0x03, 0x00, 0x00, 0x00, 0x41, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xe8, 0xcd,
    0x07, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x40, 0x5b, 0xc3,
];

//     mov rax, rsp
//     jmp 0x140001100
const CHUNK_ROOT: &[u8] = &[
    0x48, 0x89, 0xe0, 0xe9, 0xf8, 0x00, 0x00, 0x00,
];

//     mov ecx, 9
//     call 0x140001800
//     ret
const CHUNK_TAIL: &[u8] = &[
    0xb9, 0x09, 0x00, 0x00, 0x00, 0xe8, 0xf6, 0x06, 0x00, 0x00, 0xc3,
];

//     cmp rcx, 5
//     mov rcx, rdx
//     je skip
//     mov eax, 1
//     ret
// skip:
//     mov rax, rcx
//     ret
const FLAGS_STALE: &[u8] = &[
    0x48, 0x83, 0xf9, 0x05, 0x48, 0x89, 0xd1, 0x74, 0x06, 0xb8, 0x01, 0x00,
    0x00, 0x00, 0xc3, 0x48, 0x89, 0xc8, 0xc3,
];

// outer:
//     dec rcx
//     je out
// inner:
//     dec rdx
//     je out
//     test r8, r8
//     jne inner
//     jmp outer
// out:
//     xor eax, eax
//     ret
const NESTED_LOOP_EXIT: &[u8] = &[
    0x48, 0xff, 0xc9, 0x74, 0x0c, 0x48, 0xff, 0xca, 0x74, 0x07, 0x4d, 0x85,
    0xc0, 0x75, 0xf6, 0xeb, 0xef, 0x31, 0xc0, 0xc3,
];

//     movss xmm0, [rcx+4]
//     mulss xmm0, [rcx+8]
//     ret
const FLOAT_RETURN: &[u8] = &[
    0xf3, 0x0f, 0x10, 0x41, 0x04, 0xf3, 0x0f, 0x59, 0x41, 0x08, 0xc3,
];

//     test edx, edx
//     je other
//     mov ecx, 8
//     jmp go
// other:
//     mov ecx, 16
// go:
//     call 0x140001800
//     ret
const ARG_SET_IN_OTHER_BLOCKS: &[u8] = &[
    0x85, 0xd2, 0x74, 0x07, 0xb9, 0x08, 0x00, 0x00, 0x00, 0xeb, 0x05, 0xb9, 0x10, 0x00, 0x00, 0x00,
    0xe8, 0xeb, 0x07, 0x00, 0x00, 0xc3,
];

//     mov dl, 1
//     call 0x140001800
//     ret
const BYTE_ARG: &[u8] = &[0xb2, 0x01, 0xe8, 0xf9, 0x07, 0x00, 0x00, 0xc3];

//     mov ecx, 5
//     movss xmm0, [rdx]
//     call 0x140001800
//     ret
const INT_AND_FLOAT_IN_ONE_SLOT: &[u8] = &[
    0xb9, 0x05, 0x00, 0x00, 0x00, 0xf3, 0x0f, 0x10, 0x02, 0xe8, 0xf2, 0x07, 0x00, 0x00, 0xc3,
];

//     mov edx, 7
//     rep stosb
//     call 0x140001800
//     ret
const ARG_SET_BEFORE_FILL: &[u8] = &[
    0xba, 0x07, 0x00, 0x00, 0x00, 0xf3, 0xaa, 0xe8, 0xf4, 0x07, 0x00, 0x00, 0xc3,
];

//     call 0x140001800
//     mulss xmm0, xmm1
//     ret
const FLOAT_CALL_RESULT: &[u8] = &[
    0xe8, 0xfb, 0x07, 0x00, 0x00, 0xf3, 0x0f, 0x59, 0xc1, 0xc3,
];

mod common;
use common::*;
use redec_core::account;
use redec_core::func::discover;
use redec_core::{decompile_function, Resolver};

fn assert_has(c: &str, needle: &str) {
    assert!(c.contains(needle), "missing `{needle}` in:\n{c}");
}

fn assert_lacks(c: &str, needle: &str) {
    assert!(!c.contains(needle), "unexpected `{needle}` in:\n{c}");
}

#[test]
fn value_live_into_a_later_block_is_kept() {
    let c = decompile(LIVE_OUT).structured_c;
    assert_has(&c, "rcx = (rcx - rdx);");
}

#[test]
fn argument_is_not_rewritten_after_its_input_changes() {
    let c = decompile(STALE_ARG).structured_c;
    // Both arguments read the values from before the call, so `rcx` in the
    // second one is the parameter, not the first argument.
    assert_has(&c, "sub_140001800(*(uint64_t*)(rbx), (rdx + rcx))");
    assert_lacks(&c, "((rdx + rcx) + rcx)");
}

#[test]
fn division_remainder_uses_the_original_dividend() {
    let c = decompile(DIV_REMAINDER).structured_c;
    assert_has(&c, "__urem_wide(rdx, rax, rsi)");
    assert_lacks(&c, "/ rsi) % rsi");
}

#[test]
fn calls_clobber_volatile_registers() {
    let c = decompile(CALL_CLOBBER).structured_c;
    assert_lacks(&c, "return 7;");
    assert_has(&c, "return rcx;");
}

#[test]
fn tail_call_and_its_parameter_survive() {
    let c = decompile(TAIL_CALL).structured_c;
    assert_has(&c, "sub_140001800(");
    assert_has(&c, "sub_140001900(rbx)");
    assert_has(&c, "sub_140001000(int64_t rcx)");
}

#[test]
fn conditional_tail_call_survives() {
    let c = decompile(COND_TAIL_CALL).structured_c;
    assert_has(&c, "sub_140001900(");
}

#[test]
fn proven_jump_table_recovers_every_case() {
    let (case0, case1, case2) = (0x101au32, 0x1020u32, 0x1026u32);
    let table: Vec<u8> = [case0, case1, case2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bin = image(&[(TEXT, SWITCH)], &table, &[]);
    let f = function(&bin, TEXT);
    let d = decompile_function(&bin, &f, &Resolver::none());
    assert_eq!(d.cfg.switches.len(), 1);
    let want: Vec<u64> = [case0, case1, case2].iter().map(|v| BASE + *v as u64).collect();
    assert_eq!(d.cfg.switches[0].targets, want);
    assert!(d.limitations.is_empty(), "{:?}", d.limitations);
    for needle in ["case 0:", "case 1:", "case 2:", "return 10;", "return 11;", "return 12;"] {
        assert_has(&d.structured_c, needle);
    }
}

#[test]
fn jump_table_index_widened_by_cdqe_is_recovered() {
    let (case0, case1, case2) = (0x101du32, 0x1023u32, 0x1029u32);
    let table: Vec<u8> = [case0, case1, case2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bin = image(&[(TEXT, SWITCH_WIDENED)], &table, &[]);
    let f = function(&bin, TEXT);
    let d = decompile_function(&bin, &f, &Resolver::none());
    assert_eq!(d.cfg.switches.len(), 1, "{}", d.structured_c);
    let want: Vec<u64> = [case0, case1, case2].iter().map(|v| BASE + *v as u64).collect();
    assert_eq!(d.cfg.switches[0].targets, want);
}

#[test]
fn signed_byte_index_is_sized_by_contents_and_flagged() {
    let (case0, case1, case2) = (0x1017u32, 0x101du32, 0x1023u32);
    let table: Vec<u8> = [case0, case1, case2, 0xffff_ffff]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bin = image(&[(TEXT, SWITCH_BYTE_INDEX)], &table, &[]);
    let f = function(&bin, TEXT);
    let d = decompile_function(&bin, &f, &Resolver::none());
    assert_eq!(d.cfg.switches.len(), 1, "{}", d.structured_c);
    assert!(d.cfg.switches[0].inferred);
    assert_eq!(d.cfg.switches[0].targets.len(), 3);
    assert_has(&d.structured_c, "// redec: jump table at");
}

#[test]
fn image_base_register_set_far_away_is_recognized() {
    let (case0, case1, case2) = (0x1013u32, 0x1019u32, 0x101fu32);
    let table: Vec<u8> = [case0, case1, case2]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bin = image(&[(TEXT, SWITCH_FAR_BASE)], &table, &[]);
    let f = function(&bin, TEXT);
    let d = decompile_function(&bin, &f, &Resolver::none());
    assert_eq!(d.cfg.switches.len(), 1, "{}", d.structured_c);
    assert!(!d.cfg.switches[0].inferred);
    let want: Vec<u64> = [case0, case1, case2].iter().map(|v| BASE + *v as u64).collect();
    assert_eq!(d.cfg.switches[0].targets, want);
}

#[test]
fn jump_table_without_a_bound_is_not_fabricated() {
    let table = 0x1000u32.to_le_bytes().repeat(8);
    let bin = image(&[(TEXT, SWITCH_UNBOUNDED)], &table, &[]);
    let f = function(&bin, TEXT);
    let d = decompile_function(&bin, &f, &Resolver::none());
    assert!(d.cfg.switches.is_empty());
    assert!(
        d.limitations.iter().any(|l| l.contains("unresolved indirect jump")),
        "{:?}",
        d.limitations
    );
    assert_has(&d.structured_c, "// redec: unresolved indirect jump");
}

#[test]
fn stack_slots_and_stack_arguments_are_recovered() {
    let c = decompile(STACK_ARGS).structured_c;
    assert_has(&c, "sub_140001800(1, 2, 3, 4, 5, &var_18)");
    assert_lacks(&c, "rsp");
    assert_lacks(&c, "rbx");
}

#[test]
fn chained_chunk_belongs_to_its_root() {
    let tail = TEXT + 0x100;
    let bin = image(
        &[(TEXT, CHUNK_ROOT), (tail, CHUNK_TAIL)],
        &[],
        &[(tail, TEXT)],
    );
    let funcs = discover(&bin, None);
    assert_eq!(funcs.len(), 1);
    assert!(funcs[0].contains(tail));
    let d = decompile_function(&bin, &funcs[0], &Resolver::none());
    assert_has(&d.structured_c, "sub_140001800(9)");
}

#[test]
fn compare_keeps_its_original_operand() {
    let c = decompile(FLAGS_STALE).structured_c;
    assert_has(&c, "rcx_before = rcx;");
    assert_has(&c, "(rcx_before == 5)");
    assert_lacks(&c, "(rcx == 5)");
    assert_lacks(&c, "(rdx == 5)");
}

#[test]
fn nested_loop_exit_places_every_block() {
    let d = decompile(NESTED_LOOP_EXIT);
    assert!(d.limitations.is_empty(), "{:?}", d.limitations);
    assert_has(&d.structured_c, "return 0;");
}

#[test]
fn float_return_value_is_kept() {
    let c = decompile(FLOAT_RETURN).structured_c;
    assert_has(&c, "float sub_140001000(");
    assert_has(&c, "return (rcx->field_4 * rcx->field_8);");
}

#[test]
fn argument_set_in_earlier_blocks_is_kept() {
    let c = decompile(ARG_SET_IN_OTHER_BLOCKS).structured_c;
    assert_has(&c, "rcx = 8;");
    assert_has(&c, "rcx = 16;");
    assert_has(&c, "sub_140001800(rcx)");
}

#[test]
fn argument_written_through_a_low_byte_is_kept() {
    let c = decompile(BYTE_ARG).structured_c;
    assert_has(&c, "sub_140001800(rcx, 1)");
}

#[test]
fn doubtful_argument_slot_names_both_registers() {
    let c = decompile(INT_AND_FLOAT_IN_ONE_SLOT).structured_c;
    assert_has(&c, "sub_140001800(either(5, ");
}

#[test]
fn inline_fill_does_not_end_the_argument_list() {
    let c = decompile(ARG_SET_BEFORE_FILL).structured_c;
    assert_has(&c, "sub_140001800(0, 7)");
}

#[test]
fn float_result_of_a_call_is_named() {
    let c = decompile(FLOAT_CALL_RESULT).structured_c;
    assert_has(&c, "xmm0 = sub_140001800(");
    assert_has(&c, "return (xmm0 * xmm1);");
}

// ---------------------------------------------------------------------------
// The accounting audit, callees, constants
// ---------------------------------------------------------------------------

fn lost(bin: &redec_core::loader::Binary, d: &redec_core::DecompiledFunction) -> Vec<String> {
    let mut counts = account::AccountStats::default();
    account::check(bin, d, None, &mut counts).iter().map(|l| l.text.clone()).collect()
}

/// The audit must see a statement that goes missing, whatever removed it.
#[test]
fn account_reports_a_removed_statement() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let code = assemble(&[
        Instruction::with2(Code::Mov_r32_rm32, EAX, MemoryOperand::with_base(RCX)).unwrap(),
        Instruction::with2(Code::Mov_rm32_imm32, MemoryOperand::with_base(RCX), 5).unwrap(),
        Instruction::with2(Code::Add_rm32_imm8, EAX, 5).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let bin = image(&[(TEXT, &code)], &[], &[]);
    let d = decompile(&code);
    assert_eq!(lost(&bin, &d), Vec::<String>::new(), "{}", d.structured_c);

    for gone in 0..3 {
        let mut d = decompile(&code);
        let ip = d.cfg.blocks[0].insns[gone].va;
        let b = &mut d.lifted.blocks[0];
        for i in (0..b.ips.len()).rev() {
            if b.ips[i] == ip {
                b.ips.remove(i);
                b.stmts.remove(i);
            }
        }
        d.lifted.moved.retain(|m| m.0 != ip && m.1 != ip);
        let lost = lost(&bin, &d);
        assert!(!lost.is_empty(), "instruction {gone} went missing unnoticed");
    }
}

/// What a small callee leaves alone is still there after the call.
#[test]
fn value_survives_a_call_that_does_not_touch_it() {
    use iced_x86::{Code, Instruction, Register::*};
    let caller = assemble(&[
        Instruction::with2(Code::Mov_r32_imm32, R10D, 7).unwrap(),
        Instruction::with_branch(Code::Call_rel32_64, TEXT + 0x800).unwrap(),
        Instruction::with2(Code::Mov_r32_rm32, EAX, R10D).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    // mov ecx, 1; ret    and    mov r10d, 1; ret
    for (callee, kept) in [(&[0xb9u8, 1, 0, 0, 0, 0xc3][..], true), (&[0x41, 0xba, 1, 0, 0, 0, 0xc3], false)] {
        let bin = image(&[(TEXT, &caller), (TEXT + 0x800, callee)], &[], &[]);
        let d = decompile_function(&bin, &function(&bin, TEXT), &Resolver::none());
        assert_eq!(d.structured_c.contains("return 7;"), kept, "{}", d.structured_c);
        assert_eq!(lost(&bin, &d).len(), 0, "{}", d.structured_c);
    }
}

/// A call through the control flow guard dispatcher goes to the address in rax.
#[test]
fn guarded_call_names_its_real_target() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let code = assemble(&[
        Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with2(Code::Mov_r64_rm64, RAX, MemoryOperand::with_base_displ(RDX, 8)).unwrap(),
        Instruction::with1(Code::Call_rm64, MemoryOperand::with_base_displ(RIP, RDATA as i64)).unwrap(),
        Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let mut bin = image(&[(TEXT, &code)], &[0; 16], &[]);
    bin.guard_dispatch = vec![RDATA];
    let d = decompile_function(&bin, &function(&bin, TEXT), &Resolver::none());
    assert_has(&d.structured_c, "rax = rdx->field_8(");
    assert_eq!(lost(&bin, &d).len(), 0);
}

/// Floats in read-only data print as numbers, sign masks as what they do.
#[test]
fn float_constants_and_masks_are_named() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let mut rdata = 1.5f32.to_le_bytes().to_vec();
    rdata.resize(16, 0);
    rdata.extend(0x7fff_ffffu32.to_le_bytes().repeat(4));
    rdata.extend(0x8000_0000u32.to_le_bytes().repeat(4));
    let at = |o: u64| MemoryOperand::with_base_displ(RIP, (RDATA + o) as i64);
    for (op, offset, text) in [
        (Code::Mulss_xmm_xmmm32, 0, "(xmm0 * 1.5f)"),
        (Code::Andps_xmm_xmmm128, 16, "fabs(xmm0)"),
        (Code::Xorps_xmm_xmmm128, 32, "-(xmm0)"),
    ] {
        let code = assemble(&[
            Instruction::with2(op, XMM0, at(offset)).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let mut bin = image(&[(TEXT, &code)], &rdata, &[]);
        let d = decompile_function(&bin, &function(&bin, TEXT), &Resolver::none());
        assert_has(&d.structured_c, text);
        // In writable data the value is not known.
        bin.sections[1].writable = true;
        let d = decompile_function(&bin, &function(&bin, TEXT), &Resolver::none());
        assert_lacks(&d.structured_c, text);
    }
}

/// Two accesses of different size at one offset cannot share a field.
#[test]
fn field_of_another_size_is_spelled_out() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let code = assemble(&[
        Instruction::with2(Code::Mov_r32_rm32, EAX, MemoryOperand::with_base_displ(RCX, 8)).unwrap(),
        Instruction::with2(Code::Mov_rm8_imm8, MemoryOperand::with_base_displ(RCX, 8), 1).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let c = decompile(&code).structured_c;
    assert_has(&c, "rcx->field_8;");
    assert_has(&c, "*(uint8_t*)((rcx + 8)) = 1;");
}

// ---------------------------------------------------------------------------
// References
// ---------------------------------------------------------------------------

/// Jumps that leave a function, pointers in data, the exception table, a table
/// read through the image base: all lead somewhere.
#[test]
fn references_cover_jumps_pointers_and_tables() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    use redec_core::refs::How;
    let (callee, global, table) = (TEXT + 0x800, RDATA + 0x40, RDATA + 0x80);
    let calls = assemble(&[
        Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with_branch(Code::Call_rel32_64, callee).unwrap(),
        Instruction::with2(Code::Mov_rm32_r32, MemoryOperand::with_base_displ(RIP, global as i64), EAX).unwrap(),
        Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let jumps = assemble_at(
        TEXT + 0x400,
        &[
                Instruction::with2(Code::Movups_xmm_xmmm128, XMM0, MemoryOperand::with_base_displ(RIP, global as i64 - 8)).unwrap(),
                Instruction::with2(Code::Lea_r64_m, RDX, MemoryOperand::with_base_displ(RIP, BASE as i64)).unwrap(),
                Instruction::with2(
                    Code::Mov_r64_rm64,
                    RAX,
                    MemoryOperand::new(RDX, RCX, 8, (table - BASE) as i64, 8, false, iced_x86::Register::None),
                )
                .unwrap(),
                Instruction::with_branch(Code::Jmp_rel32_64, callee).unwrap(),
        ],
    );
    let mut rdata = vec![0u8; 0x100];
    rdata[0x10..0x18].copy_from_slice(&callee.to_le_bytes());
    let bin = image(&[(TEXT, &calls), (TEXT + 0x400, &jumps), (callee, &[0xc3])], &rdata, &[]);
    let p = redec_core::Program::from_binary(bin);

    let how = |va: u64| p.references(va).iter().map(|r| (r.how, r.func)).collect::<Vec<_>>();
    let (a, b) = (Some(TEXT), Some(TEXT + 0x400));
    assert_eq!(
        how(callee),
        [(How::Call, a), (How::TailJump, b), (How::ExceptionTable, Some(callee)), (How::Pointer, Option::None)]
    );
    assert_eq!(p.callers(callee), [TEXT, TEXT + 0x400]);
    assert_eq!(p.callees(&p.find_function(TEXT + 0x400)), [callee]);
    assert_eq!(how(global), [(How::Write, a), (How::Read, b)]);
    assert_eq!(how(table), [(How::Read, b)]);
}

/// A parameter that only travels on to a callee is an argument of that call and
/// a parameter of the function; one the callee ignores is neither.
#[test]
fn a_parameter_passed_on_unchanged_is_an_argument() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let callee = TEXT + 0x80;
    let outer = assemble(&[
        Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with2(Code::Lea_r64_m, RCX, MemoryOperand::with_base_displ(RCX, 0x40)).unwrap(),
        Instruction::with_branch(Code::Call_rel32_64, callee).unwrap(),
        Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    // Reads rcx, rdx and xmm2, and writes r9 before reading it.
    let inner = assemble_at(
        callee,
        &[
            Instruction::with2(Code::Mov_rm64_r64, MemoryOperand::with_base(RCX), RDX).unwrap(),
            Instruction::with2(Code::Movss_xmmm32_xmm, MemoryOperand::with_base_displ(RCX, 8), XMM2).unwrap(),
            Instruction::with2(Code::Xor_r32_rm32, R9D, R9D).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, MemoryOperand::with_base_displ(RCX, 0x10), R9).unwrap(),
            Instruction::with(Code::Retnq),
        ],
    );
    let bin = image(&[(TEXT, &outer), (callee, &inner)], &[], &[]);
    let p = redec_core::Program::from_binary(bin);
    let c = p.decompile(&p.find_function(TEXT)).structured_c;
    assert!(c.contains("sub_140001080((rcx + 64), rdx, xmm2)") || c.contains("sub_140001080((rcx + 0x40), rdx, xmm2)"), "{c}");
    assert!(!c.contains("r9") && !c.contains("xmm3"), "{c}");
}

// ---------------------------------------------------------------------------
// The same function in another build
// ---------------------------------------------------------------------------

/// Code with a constant of its own.
fn worker(at: u64, constant: i32) -> Vec<u8> {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let v = [
        Instruction::with2(Code::Mov_r32_rm32, EAX, MemoryOperand::with_base_displ(RCX, 0x10)).unwrap(),
        Instruction::with2(Code::Imul_r32_rm32, EAX, EDX).unwrap(),
        Instruction::with2(Code::Add_EAX_imm32, EAX, constant).unwrap(),
        Instruction::with2(Code::Xor_rm32_r32, EAX, EDX).unwrap(),
        Instruction::with2(Code::Mov_rm32_r32, MemoryOperand::with_base_displ(RCX, 0x14), EAX).unwrap(),
        Instruction::with2(Code::Sub_rm32_r32, EAX, EDX).unwrap(),
        Instruction::with(Code::Retnq),
    ];
    assemble_at(at, &v)
}

fn calls(at: u64, constant: i32, callees: &[u64]) -> Vec<u8> {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let mut v = vec![
        Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with2(Code::Mov_rm32_imm32, MemoryOperand::with_base_displ(RCX, 0x30), constant).unwrap(),
        Instruction::with2(Code::Mov_rm32_imm32, MemoryOperand::with_base_displ(RCX, 0x34), constant + 1).unwrap(),
    ];
    v.extend(callees.iter().map(|&c| Instruction::with_branch(Code::Call_rel32_64, c).unwrap()));
    v.push(Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap());
    v.push(Instruction::with(Code::Retnq));
    assemble_at(at, &v)
}

/// Copies of one function change places between two builds; the caller tells
/// them apart, and without a caller the answer is that it is not known.
#[test]
fn match_tells_copies_apart_or_says_so() {
    use redec_core::matching::{Matcher, Sure};
    use redec_core::Program;
    let program = |parts: &[(u64, Vec<u8>)]| {
        let code: Vec<(u64, &[u8])> = parts.iter().map(|(va, b)| (*va, &b[..])).collect();
        Program::from_binary(image(&code, &[], &[]))
    };
    let t = |n: u64| TEXT + 0x100 * n;
    let old = program(&[
        (t(0), calls(t(0), 1000, &[t(1), t(2), t(3)])),
        (t(1), worker(t(1), 7)),
        (t(2), worker(t(2), 7)),
        (t(3), worker(t(3), 555)),
        (t(4), worker(t(4), 9)),
        (t(5), worker(t(5), 9)),
    ]);
    // The first two copies trade places, one function gets another constant,
    // and everything moves by two.
    let new = program(&[
        (t(1), worker(t(1), 12345)),
        (t(2), calls(t(2), 1000, &[t(4), t(3), t(5)])),
        (t(3), worker(t(3), 7)),
        (t(4), worker(t(4), 7)),
        (t(5), worker(t(5), 556)),
        (t(6), worker(t(6), 9)),
        (t(7), worker(t(7), 9)),
    ]);
    let m = Matcher::new(&old, &new);
    for (from, to) in [(0, 2), (1, 4), (2, 3), (3, 5)] {
        let r = m.find(t(from));
        assert_eq!(r.new, Some(t(to)), "{}", r.text());
        assert_eq!(r.same_code, from != 3);
    }
    assert_eq!(m.find(t(1) + 3).new, Some(t(4) + 3), "inside a function");
    for from in [4, 5] {
        let r = m.find(t(from));
        assert_eq!((r.new, r.sure), (None, Sure::NotFound), "{}", r.text());
    }
}

/// A long function that moved and has one changed callee is still found, but
/// never as certain. An address inside an instruction is named as such.
#[test]
fn match_finds_long_code_with_one_changed_callee() {
    use redec_core::matching::{Matcher, Sure};
    use redec_core::Program;
    let program = |parts: &[(u64, Vec<u8>)]| {
        let code: Vec<(u64, &[u8])> = parts.iter().map(|(va, b)| (*va, &b[..])).collect();
        Program::from_binary(image(&code, &[], &[]))
    };
    let t = |n: u64| TEXT + 0x200 * n;
    let mut callees = vec![t(2); 50];
    callees.push(t(3));
    let old = program(&[
        (t(1), calls(t(1), 1000, &callees)),
        (t(2), calls(t(2), 2000, &[t(3)])),
        (t(3), worker(t(3), 7)),
        (t(4), calls(t(4), 3000, &[t(3), t(3)])),
    ]);
    let moved = |last: u64| {
        let mut callees = vec![t(2); 50];
        callees.push(last);
        program(&[
            (t(2), calls(t(2), 2000, &[t(3)])),
            (t(3), worker(t(3), 7)),
            (t(4), calls(t(4), 3000, &[t(3), t(3)])),
            (t(5), calls(t(5), 1000, &callees)),
        ])
    };
    let new = moved(t(4));
    let m = Matcher::new(&old, &new);
    let r = m.find(t(1));
    assert_eq!((r.new, r.sure), (Some(t(5)), Sure::Likely), "{}", r.text());
    let r = m.find(t(1) + 1);
    assert!(r.new.is_none() && r.text().contains("not the start of an instruction"), "{}", r.text());
}

// ---------------------------------------------------------------------------
// Everything about one function
// ---------------------------------------------------------------------------

/// The pack names the caller, the callee, the constant with its value, the
/// string, who else writes the global, and the call it cannot follow.
#[test]
fn read_lists_what_the_function_uses() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let (caller, helper, writer) = (TEXT + 0x100, TEXT + 0x200, TEXT + 0x300);
    let data = RDATA + 0x1000;
    let at = |va: u64| MemoryOperand::with_base_displ(RIP, va as i64);
    let f = assemble(&[
        Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with2(Code::Movss_xmm_xmmm32, XMM0, at(RDATA)).unwrap(),
        Instruction::with2(Code::Mulss_xmm_xmmm32, XMM0, at(data)).unwrap(),
        Instruction::with2(Code::Movss_xmmm32_xmm, MemoryOperand::with_base_displ(RCX, 8), XMM0).unwrap(),
        Instruction::with2(Code::Lea_r64_m, RCX, at(RDATA + 0x10)).unwrap(),
        Instruction::with_branch(Code::Call_rel32_64, helper).unwrap(),
        Instruction::with1(Code::Call_rm64, MemoryOperand::with_base_displ(RAX, 0x18)).unwrap(),
        Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let call = |va, to| {
        assemble_at(
            va,
            &[
                Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap(),
                Instruction::with_branch(Code::Call_rel32_64, to).unwrap(),
                Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap(),
                Instruction::with(Code::Retnq),
            ],
        )
    };
    let (c, h) = (call(caller, TEXT), call(helper, writer));
    let w = assemble_at(
        writer,
        &[Instruction::with2(Code::Movss_xmmm32_xmm, at(data), XMM1).unwrap(), Instruction::with(Code::Retnq)],
    );
    let mut rdata = vec![0u8; 0x40];
    rdata[..4].copy_from_slice(&1.5f32.to_le_bytes());
    rdata[0x10..0x1b].copy_from_slice(b"hello world");
    let mut bin = image(&[(TEXT, &f), (caller, &c), (helper, &h), (writer, &w)], &rdata, &[]);
    bin.sections.push(redec_core::loader::Section {
        name: ".data".into(),
        va: data,
        size: 0x40,
        executable: false,
        writable: true,
        data: vec![0; 0x40],
    });
    let text = redec_core::Program::from_binary(bin).read(TEXT + 4);
    for want in [
        "0x140001004 is inside it",
        "0x140001100  sub_140001100  call",
        "0x140001200  sub_140001200",
        "as a float 1.5",
        "\"hello world\"",
        "write in 1 others: sub_140001300",
        "[rax+18h]",
    ] {
        assert!(text.contains(want), "no {want} in\n{text}");
    }
}

// ---------------------------------------------------------------------------
// Statements that were false
// ---------------------------------------------------------------------------

/// `f` at the start of the code, calling `callee`; the C of `f`.
fn call_to(before: &[iced_x86::Instruction], callee: &[iced_x86::Instruction]) -> String {
    use iced_x86::{Code, Instruction, Register::*};
    let at = TEXT + 0x80;
    let mut f = vec![Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x28).unwrap()];
    f.extend_from_slice(before);
    f.push(Instruction::with_branch(Code::Call_rel32_64, at).unwrap());
    f.push(Instruction::with2(Code::Add_rm64_imm8, RSP, 0x28).unwrap());
    f.push(Instruction::with(Code::Retnq));
    let (f, callee) = (assemble(&f), assemble_at(at, callee));
    let p = redec_core::Program::from_binary(image(&[(TEXT, &f), (at, &callee)], &[], &[]));
    p.decompile(&p.find_function(TEXT)).structured_c
}

/// An integer and a float register share each argument slot. The argument is
/// the one the callee reads, whatever was written to the other.
#[test]
fn an_argument_is_the_register_the_callee_reads() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let ret = Instruction::with(Code::Retnq);
    let reads_rcx = [Instruction::with2(Code::Mov_rm64_imm32, MemoryOperand::with_base(RCX), 0).unwrap(), ret];
    let reads_xmm0 = [Instruction::with2(Code::Mulss_xmm_xmmm32, XMM0, XMM0).unwrap(), ret];
    let copy = [
        Instruction::with2(Code::Movups_xmm_xmmm128, XMM0, MemoryOperand::with_base(RCX)).unwrap(),
        Instruction::with2(Code::Movups_xmmm128_xmm, MemoryOperand::with_base_displ(RCX, 0x10), XMM0).unwrap(),
    ];
    assert_has(&call_to(&copy, &reads_rcx), "sub_140001080(rcx)");
    let both = [
        Instruction::with2(Code::Mov_r32_imm32, ECX, 5).unwrap(),
        Instruction::with2(Code::Movss_xmm_xmmm32, XMM0, MemoryOperand::with_base(RDX)).unwrap(),
    ];
    let c = call_to(&both, &reads_rcx);
    assert_has(&c, "sub_140001080(5)");
    assert_lacks(&c, "either");
    let c = call_to(&both, &reads_xmm0);
    assert!(c.contains("sub_140001080(xmm0)") || c.contains("sub_140001080(*(float*)(rdx))"), "{c}");
}

/// A callee that was not followed to the end may read the other register of a
/// slot too, so what was written there stays in the C.
#[test]
fn what_the_callee_may_read_stays() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let before = [
        Instruction::with2(Code::Mov_r32_imm32, ECX, 5).unwrap(),
        Instruction::with2(Code::Movss_xmm_xmmm32, XMM0, MemoryOperand::with_base(RDX)).unwrap(),
        Instruction::with2(Code::Addss_xmm_xmmm32, XMM0, XMM0).unwrap(),
    ];
    let load = Instruction::with2(Code::Mov_r64_rm64, RAX, MemoryOperand::with_base(RCX)).unwrap();
    let c = call_to(&before, &[load, Instruction::with1(Code::Jmp_rm64, MemoryOperand::with_base(RAX)).unwrap()]);
    assert_has(&c, "sub_140001080(5);  /* may also read xmm0 */");
    assert_has(&c, "xmm0 = (xmm0 + xmm0);");
    // This one is known not to.
    let c = call_to(&before, &[load, Instruction::with(Code::Retnq)]);
    assert_has(&c, "sub_140001080(5);");
    assert_lacks(&c, "may also read");
}

/// What a register held before it was written again is no reference.
#[test]
fn an_overwritten_image_base_makes_no_reference() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let base = |r| Instruction::with2(Code::Lea_r64_m, r, MemoryOperand::with_base_displ(RIP, BASE as i64)).unwrap();
    let table = |r, o: u64| {
        let m = MemoryOperand::new(r, RDX, 4, (RDATA + o - BASE) as i64, 8, false, iced_x86::Register::None);
        Instruction::with2(Code::Mov_r32_rm32, R10D, m).unwrap()
    };
    let (callee, other) = (TEXT + 0x200, TEXT + 0x100);
    // Held over a jump past code that overwrites it, and over a call that
    // leaves it alone; gone after the load, and in the next function.
    let f = assemble(&[
        base(R9),
        Instruction::with2(Code::Test_rm32_r32, ECX, ECX).unwrap(),
        labelled_branch(Code::Je_rel8_64, 1),
        Instruction::with2(Code::Mov_r64_rm64, R9, MemoryOperand::with_base(RCX)).unwrap(),
        table(R9, 0x10),
        Instruction::with(Code::Retnq),
        label(table(R9, 0x20), 1),
        Instruction::with_branch(Code::Call_rel32_64, callee).unwrap(),
        table(R9, 0x30),
        base(RBX),
        Instruction::with(Code::Retnq),
    ]);
    let g = assemble_at(other, &[table(RBX, 0x40), Instruction::with(Code::Retnq)]);
    let p = redec_core::Program::from_binary(image(&[(TEXT, &f), (other, &g), (callee, &[0xc3])], &[0; 0x100], &[]));
    let seen = |o: u64| !p.references(RDATA + o).is_empty();
    assert_eq!([0x10, 0x20, 0x30, 0x40].map(seen), [false, true, true, false]);
}

fn label(mut i: iced_x86::Instruction, label: u64) -> iced_x86::Instruction {
    i.set_ip(label);
    i
}

fn labelled_branch(code: iced_x86::Code, to: u64) -> iced_x86::Instruction {
    iced_x86::Instruction::with_branch(code, to).unwrap()
}

/// Exception data and jump tables name code by its distance from the image base.
/// The exception table's own entries do so too, and are no use of the function.
#[test]
fn read_shows_possible_offsets_in_data() {
    let mut rdata = vec![0u8; 0x40];
    let offset = (TEXT - BASE) as u32;
    // A copy of the function's entry, then a table.
    rdata[0x10..0x14].copy_from_slice(&offset.to_le_bytes());
    rdata[0x14..0x18].copy_from_slice(&(offset + 1).to_le_bytes());
    rdata[0x24..0x28].copy_from_slice(&offset.to_le_bytes());
    let text = redec_core::Program::from_binary(image(&[(TEXT, &[0xc3])], &rdata, &[])).read(TEXT);
    assert_has(&text, "0x140002024  possible: ");
    assert_lacks(&text, "0x140002010");
    assert_has(&text, "nothing certain found");
}

/// An instruction that is only a comment in the C is not resolved.
#[test]
fn read_counts_instructions_kept_as_comments() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let code = assemble(&[
        Instruction::with2(Code::Xchg_rm32_r32, MemoryOperand::with_base(RCX), EDX).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let text = redec_core::Program::from_binary(image(&[(TEXT, &code)], &[], &[])).read(TEXT);
    let open = &text[text.find("== Not resolved").unwrap()..text.find("== C\n").unwrap()];
    assert_has(open, "xchg");
    assert_lacks(open, "nothing");
}

/// A stack slot is declared as wide as it is written, and the audit sees a
/// store that became narrower.
#[test]
fn wide_stores_stay_wide() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let code = assemble(&[
        Instruction::with2(Code::Sub_rm64_imm8, RSP, 0x38).unwrap(),
        Instruction::with2(Code::Movdqu_xmm_xmmm128, XMM0, MemoryOperand::with_base(RCX)).unwrap(),
        Instruction::with2(Code::Movdqu_xmmm128_xmm, MemoryOperand::with_base_displ(RSP, 0x20), XMM0).unwrap(),
        Instruction::with2(Code::Lea_r64_m, RCX, MemoryOperand::with_base_displ(RSP, 0x20)).unwrap(),
        Instruction::with_branch(Code::Call_rel32_64, TEXT + 0x800).unwrap(),
        Instruction::with2(Code::Add_rm64_imm8, RSP, 0x38).unwrap(),
        Instruction::with(Code::Retnq),
    ]);
    let bin = image(&[(TEXT, &code)], &[], &[]);
    let mut d = decompile(&code);
    assert_has(&d.structured_c, "__m128 var_18;");
    assert_eq!(lost(&bin, &d).len(), 0, "{}", d.structured_c);
    for s in d.lifted.blocks.iter_mut().flat_map(|b| &mut b.stmts) {
        if let redec_core::ir::Stmt::Store { size, .. } = s {
            *size = 8;
        }
    }
    assert_eq!(lost(&bin, &d).len(), 1);
}

/// The flags after a call are the callee's.
#[test]
fn flags_do_not_survive_a_call() {
    use iced_x86::{Code, Instruction, Register::*};
    let code = |call: bool| {
        let mut v = vec![Instruction::with2(Code::Cmp_rm32_imm8, EBX, 5).unwrap()];
        v.extend(call.then(|| Instruction::with_branch(Code::Call_rel32_64, TEXT + 0x800).unwrap()));
        v.push(labelled_branch(Code::Jl_rel8_64, 1));
        v.push(Instruction::with1(Code::Inc_rm32, ESI).unwrap());
        v.push(label(Instruction::with(Code::Retnq), 1));
        assemble(&v)
    };
    assert_lacks(&decompile(&code(false)).structured_c, "__unknown(");
    assert_has(&decompile(&code(true)).structured_c, "__unknown(");
}

/// C reads `-0x80000000` as a positive number.
#[test]
fn the_lowest_32_bit_number_keeps_its_sign() {
    use iced_x86::{Code, Instruction, MemoryOperand, Register::*};
    let c = decompile(&assemble(&[
        Instruction::with2(Code::Mov_rm64_imm32, MemoryOperand::with_base(RCX), i32::MIN).unwrap(),
        Instruction::with(Code::Retnq),
    ]))
    .structured_c;
    assert_has(&c, "= -0x80000000LL;");
}
