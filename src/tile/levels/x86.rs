//! The loop that reads levels, in our own assembly. Each level depends on the ones before it, so there
//! is nothing that vectors could do at once. But the compiler needs more registers than there are,
//! and every instruction less counts here.

use super::{LevelReader, Levels, Place, ABOVE_ROWS, BASE_ROWS};
use crate::simd::Level;
use crate::symbol::{Four, TOP};
use std::mem::offset_of;

/// Reads the levels of a transform in both directions, if this processor can do it. Returns whether
/// it did.
#[inline]
#[allow(unsafe_code)]
pub(super) fn read(reader: &mut LevelReader, places: &[Place]) -> bool {
    let symbols = &mut *reader.symbols;
    let has_room = places.len() + reader.count <= reader.levels.found.len();
    let Some(last_bytes) = symbols.data.len().checked_sub(8) else { return false };
    let (Level::Avx2(_) | Level::Avx512(_)) = Level::get() else { return false };
    let Some(place) = places.last() else { return true };
    assert!(has_room);
    let mut state = State {
        window: symbols.window,
        range: symbols.range,
        kept: symbols.kept & Four::CHANGES,
        rows: reader.rows.as_mut_ptr(),
        levels: reader.levels,
        constants: &CONSTANTS,
        place,
        first: &places[0],
        count: reader.count,
        data: symbols.data.as_ptr(),
        last_bytes,
        position: symbols.position,
    };
    // SAFETY: The levels above exist only if the processor has BMI2 and LZCNT, and nothing else is
    // used that only some have. All pointers are to what the references above are for:
    //
    // - It reads the places from `place` back to `first`. They come from `places`, so all positions
    //   are inside of 32 columns and rows, and the levels around them are in the array too.
    // - The rows come from the two tables, which only have numbers below 64.
    // - Each place adds at most one position to `found`, and there is room for all of them.
    // - There are at least 8 bytes of data, and it never reads behind the last ones.
    unsafe { read_all(&mut state) };
    (symbols.window, symbols.range) = (state.window, state.range);
    (symbols.position, reader.count) = (state.position, state.count);
    true
}

/// What the assembly has to know. It changes the window, the range, the count and the position.
#[repr(C)]
struct State<'a> {
    /// These three are the same as in `SymbolDecoder`.
    window: u64,
    range: u64,
    kept: u64,
    rows: *mut Four,
    levels: *mut Levels,
    constants: &'a Constants,
    /// The last place, which comes first, and the first one.
    place: *const Place,
    first: *const Place,
    /// How many levels were found that are not zero.
    count: usize,
    data: *const u8,
    /// The position of the last 8 bytes.
    last_bytes: usize,
    position: usize,
}

/// Numbers that are faster to load than to calculate. All of them are at a distance from one
/// register.
#[repr(C)]
struct Constants {
    upper_bits: u64,
    rests: u64,
    top: u64,
    most: u64,
    /// For the values 0 to 2, the bits of all parts before them, and the value from bit 57 on.
    values: [u64; 3],
    /// By how much the number of uses grows. Its lowest bit belongs to something else, so that there
    /// are twice as many of them.
    steps: [u64; 256],
    /// How much the parts change, as a shift.
    rates: [u8; 256],
    base_rows: [u8; 128],
    above_rows: [u8; 256],
}

static CONSTANTS: Constants = {
    let mut constants = Constants {
        upper_bits: Four::UPPER_BITS,
        rests: Four::RESTS,
        top: TOP,
        most: Four::MOST,
        values: [Four::BEFORE[0], Four::BEFORE[1] | 1 << 57, Four::BEFORE[2] | 2 << 57],
        steps: [0; 256],
        rates: [7; 256],
        base_rows: BASE_ROWS,
        above_rows: ABOVE_ROWS,
    };
    let mut i = 0;
    while i < 256 {
        if i % 128 < 32 {
            constants.steps[i] = 1;
            constants.rates[i] = 5 + (i % 128 / 16) as u8;
        }
        i += 1;
    }
    constants
};

/// Starts to read a symbol with four values from the row in `rbp`. The carry flag says whether it
/// has the last one.
///
/// After this, `rax` has twice the lower ends of the range for the first three values, `r14` the one
/// for the third value at the top, `rdx` by how much the parts can get larger, `ecx` the rate, and
/// `r15` the number of uses.
macro_rules! start {
    () => {
        "
        mov rcx, [r10 + {UPPER_BITS}]
        and rcx, rbp
        mov rax, rbx
        shr rax, 56
        imul rax, rcx
        add rax, [r10 + {RESTS}]
        movzx r15d, bpl
        movzx ecx, byte ptr [r10 + r15 + {RATES}]
        mov rdx, [r10 + {MOST}]
        sub rdx, rbp
        shrx rdx, rdx, rcx
        and rdx, [rsp + 16]
        mov r14, [r10 + {TOP}]
        and r14, rax
        cmp rsi, r14
        "
    };
}

/// The rest for one of the first three values. It is in `r15` at the end. `$count` comes where the
/// carry flag says whether the value is above 0.
macro_rules! finish_small {
    ($count:literal) => {
        concat!(
            "
            shrx rcx, rbp, rcx
            and rcx, [rsp + 16]
            add rdx, rcx
            sub rbp, rcx
            add rbp, [r10 + 8*r15 + {STEPS}]
            rorx rcx, rax, 47
            and rcx, [r10 + {TOP}]
            rorx rax, rax, 30
            and rax, [r10 + {TOP}]
            mov r15, [r10 + {VALUES} + 16]
            cmp rsi, rcx
            cmovae r14, rcx
            cmovae rcx, rax
            cmovae r15, [r10 + {VALUES} + 8]
            cmp rsi, rax
            cmovae r14, rax
            cmovae rcx, rbx
            cmovae r15, [r10 + {VALUES}]
            ",
            $count,
            "
            sub rcx, r14
            sub rsi, r14
            lzcnt rax, rcx
            shlx rbx, rcx, rax
            shlx rsi, rsi, rax
            and rdx, r15
            add rbp, rdx
            mov [r9 + 8*r12], rbp
            shr r15, 57
            "
        )
    };
}

/// The rest for the last value. The changed row stays in `rbp`.
macro_rules! finish_last {
    () => {
        "
        add rbp, rdx
        add rbp, [r10 + 8*r15 + {STEPS}]
        lzcnt rax, r14
        shlx rbx, r14, rax
        shlx rsi, rsi, rax
        "
    };
}

/// Reads one of the four symbols for the part of a level above 3. It ends at 7 if this is the last
/// one of them. Otherwise it goes on behind `$next`, after the window was filled at `$fill` if that
/// is needed.
macro_rules! read_above {
    ($next:literal, $fill:literal) => {
        concat!(
            start!(),
            "jae 7f",
            finish_last!(),
            "
            add byte ptr [r8 + 2*r13], 3
            test esi, esi
            jz ",
            $fill,
            "f
            ",
            $next,
            ":"
        )
    };
}

/// Reads the levels of all places. Where things are:
///
/// - `rsi`: the window
/// - `rbx`: the range
/// - `rbp`: the row that is used, `r12`: its index, `r9`: all rows
/// - `r8`: the levels, `r11`: how many were found that are not zero
/// - `rdi`: the pointer to the place, `r13`: its position
/// - `r10`: the constants
/// - `[rsp]`: the state, `[rsp + 8]`: the first place, `[rsp + 16]`: the changes that are kept
///
/// The rest is for what does not last long. All labels have to begin with a digit above 1.
#[unsafe(naked)]
#[allow(unsafe_code)]
unsafe extern "sysv64" fn read_all(state: &mut State) {
    std::arch::naked_asm!(
        "
        push rbx
        push rbp
        push r12
        push r13
        push r14
        push r15
        push [rdi + {KEPT}]
        push [rdi + {FIRST}]
        push rdi
        mov rsi, [rdi + {WINDOW}]
        mov rbx, [rdi + {RANGE}]
        mov r8, [rdi + {LEVELS}]
        mov r9, [rdi + {ROWS}]
        mov r10, [rdi + {CONSTANTS}]
        mov r11, [rdi + {COUNT}]
        mov rdi, [rdi + {PLACE}]

        // The levels around select a row. Each has two bytes, with the part up to 3 in the second.
        .p2align 5
    2:
        movzx r13d, word ptr [rdi]
        movzx eax, byte ptr [rdi + 3]
        add al, [r8 + 2*r13 + 2*{STRIDE} + 3]
        add al, [r8 + 2*r13 + 4*{STRIDE} + 1]
        add al, [r8 + 2*r13 + 5]
        add al, [r8 + 2*r13 + 2*{STRIDE} + 1]
        add al, [r8 + 2*r13 + 3]
        movzx r12d, byte ptr [r10 + rax + {BASE_ROWS}]
        mov rbp, [r9 + 8*r12]
        // The next position replaces this one if the level is zero.
        mov [r8 + 2*r11 + {FOUND}], r13w
        mov eax, ebp
        and eax, 0xffffff
        cmp eax, {LIKELY}
        jb 70f
    71:
        ",
        start!(),
        "jb 5f",
        finish_small!("adc r11, 0"),
        "
        mov [r8 + 2*r13], r15b
        mov [r8 + 2*r13 + 1], r15b
    3:
        test esi, esi
        jz 80f
    4:
        sub rdi, 4
        cmp rdi, [rsp + 8]
        jae 2b

        pop rdi
        mov [rdi + {WINDOW}], rsi
        mov [rdi + {RANGE}], rbx
        mov [rdi + {COUNT}], r11
        add rsp, 16
        pop r15
        pop r14
        pop r13
        pop r12
        pop rbp
        pop rbx
        ret

        // The level is at least 3.
        .p2align 5
    5:
        ",
        finish_last!(),
        "
        mov [r9 + 8*r12], rbp
        inc r11
        mov word ptr [r8 + 2*r13], 0x303
        test esi, esi
        jz 81f
    6:
        movzx eax, byte ptr [rdi + 2]
        add al, [r8 + 2*r13 + 2*{STRIDE} + 2]
        add al, [r8 + 2*r13 + 2*{STRIDE}]
        add al, [r8 + 2*r13 + 2]
        movzx r12d, byte ptr [r10 + rax + {ABOVE_ROWS}]
        mov rbp, [r9 + 8*r12]
        ",
        read_above!("61", "82"),
        read_above!("62", "83"),
        read_above!("63", "84"),
        read_above!("64", "85"),
        "
        mov [r9 + 8*r12], rbp
        jmp 4b
    7:
        ",
        finish_small!(""),
        "
        add [r8 + 2*r13], r15b
        jmp 3b

        // Zero is likely. Then the processor can go on with the next level before this is done.
        .p2align 5
    70:
        shr eax, 13
        mov rcx, rbx
        shr rcx, 56
        imul eax, ecx
        shr eax, 1
        add eax, 12
        shl rax, 48
        cmp rsi, rax
        jb 71b
        sub rbx, rax
        sub rsi, rax
        movzx r15d, bpl
        movzx ecx, byte ptr [r10 + r15 + {RATES}]
        shrx rcx, rbp, rcx
        and rcx, [rsp + 16]
        sub rbp, rcx
        add rbp, [r10 + 8*r15 + {STEPS}]
        mov [r9 + 8*r12], rbp
        lzcnt rax, rbx
        shlx rbx, rbx, rax
        shlx rsi, rsi, rax
        test esi, esi
        jnz 4b

        // The window is empty.
    80: call 9f
        jmp 4b
    81: call 9f
        jmp 6b
    82: call 9f
        jmp 61b
    83: call 9f
        jmp 62b
    84: call 9f
        jmp 63b
    85: call 9f
        jmp 64b

        // Fills the window, in the same way as `SymbolDecoder::refill`.
    9:
        mov rdx, [rsp + 8]
        mov rax, [rdx + {POSITION}]
        mov r14, [rdx + {LAST_BYTES}]
        mov rcx, [rdx + {DATA}]
        sub rax, r14
        jg 92f
        add rax, r14
        mov rcx, [rcx + rax]
        bswap rcx
    91:
        not rcx
        tzcnt r14, rsi
        btc rsi, r14
        mov eax, r14d
        not eax
        shrx rcx, rcx, rax
        mov eax, r14d
        and eax, 7
        shrx rcx, rcx, rax
        or rcx, 1
        shlx rcx, rcx, rax
        or rsi, rcx
        shr r14, 3
        add [rdx + {POSITION}], r14
        ret
        // There are less than 8 bytes, or none. Zeros follow.
    92:
        mov rcx, [rcx + r14]
        bswap rcx
        lea r14, [8*rax]
        shlx rcx, rcx, r14
        xor r14d, r14d
        cmp rax, 8
        cmovae rcx, r14
        jmp 91b
        ",
        WINDOW = const offset_of!(State, window),
        RANGE = const offset_of!(State, range),
        KEPT = const offset_of!(State, kept),
        ROWS = const offset_of!(State, rows),
        LEVELS = const offset_of!(State, levels),
        CONSTANTS = const offset_of!(State, constants),
        PLACE = const offset_of!(State, place),
        FIRST = const offset_of!(State, first),
        COUNT = const offset_of!(State, count),
        DATA = const offset_of!(State, data),
        LAST_BYTES = const offset_of!(State, last_bytes),
        POSITION = const offset_of!(State, position),
        UPPER_BITS = const offset_of!(Constants, upper_bits),
        RESTS = const offset_of!(Constants, rests),
        TOP = const offset_of!(Constants, top),
        MOST = const offset_of!(Constants, most),
        VALUES = const offset_of!(Constants, values),
        STEPS = const offset_of!(Constants, steps),
        RATES = const offset_of!(Constants, rates),
        BASE_ROWS = const offset_of!(Constants, base_rows),
        ABOVE_ROWS = const offset_of!(Constants, above_rows),
        FOUND = const offset_of!(Levels, found),
        STRIDE = const super::STRIDE,
        LIKELY = const Four::LIKELY,
    )
}
