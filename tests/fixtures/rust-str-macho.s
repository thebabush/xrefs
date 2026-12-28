// Build on macOS with Apple Clang and ld:
// clang -target arm64-apple-macos11 -c rust-str-macho.s -o /tmp/rust-str-macho.o
// ld -arch arm64 -bundle -platform_version macos 11.0 11.0 -no_fixup_chains -undefined dynamic_lookup \
//   -o rust-str-macho.arm64 /tmp/rust-str-macho.o

.text
.p2align 2
.globl _fixture_function
_fixture_function:
    ret

.section __TEXT,__const
Lstring:
    .ascii "fixture string"
Lstring_end:
    .ascii " adjacent literal"

.section __DATA_CONST,__const
.p2align 3
.globl _fixture_str
_fixture_str:
    .quad Lstring
    .quad Lstring_end - Lstring
