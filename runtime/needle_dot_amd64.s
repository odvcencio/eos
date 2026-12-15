#include "textflag.h"

// func needleDotAVX2(a, b *int8, blocks int) int32
// Widen both signed rows before multiplying. Pair sums can reach 32768,
// so a saturating 16-bit multiply-add would change routing decisions.
TEXT ·needleDotAVX2(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ blocks+16(FP), CX
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5
loop:
	VPMOVSXBW (SI), Y0
	VPMOVSXBW (DI), Y1
	VPMOVSXBW 16(SI), Y2
	VPMOVSXBW 16(DI), Y3
	VPMADDWD Y1, Y0, Y0
	VPMADDWD Y3, Y2, Y2
	VPADDD Y0, Y4, Y4
	VPADDD Y2, Y5, Y5
	ADDQ $32, SI
	ADDQ $32, DI
	DECQ CX
	JNZ loop
	VPADDD Y4, Y5, Y4
	VEXTRACTI128 $1, Y4, X0
	VPADDD X0, X4, X4
	VPHADDD X4, X4, X4
	VPHADDD X4, X4, X4
	VMOVD X4, ret+24(FP)
	VZEROUPPER
	RET
