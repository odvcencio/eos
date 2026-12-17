//go:build arm64

#include "textflag.h"

TEXT ·needleDotNEON(SB), NOSPLIT, $0-28
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD blocks+16(FP), R2
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	CBZ R2, done
loop:
	VLD1.P 32(R0), [V0.B16, V1.B16]
	VLD1.P 32(R1), [V2.B16, V3.B16]
	WORD $0x0e22c006 // smull  v6.8h, v0.8b, v2.8b
	WORD $0x4e22c007 // smull2 v7.8h, v0.16b, v2.16b
	WORD $0x4e6068c4 // sadalp v4.4s, v6.8h
	WORD $0x4e6068e5 // sadalp v5.4s, v7.8h
	WORD $0x0e23c026 // smull  v6.8h, v1.8b, v3.8b
	WORD $0x4e23c027 // smull2 v7.8h, v1.16b, v3.16b
	WORD $0x4e6068c4 // sadalp v4.4s, v6.8h
	WORD $0x4e6068e5 // sadalp v5.4s, v7.8h
	SUB $1, R2
	CBNZ R2, loop
done:
	WORD $0x4ea58484 // add  v4.4s, v4.4s, v5.4s
	WORD $0x4eb1b884 // addv s4, v4.4s
	FMOVS F4, ret+24(FP)
	RET
