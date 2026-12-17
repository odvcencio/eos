//go:build arm64

#include "textflag.h"

#define VFMUL_4S(Rm, Rn, Rd) WORD $(0x6e20dc00 | ((Rm)<<16) | ((Rn)<<5) | (Rd))
#define VFADD_4S(Rm, Rn, Rd) WORD $(0x4e20d400 | ((Rm)<<16) | ((Rn)<<5) | (Rd))
#define VFCMGTZ_4S(Rn, Rd)   WORD $(0x4ea0c800 | ((Rn)<<5) | (Rd))
#define VAND_16B(Rm, Rn, Rd) WORD $(0x4e201c00 | ((Rm)<<16) | ((Rn)<<5) | (Rd))
#define VRELU_4S(V)          VFCMGTZ_4S(V, 14); VAND_16B(14, V, V)

// Four output rows, eight independent samples across pairs of 128-bit NEON registers.
TEXT ·apply4(SB), NOSPLIT, $0-49
	MOVD dst+0(FP), R0
	MOVD weights+8(FP), R1
	MOVD bias+16(FP), R2
	MOVD input+24(FP), R3
	MOVD rows+32(FP), R4
	MOVD cols+40(FP), R5
	MOVBU relu+48(FP), R6
	CBZ R4, apply_done
	LSL $2, R5, R15 // row stride in bytes = cols * 4
apply_row:
	VLD1R (R2), [V0.S4]
	VLD1R.P 4(R2), [V1.S4]
	VLD1R (R2), [V2.S4]
	VLD1R.P 4(R2), [V3.S4]
	VLD1R (R2), [V4.S4]
	VLD1R.P 4(R2), [V5.S4]
	VLD1R (R2), [V6.S4]
	VLD1R.P 4(R2), [V7.S4]
	MOVD R1, R9
	ADD R15, R9, R11
	ADD R15, R11, R12
	ADD R15, R12, R13
	ADD R15, R13, R1 // advance weights base by 4 rows for next iteration
	MOVD R3, R8      // reset input pointer to input[0]
	MOVD R5, R10     // column counter = cols
	CBZ R10, apply_accum_done
apply_col:
	VLD1.P 32(R8), [V8.S4, V9.S4]
	VLD1R.P 4(R9), [V10.S4]
	VLD1R.P 4(R11), [V11.S4]
	VLD1R.P 4(R12), [V12.S4]
	VLD1R.P 4(R13), [V13.S4]
	VFMUL_4S(8, 10, 14)
	VFADD_4S(14, 0, 0)
	VFMUL_4S(9, 10, 15)
	VFADD_4S(15, 1, 1)
	VFMUL_4S(8, 11, 14)
	VFADD_4S(14, 2, 2)
	VFMUL_4S(9, 11, 15)
	VFADD_4S(15, 3, 3)
	VFMUL_4S(8, 12, 14)
	VFADD_4S(14, 4, 4)
	VFMUL_4S(9, 12, 15)
	VFADD_4S(15, 5, 5)
	VFMUL_4S(8, 13, 14)
	VFADD_4S(14, 6, 6)
	VFMUL_4S(9, 13, 15)
	VFADD_4S(15, 7, 7)
	SUB $1, R10
	CBNZ R10, apply_col
apply_accum_done:
	CBZ R6, apply_store
	VRELU_4S(0)
	VRELU_4S(1)
	VRELU_4S(2)
	VRELU_4S(3)
	VRELU_4S(4)
	VRELU_4S(5)
	VRELU_4S(6)
	VRELU_4S(7)
apply_store:
	VST1.P [V0.S4, V1.S4], 32(R0)
	VST1.P [V2.S4, V3.S4], 32(R0)
	VST1.P [V4.S4, V5.S4], 32(R0)
	VST1.P [V6.S4, V7.S4], 32(R0)
	SUB $4, R4
	CBNZ R4, apply_row
apply_done:
	RET
