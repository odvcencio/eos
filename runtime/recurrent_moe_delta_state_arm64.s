//go:build arm64

#include "textflag.h"

#define VFMUL_4S(Rm, Rn, Rd) WORD $(0x6e20dc00 | ((Rm)<<16) | ((Rn)<<5) | (Rd))
#define VFADD_4S(Rm, Rn, Rd) WORD $(0x4e20d400 | ((Rm)<<16) | ((Rn)<<5) | (Rd))

#define PROJECT_LANE(M, PRED, RES) \
	VFMUL_4S(8, M, 15); \
	VFMUL_4S(15, 9, 16); \
	VFMUL_4S(15, 10, 17); \
	VFADD_4S(16, PRED, PRED); \
	VFADD_4S(17, RES, RES)

// Accumulate 16 value columns per tile across 8 tiles (128 columns total).
// Uses separate float32 multiply and add in exact scalar row order.
TEXT ·recurrentMoEDeltaProjectState128NEON(SB), NOSPLIT, $0-44
	MOVD prediction+0(FP), R0
	MOVD result+8(FP), R1
	MOVD matrix+16(FP), R2
	MOVD query+24(FP), R3
	MOVD key+32(FP), R4
	FMOVS decay+40(FP), F0
	VDUP V0.S[0], V8.S4
	MOVD $8, R5 // 8 tiles * 16 float32 = 128 columns
project_tile:
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1 (R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	MOVD R2, R6
	MOVD R3, R7
	MOVD R4, R8
	MOVD $128, R9
project_row:
	VLD1R.P 4(R8), [V9.S4]  // key[i]
	VLD1R.P 4(R7), [V10.S4] // query[i]
	VLD1 (R6), [V11.S4, V12.S4, V13.S4, V14.S4]
	PROJECT_LANE(11, 0, 4)
	PROJECT_LANE(12, 1, 5)
	PROJECT_LANE(13, 2, 6)
	PROJECT_LANE(14, 3, 7)
	ADD $512, R6 // 128 float32 per row
	SUB $1, R9
	CBNZ R9, project_row
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R1)
	ADD $64, R2
	SUB $1, R5
	CBNZ R5, project_tile
	RET

#define UPDATE_LANE(M, DELTA, TMP) \
	VFMUL_4S(8, M, M); \
	VFMUL_4S(9, DELTA, TMP); \
	VFADD_4S(TMP, M, M)

// Keep 32 delta columns in V0..V7 across 4 tiles (128 columns total).
TEXT ·recurrentMoEDeltaUpdateState128NEON(SB), NOSPLIT, $0-28
	MOVD matrix+0(FP), R0
	MOVD key+8(FP), R1
	MOVD delta+16(FP), R2
	FMOVS decay+24(FP), F0
	VDUP V0.S[0], V8.S4
	MOVD $4, R5 // 4 tiles * 32 float32 = 128 columns
update_tile:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	MOVD R0, R6
	MOVD R1, R7
	MOVD $128, R9
update_row:
	VLD1R.P 4(R7), [V9.S4] // key[i]
	VLD1 (R6), [V10.S4, V11.S4, V12.S4, V13.S4]
	UPDATE_LANE(10, 0, 18)
	UPDATE_LANE(11, 1, 19)
	UPDATE_LANE(12, 2, 20)
	UPDATE_LANE(13, 3, 21)
	VST1.P [V10.S4, V11.S4, V12.S4, V13.S4], 64(R6)
	VLD1 (R6), [V14.S4, V15.S4, V16.S4, V17.S4]
	UPDATE_LANE(14, 4, 18)
	UPDATE_LANE(15, 5, 19)
	UPDATE_LANE(16, 6, 20)
	UPDATE_LANE(17, 7, 21)
	VST1 [V14.S4, V15.S4, V16.S4, V17.S4], (R6)
	ADD $448, R6 // 64 (already advanced) + 448 = 512 bytes (128 float32)
	SUB $1, R9
	CBNZ R9, update_row
	ADD $128, R0
	SUB $1, R5
	CBNZ R5, update_tile
	RET
