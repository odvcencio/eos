//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import "os"

const (
	envRecurrentMoESM89PackedB    = "EOS_RECURRENT_MOE_SM89_PACKED_B"
	envRecurrentMoESM89SharedFork = "EOS_RECURRENT_MOE_SM89_SHARED_FORK"
	envRecurrentMoESM89Bounds     = "EOS_RECURRENT_MOE_SM89_BOUNDS"
	envRecurrentMoESM89Rows128    = "EOS_RECURRENT_MOE_SM89_ROWS128"
	envRecurrentMoESM89Warp4      = "EOS_RECURRENT_MOE_SM89_WARP4"
	envRecurrentMoESM89GQA8       = "EOS_RECURRENT_MOE_SM89_GQA8"
)

// Only residentPrefillSM80PTX contains the packed-B tensor-core path.
// It is opt-in on Ada, independently of overlap with the shared expert.
func enableResidentPackedB(major, minor int, sm80Module bool) bool {
	if !sm80Module {
		return false
	}
	if major >= 12 {
		return true
	}
	return major == 8 && minor == 9 && os.Getenv(envRecurrentMoESM89PackedB) == "1"
}

func enableResidentSharedFork(major, minor int) bool {
	if major >= 12 {
		return true
	}
	return major == 8 && minor == 9 && os.Getenv(envRecurrentMoESM89SharedFork) == "1"
}

// The interval scorer uses integer tensor cores in deltaNetPrefillSM80PTX.
// Keep the original Ada scorer if the driver loaded the fallback module.
func enableResidentIndexBounds(major, minor int, sm80Module bool) bool {
	if major >= 12 {
		return true
	}
	return major == 8 && minor == 9 && sm80Module && os.Getenv(envRecurrentMoESM89Bounds) == "1"
}

func enableResidentRows128(major, minor int, sm80Module bool) bool {
	if major >= 12 {
		return true
	}
	return major == 8 && minor == 9 && sm80Module && os.Getenv(envRecurrentMoESM89Rows128) == "1"
}

func enableResidentResidualWarp4(major, minor int, sm80Module bool) bool {
	if major >= 12 {
		return true
	}
	return major == 8 && minor == 9 && sm80Module && os.Getenv(envRecurrentMoESM89Warp4) == "1"
}

func enableResidentGQA8(major, minor int) bool {
	if major >= 12 {
		return true
	}
	return major == 8 && minor == 9 && os.Getenv(envRecurrentMoESM89GQA8) == "1"
}
