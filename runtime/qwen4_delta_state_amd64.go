//go:build amd64

package eosruntime

import "golang.org/x/sys/cpu"

//go:noescape
func qwen4DeltaProjectState128AVX(prediction, result, matrix, query, key *float32, decay float32)

//go:noescape
func qwen4DeltaUpdateState128AVX(matrix, key, delta *float32, decay float32)

func qwen4DeltaProjectState(prediction, result, matrix, query, key []float32, decay float32) {
	if cpu.X86.HasAVX && len(prediction) == 128 && len(key) == 128 {
		qwen4DeltaProjectState128AVX(&prediction[0], &result[0], &matrix[0], &query[0], &key[0], decay)
		return
	}
	qwen4DeltaProjectStateScalar(prediction, result, matrix, query, key, decay)
}

func qwen4DeltaUpdateState(matrix, key, delta []float32, decay float32) {
	if cpu.X86.HasAVX && len(delta) == 128 && len(key) == 128 {
		qwen4DeltaUpdateState128AVX(&matrix[0], &key[0], &delta[0], decay)
		return
	}
	qwen4DeltaUpdateStateScalar(matrix, key, delta, decay)
}
