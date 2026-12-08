//go:build !amd64

package eosruntime

func qwen4DeltaProjectState(prediction, result, matrix, query, key []float32, decay float32) {
	qwen4DeltaProjectStateScalar(prediction, result, matrix, query, key, decay)
}

func qwen4DeltaUpdateState(matrix, key, delta []float32, decay float32) {
	qwen4DeltaUpdateStateScalar(matrix, key, delta, decay)
}
