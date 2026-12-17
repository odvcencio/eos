//go:build !amd64 && !arm64

package eosruntime

func recurrentMoEDeltaProjectState(prediction, result, matrix, query, key []float32, decay float32) {
	recurrentMoEDeltaProjectStateScalar(prediction, result, matrix, query, key, decay)
}

func recurrentMoEDeltaUpdateState(matrix, key, delta []float32, decay float32) {
	recurrentMoEDeltaUpdateStateScalar(matrix, key, delta, decay)
}
