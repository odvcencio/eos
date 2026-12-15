//go:build amd64

package eosruntime

import "golang.org/x/sys/cpu"

//go:noescape
func recurrentMoEDeltaProjectState128AVX(prediction, result, matrix, query, key *float32, decay float32)

//go:noescape
func recurrentMoEDeltaUpdateState128AVX(matrix, key, delta *float32, decay float32)

func recurrentMoEDeltaProjectState(prediction, result, matrix, query, key []float32, decay float32) {
	if cpu.X86.HasAVX && len(prediction) == 128 && len(key) == 128 {
		recurrentMoEDeltaProjectState128AVX(&prediction[0], &result[0], &matrix[0], &query[0], &key[0], decay)
		return
	}
	recurrentMoEDeltaProjectStateScalar(prediction, result, matrix, query, key, decay)
}

func recurrentMoEDeltaUpdateState(matrix, key, delta []float32, decay float32) {
	if cpu.X86.HasAVX && len(delta) == 128 && len(key) == 128 {
		recurrentMoEDeltaUpdateState128AVX(&matrix[0], &key[0], &delta[0], decay)
		return
	}
	recurrentMoEDeltaUpdateStateScalar(matrix, key, delta, decay)
}
