//go:build arm64

package eosruntime

//go:noescape
func recurrentMoEDeltaProjectState128NEON(prediction, result, matrix, query, key *float32, decay float32)

//go:noescape
func recurrentMoEDeltaUpdateState128NEON(matrix, key, delta *float32, decay float32)

func recurrentMoEDeltaProjectState(prediction, result, matrix, query, key []float32, decay float32) {
	if len(prediction) == 128 && len(result) == 128 && len(query) == 128 && len(key) == 128 && len(matrix) >= 128*128 {
		recurrentMoEDeltaProjectState128NEON(&prediction[0], &result[0], &matrix[0], &query[0], &key[0], decay)
		return
	}
	recurrentMoEDeltaProjectStateScalar(prediction, result, matrix, query, key, decay)
}
func recurrentMoEDeltaUpdateState(matrix, key, delta []float32, decay float32) {
	if len(delta) == 128 && len(key) == 128 && len(matrix) >= 128*128 {
		recurrentMoEDeltaUpdateState128NEON(&matrix[0], &key[0], &delta[0], decay)
		return
	}
	recurrentMoEDeltaUpdateStateScalar(matrix, key, delta, decay)
}
