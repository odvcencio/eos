package eosruntime

func recurrentMoEDeltaProjectStateScalar(prediction, result, matrix, query, key []float32, decay float32) {
	width := len(prediction)
	for i, k := range key {
		q := query[i]
		row := matrix[i*width : (i+1)*width]
		for j, old := range row {
			decayed := old * decay
			prediction[j] += k * decayed
			result[j] += q * decayed
		}
	}
}

func recurrentMoEDeltaUpdateStateScalar(matrix, key, delta []float32, decay float32) {
	width := len(delta)
	for i, k := range key {
		row := matrix[i*width : (i+1)*width]
		for j, old := range row {
			row[j] = old*decay + k*delta[j]
		}
	}
}
