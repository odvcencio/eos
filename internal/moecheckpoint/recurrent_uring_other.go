//go:build !linux || (!amd64 && !arm64)

package moecheckpoint

import (
	"sync"

	eos "m31labs.dev/eos/runtime"
)

// ReadLocalBatch reads multiple prepared leading-axis tensor rows concurrently.
func (s *RecurrentSource) ReadLocalBatch(rows []eos.RecurrentMoETensorRow) ([]eos.SafeTensorData, error) {
	if len(rows) == 0 {
		return nil, nil
	}
	out := make([]eos.SafeTensorData, len(rows))
	const maxWorkers = 16
	workers := min(maxWorkers, len(rows))
	var failures [maxWorkers]error
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			for i := w; i < len(rows); i += workers {
				idx := rows[i].Index
				data, err := s.ReadLocal(rows[i].Tensor, &idx)
				if err != nil {
					failures[w] = err
					return
				}
				out[i] = data
			}
		})
	}
	wg.Wait()
	for _, err := range failures {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}
