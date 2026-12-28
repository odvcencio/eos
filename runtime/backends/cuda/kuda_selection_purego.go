//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"math"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

//go:embed kuda_selection.ptx.gz
var kudaSelectionPTX []byte

// Verification is optional. Regular decoding with EOS_KUDA=1 skips the
// module load and scratch allocation for these kernels.
type kudaSelection struct {
	module, rows, parts, finish uintptr
}

// Resolve all three functions before capturing a graph or changing state.
// Callers hold r.mu with the workspace context current.
func (r *RoutedQ4) loadKudaSelection() error {
	if !r.kuda.enabled || r.selection.module != 0 {
		return nil
	}
	var k kudaSelection
	if err := routedCUDAError("load Kuda selection PTX", loadPTXGZ(r.d.load, &k.module, kudaSelectionPTX)); err != nil {
		return err
	}
	for _, entry := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_argmax_rows", &k.rows},
		{"eos_argmax_rows_parts", &k.parts},
		{"eos_argmax_rows_finish", &k.finish},
	} {
		if err := routedCUDAError(entry.name, r.d.function(entry.fn, k.module, entry.name)); err != nil {
			return errors.Join(err, routedCUDAError("unload partial Kuda selection module", r.d.unload(k.module)))
		}
	}
	r.selection = k
	return nil
}

const kudaArgmaxParts = 64

// Narrow verifier rows benefit from saving the second launch. Greedy
// decoding can also run inside a graph, where a second launch costs less.
func splitKudaArgmax(rows, cols int) bool {
	if rows == 1 {
		return cols > 1024
	}
	return cols > 16384
}

// The split kernels share two arrays of rows * kudaArgmaxParts words.
// The verifier and the one-token head each own their scratch.
func (r *RoutedQ4) launchKudaArgmax(logits, out, values, ids uint64, rows, cols int) error {
	k := r.selection
	if rows < 1 || rows > backend.MaxLoopedVerifyTokens || cols < 1 || cols > math.MaxInt32 || logits == 0 || out == 0 || k.module == 0 {
		return errors.New("invalid Kuda argmax buffers or dimensions")
	}
	n, m := uint32(rows), uint32(cols)
	if !splitKudaArgmax(rows, cols) {
		if err := r.gpuLaunch(k.rows, rows, 1, 256, unsafe.Pointer(&logits), unsafe.Pointer(&out), unsafe.Pointer(&n), unsafe.Pointer(&m)); err != nil {
			return err
		}
	} else {
		if values == 0 || ids == 0 {
			return errors.New("Kuda split argmax needs value and index scratch")
		}
		parts := uint32(kudaArgmaxParts)
		if err := r.gpuLaunch(k.parts, rows, kudaArgmaxParts, 256, unsafe.Pointer(&logits), unsafe.Pointer(&values), unsafe.Pointer(&ids),
			unsafe.Pointer(&n), unsafe.Pointer(&m), unsafe.Pointer(&parts)); err != nil {
			return err
		}
		if err := r.gpuLaunch(k.finish, rows, 1, 256, unsafe.Pointer(&values), unsafe.Pointer(&ids), unsafe.Pointer(&out),
			unsafe.Pointer(&n), unsafe.Pointer(&parts)); err != nil {
			return err
		}
	}
	if rows > 1 {
		r.stats.KudaVerifyArgmax = true
	} else {
		r.stats.KudaArgmax = true
	}
	return nil
}
