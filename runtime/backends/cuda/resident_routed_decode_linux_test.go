//go:build linux && (amd64 || arm64)

package cuda

import (
	"math"
	"os"
	"testing"
	"unsafe"
)

func TestRecurrentMoECUDADeviceRouteSelection(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const experts, top, threads = 11, 8, 16
	r, err := newRoutedWorkspace(0, 128, 128, top, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	var kernel uintptr
	var input, status uint64
	if err := r.withContext(func() error {
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_route_decode", &kernel}); err != nil {
			return err
		}
		return r.allocatePrefillBuffers(prefillBuffer{&input, experts}, prefillBuffer{&status, 1})
	}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name      string
		normalize int32
		bad       bool
	}{{"top-k", 1, false}, {"whole-distribution", 0, false}, {"non-finite-unselected-score", 1, true}} {
		t.Run(tc.name, func(t *testing.T) {
			scores := []float32{3, -1, 4, 2, 5, 3, 2, 3, 5, 2, -5}
			if tc.bad {
				scores[len(scores)-1] = float32(math.Inf(-1))
			}
			winner := []int{0, 2, 3, 4, 5, 6, 7, 8}
			ranked := []int{4, 8, 2, 0, 5, 7, 3, 6, 9, 1, 10}
			if tc.normalize != 0 {
				ranked = ranked[:top]
			}
			state := []float32{math.Float32frombits(decodeRouterOK)}
			var routes [2 * top]uint32
			if err := r.withContext(func() error {
				if err := r.uploadPrefillVectors(prefillVector{&input, scores}, prefillVector{&status, state}); err != nil {
					return err
				}
				ids := r.coef + top*4
				n, k, layer := int32(experts), int32(top), int32(2)
				if err := r.gpuLaunchShared(kernel, 1, 1, threads, 8*threads, unsafe.Pointer(&input), unsafe.Pointer(&r.coef),
					unsafe.Pointer(&ids), unsafe.Pointer(&status), unsafe.Pointer(&n), unsafe.Pointer(&k),
					unsafe.Pointer(&tc.normalize), unsafe.Pointer(&layer)); err != nil {
					return err
				}
				if err := r.readPrefillVectors(prefillVector{&status, state}); err != nil {
					return err
				}
				return routedCUDAError("read test routes", r.d.download(unsafe.Pointer(&routes[0]), r.coef, uintptr(len(routes)*4)))
			}); err != nil {
				t.Fatal(err)
			}
			wantStatus := uint32(decodeRouterOK)
			if tc.bad {
				wantStatus = 2*experts + experts - 1
			}
			if status := math.Float32bits(state[0]); status != wantStatus {
				t.Fatalf("router status %d, want %d", status, wantStatus)
			}
			var total float64
			for _, id := range ranked {
				total += math.Exp(float64(scores[id]) - 5)
			}
			for slot, id := range winner {
				weight := float32(math.Exp(float64(scores[id])-5) / total)
				if routes[top+slot] != uint32(id) || routes[slot] != math.Float32bits(weight) {
					t.Fatalf("route %d = (%d, %g), want (%d, %g)", slot, routes[top+slot], math.Float32frombits(routes[slot]), id, weight)
				}
			}
		})
	}
}

func TestRecurrentMoECUDAWarpRouteSelectionMatchesSort(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	const experts, top = 256, 8
	r, err := newRoutedWorkspace(0, 128, 128, top, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	var generic, warp uintptr
	var input, status uint64
	if err := r.withContext(func() error {
		if err := r.loadPrefillKernels(prefillKernel{"eos_rmoe_route_decode", &generic},
			prefillKernel{"eos_rmoe_route_top8", &warp}); err != nil {
			return err
		}
		return r.allocatePrefillBuffers(prefillBuffer{&input, experts}, prefillBuffer{&status, 1})
	}); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		score func(int) float32
	}{
		{"distributed", func(i int) float32 { return float32(((i*73)^(i>>1))%43-21) * 0.125 }},
		{"ties", func(int) float32 { return 3 }},
		{"one-list", func(i int) float32 { return float32(i / 32) }},
		{"invalid", func(i int) float32 {
			if i == 171 || i == 8 {
				return float32(math.NaN())
			}
			return float32(i) * 0.01
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var scores [experts]float32
			for i := range scores {
				scores[i] = tc.score(i)
			}
			var routes [2][2 * top]uint32
			var statuses [2]uint32
			if err := r.withContext(func() error {
				if err := r.uploadPrefillVectors(prefillVector{&input, scores[:]}); err != nil {
					return err
				}
				ids := r.coef + top*4
				n, k, norm, layer := int32(experts), int32(top), int32(1), int32(2)
				for i, kernel := range [2]uintptr{generic, warp} {
					initial := []float32{math.Float32frombits(decodeRouterOK)}
					if err := r.uploadPrefillVectors(prefillVector{&status, initial}); err != nil {
						return err
					}
					if err := r.gpuLaunchShared(kernel, 1, 1, experts, (1-i)*8*experts,
						unsafe.Pointer(&input), unsafe.Pointer(&r.coef), unsafe.Pointer(&ids), unsafe.Pointer(&status),
						unsafe.Pointer(&n), unsafe.Pointer(&k), unsafe.Pointer(&norm), unsafe.Pointer(&layer)); err != nil {
						return err
					}
					if err := r.readPrefillVectors(prefillVector{&status, initial}); err != nil {
						return err
					}
					statuses[i] = math.Float32bits(initial[0])
					if err := routedCUDAError("read test routes", r.d.download(unsafe.Pointer(&routes[i][0]), r.coef, 4*2*top)); err != nil {
						return err
					}
				}
				return nil
			}); err != nil {
				t.Fatal(err)
			}
			if routes[0] != routes[1] || statuses[0] != statuses[1] {
				t.Fatalf("warp routes %v (status %d) differ from sort %v (status %d)", routes[1], statuses[1], routes[0], statuses[0])
			}
		})
	}
}

func TestKudaTop8Dispatch(t *testing.T) {
	for _, tc := range []struct {
		name         string
		experts, top int
		normalize    int32
		kernel, want uintptr
		fail         bool
	}{
		{"normalized", 256, 8, 1, 3, 3, false},
		{"disabled", 256, 8, 1, 0, 2, false},
		{"whole-distribution", 256, 8, 0, 3, 1, false},
		{"fewer-experts", 128, 8, 1, 3, 1, false},
		{"fewer-routes", 256, 4, 1, 3, 1, false},
		{"launch-failure", 256, 8, 1, 3, 3, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &RoutedQ4{topK: tc.top}
			m := &ResidentExperts{r: r, numExperts: tc.experts, routedDecode: &residentRoutedDecode{
				selectRoutes: 1, selectTop8: 2, kudaTop8: tc.kernel,
			}}
			calls := 0
			r.d.launch = func(fn uintptr, gx, gy, gz, bx, by, bz, shared uint32, stream uintptr, args, extra unsafe.Pointer) int32 {
				calls++
				if fn != tc.want || gx != 13 || gy != 1 || gz != 1 || bx != uint32(tc.experts) || by != 1 || bz != 1 {
					t.Fatalf("unexpected kernel %d grid (%d,%d,%d) block (%d,%d,%d)", fn, gx, gy, gz, bx, by, bz)
				}
				if fn == 3 {
					p := unsafe.Slice((*unsafe.Pointer)(args), 5)
					if shared != 0 || *(*uint32)(p[4]) != 39 {
						t.Fatal("unexpected Kuda shared memory or layer")
					}
				}
				if tc.fail {
					return 1
				}
				return 0
			}
			err := m.enqueueRouteSelection(39, 13, tc.normalize, 1, 2, 3, 4)
			var want uint64
			if tc.want == 3 && !tc.fail {
				want = 13
			}
			if calls != 1 || (err != nil) != tc.fail || r.stats.KudaTop8Tokens != want {
				t.Fatalf("launches=%d error=%v Kuda tokens=%d, want %d", calls, err, r.stats.KudaTop8Tokens, want)
			}
		})
	}
}

func TestKudaTop8CUDA(t *testing.T) {
	if os.Getenv("EOS_TEST_RECURRENT_MOE_CUDA") != "1" {
		t.Skip("set EOS_TEST_RECURRENT_MOE_CUDA=1 on a CUDA device")
	}
	t.Setenv("EOS_KUDA", "all")
	const experts, top, tokens, layer = 256, 8, 64, 39
	r, err := newRoutedWorkspace(0, 128, 128, top, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = r.Close() })
	if r.smMajor*10+r.smMinor < 75 {
		t.Skip("requires SM75")
	}
	m := &ResidentExperts{r: r, paged: &pagedQ4{}, numExperts: experts, residual: &residentResidualMix{streams: 1}}
	var input, output uint64
	if err := r.withContext(func() error {
		if err := m.newRoutedDecode(nil, false); err != nil {
			return err
		}
		return r.allocatePrefillBuffers(prefillBuffer{&input, tokens * experts}, prefillBuffer{&output, 2*tokens*top + 1})
	}); err != nil {
		t.Fatal(err)
	}
	q := m.routedDecode
	kernel := q.kudaTop8
	if kernel == 0 {
		t.Fatal("Kuda top-eight selector unavailable")
	}
	scores := kudaValues(tokens*experts, 39)
	clear(scores[:experts]) // Equal scores must select the eight smallest IDs.
	for i := range experts {
		scores[experts+i] = float32(i / 32) // All winners in the same warp.
		scores[2*experts+i] = -float32(i * 15)
	}
	scores[3*experts+116] = float32(math.NaN())
	scores[4*experts+9] = float32(math.Inf(1))
	scores[5*experts+82] = float32(math.Inf(-1))
	for _, n := range []int{1, 3, tokens} {
		words := 2 * n * top
		ids := output + uint64(4*n*top)
		status := output + uint64(4*words)
		var rows [2][]uint32
		for i, fn := range []uintptr{0, kernel} {
			q.kudaTop8 = fn
			rows[i] = make([]uint32, words+1)
			// Overwrite both buffers so missed writes cannot reuse the CUDA result.
			poison := make([]float32, words+1)
			for j := range poison {
				poison[j] = math.Float32frombits(decodeRouterOK)
			}
			if err := r.withContext(func() error {
				if err := r.uploadPrefillVectors(prefillVector{&input, scores}, prefillVector{&output, poison}); err != nil {
					return err
				}
				if err := m.enqueueRouteSelection(layer, n, 1, input, output, ids, status); err != nil {
					return err
				}
				return routedCUDAError("read top-eight routes", r.d.download(unsafe.Pointer(&rows[i][0]), output, uintptr(len(rows[i])*4)))
			}); err != nil {
				t.Fatal(err)
			}
		}
		for j, want := range rows[0] {
			if got := rows[1][j]; got != want {
				t.Fatalf("tokens=%d word=%d Kuda=%#x CUDA=%#x", n, j, got, want)
			}
		}
		wantStatus := uint32(decodeRouterOK)
		if n == tokens {
			wantStatus = layer*experts + 9
		}
		if rows[1][words] != wantStatus {
			t.Fatalf("status=%d, want %d", rows[1][words], wantStatus)
		}
	}
	if r.stats.KudaTop8Tokens != 1+3+tokens {
		t.Fatalf("counted %d Kuda top-eight tokens", r.stats.KudaTop8Tokens)
	}
}
