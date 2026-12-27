package eosruntime

import (
	"errors"
	"m31labs.dev/eos/runtime/backend"
	"reflect"
	"testing"
)

type recordingAdamW struct {
	backend.LoopedMoETrainAccelerator
	limit int
	calls []int
	err   error
}

func (a *recordingAdamW) AdamWPackLimit() int { return a.limit }
func (a *recordingAdamW) AdamWUpdatePacked(s []float32, lr, b1, b2, eps, wd float32, step int) error {
	n := len(s) / 4
	if n > a.limit || n == 0 || len(s) != 4*n || b1 != 0.9 || b2 != 0.999 || eps != 1e-8 {
		return errors.New("invalid packed update")
	}
	a.calls = append(a.calls, n)
	if a.err != nil {
		return a.err
	}
	return moeAdamWUpdate(nil, s[:n], s[3*n:], s[n:2*n], s[2*n:3*n], lr, wd, step)
}
func (a *recordingAdamW) AdamWUpdate(p, g, m, v []float32, lr, b1, b2, eps, wd float32, step int) error {
	a.calls = append(a.calls, -len(p))
	return moeAdamWUpdate(nil, p, g, m, v, lr, wd, step)
}

func testAdamWParams() []*loraParam {
	seed := 0
	values := func(n int) []float32 {
		if n == 0 {
			return nil
		}
		out := make([]float32, n)
		for i := range out {
			seed++
			out[i] = float32(seed) / 127
		}
		return out
	}
	var out []*loraParam
	for _, s := range [][3]int{{3, 2, 0}, {0, 0, 3}, {2, 9, 0}, {3, 4, 0}} {
		a, b, c := s[0], s[1], s[2]
		out = append(out, &loraParam{
			proj: backend.MoELoRAProjection{AF32: values(a), BF32: values(b), BiasDelta: values(c)},
			dA:   values(a), mA: values(a), vA: values(a), dB: values(b), mB: values(b), vB: values(b),
			dBias: values(c), mBias: values(c), vBias: values(c),
		})
	}
	return out
}

func TestMoEAdamWGroups(t *testing.T) {
	for _, tc := range []struct {
		limit     int
		wantCalls []int
	}{{0, []int{-3, -2, -3, -2, -9, -3, -4}}, {8, []int{8, 2, -9, 7}}, {26, []int{26}}} {
		a := &recordingAdamW{limit: tc.limit}
		got, want := testAdamWParams(), testAdamWParams()
		opt := prepareMoEAdamW(got, a)
		if !reflect.DeepEqual(got, want) {
			t.Fatal("packing changed initial state")
		}
		for step := 7; step < 10; step++ {
			for i, p := range want {
				for _, v := range []*loraParam{p, got[i]} {
					for _, grad := range [][]float32{v.dA, v.dB, v.dBias} {
						if cap(grad) != len(grad) {
							t.Fatal("gradient can grow into another tensor")
						}
						for j := range grad {
							grad[j] += float32(i + j - step)
						}
					}
				}
				for _, s := range [][4][]float32{{p.proj.AF32, p.dA, p.mA, p.vA}, {p.proj.BF32, p.dB, p.mB, p.vB}, {p.proj.BiasDelta, p.dBias, p.mBias, p.vBias}} {
					if err := moeAdamWUpdate(nil, s[0], s[1], s[2], s[3], 0.01, 0.03, step); err != nil {
						t.Fatal(err)
					}
				}
			}
			a.calls = nil
			if err := opt.update(0.01, 0.03, step); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(a.calls, tc.wantCalls) || !reflect.DeepEqual(got, want) {
				t.Fatalf("limit %d step %d calls %v, want %v, equal state %v", tc.limit, step, a.calls, tc.wantCalls, reflect.DeepEqual(got, want))
			}
		}
	}
}
func TestMoEAdamWPackFailure(t *testing.T) {
	acc := &recordingAdamW{limit: 8, err: errors.New("transfer failed")}
	p := testAdamWParams()
	p[1].mBias = nil
	p[1].vBias = p[1].vBias[:1]
	opt := prepareMoEAdamW(p, acc)
	if len(p[1].mBias) != 3 || len(p[1].vBias) != 3 || p[1].vBias[0] == 0 || p[1].vBias[1] != 0 {
		t.Fatal("bias state resize lost data")
	}
	if err := opt.update(0.001, 0.1, 1); !errors.Is(err, acc.err) || len(acc.calls) != 1 {
		t.Fatalf("err=%v calls=%v", err, acc.calls)
	}
}
