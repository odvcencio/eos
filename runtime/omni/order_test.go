package omni

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

func syntheticOrder(t *testing.T, mix float32) (*Model, []byte) {
	t.Helper()
	model := &Model{width: 512, bits: 1, vocab: map[string]int{"a": 5, "##s": 6, "b": 7}, scales: make([]float32, 8192), packed: make([]byte, 8192*64)}
	for i := 5; i < len(model.scales); i++ {
		model.scales[i] = float32(i%5+1) / 16
	}
	for i := range model.packed {
		model.packed[i] = byte((i*97 + i/19) ^ ((i + 251) >> 2))
	}
	raw := make([]byte, 36)
	for i, x := range []float32{.25, .5, 64, 48, .1, .125, .375, .2, mix} {
		binary.LittleEndian.PutUint32(raw[4*i:], math.Float32bits(x))
	}
	if mix > 0 {
		raw = append(raw, make([]byte, 226)...)
		// One active path from the position input, one from continuation.
		for i, h := range map[int]uint16{0: 0x3c00, 18: 0xbc00, 104: 0x3c00, 105: 0x3800} {
			binary.LittleEndian.PutUint16(raw[36+2*i:], h)
		}
	}
	var err error
	if model.order, err = readOrder(raw, model, nil); err != nil {
		t.Fatal(err)
	}
	return model, raw
}

// Scalar definition uses indexing over individual unpacked bits. Cross-word
// shifts, rotations, stale history and block boundaries are all observable.
func TestOrderedPooling(t *testing.T) {
	for _, mix := range []float32{0, .5} {
		model, _ := syntheticOrder(t, mix)
		ids := []int{5, 7, 5, 6, 7, 7, 1, 7, 5, 6, 6, 7}
		get := func(i, d int) float64 {
			j := (512 + d) % 512
			if model.packed[ids[i]*64+j/8]&(1<<(j%8)) != 0 {
				return 1
			}
			return -1
		}
		n := float64(len(ids))
		attenuation := 1 / (1 + n*n/(48*48))
		norm := 0.
		var want [512]float64
		for d := range want {
			for i, id := range ids {
				s := float64(model.scales[id])
				z := 1 - 2*float64(i)/(n-1)
				count := 0
				for _, v := range ids {
					if v == id {
						count++
					}
				}
				w := s * (1 + .5*(1/math.Sqrt(float64(count))-1)/(1+n*n/(64*64)) + .25*z*(n-8)/24)
				h := math.Tanh(z)
				if id == 6 {
					h -= .5 * math.Tanh(1)
				}
				w *= 1 + .75*float64(mix)*math.Tanh(h)
				want[d] += w * get(i, d)
				rot := get(i, d+256)
				if d < 256 {
					rot = -rot
				}
				want[d] += attenuation * s * (.1*z*rot + math.Copysign(.2, z)*get(i, d-97))
				for r, c := range []float64{.125, .375} {
					j := i - r - 1
					if j >= 0 {
						want[d] += attenuation * c * math.Sqrt(s*float64(model.scales[ids[j]])) * get(j, d-113) * get(i, d)
					}
				}
			}
			norm += want[d] * want[d]
		}
		got := model.ordered(ids)
		for k, x := range got {
			if math.Abs(float64(x)-want[k]/math.Sqrt(norm)) > 1e-7 {
				t.Fatalf("mix %v coordinate %d = %v, want %v", mix, k, x, want[k]/math.Sqrt(norm))
			}
		}
		items, err := model.EmbedBatch([]string{"a b", "b a", "", "as b", "a b", "unknown"})
		if err != nil || slices.Equal(items[0], items[1]) || !slices.Equal(items[0], items[4]) || !slices.Equal(items[2], make([]float32, 512)) || !slices.Equal(items[2], items[5]) {
			t.Fatalf("sequence or batch boundary failure with mix %g", mix)
		}
		if agreement(&signRow{}, &signRow{}) != 4 || agreement(&signRow{^uint64(0)}, &signRow{}) != 3 {
			t.Fatal("packed agreement")
		}
	}
}

func TestRejectMalformedPooling(t *testing.T) {
	model, raw := syntheticOrder(t, .5)
	for _, i := range []int{0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 260} {
		data := slices.Clone(raw)
		if i < 36 {
			binary.LittleEndian.PutUint32(data[i:], 0x7fc00000)
		} else {
			binary.LittleEndian.PutUint16(data[i:], 0xfc00)
		}
		if _, err := readOrder(data, model, nil); err == nil {
			t.Errorf("accepted non-finite value at %d", i)
		}
	}
	for _, data := range [][]byte{nil, raw[:36], raw[:35], raw[:261], append(slices.Clone(raw), 0), make([]byte, 36)} {
		if _, err := readOrder(data, model, nil); err == nil {
			t.Errorf("accepted malformed record with %d bytes", len(data))
		}
	}
	model.scales[0] = .01
	if _, err := readOrder(raw, model, nil); err == nil {
		t.Fatal("accepted nonzero pad scale")
	}
}
