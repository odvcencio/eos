package omni

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

func cueBytes(angle float32, ids ...uint32) []byte {
	b := binary.LittleEndian.AppendUint32(nil, math.Float32bits(angle))
	for _, id := range ids {
		b = binary.LittleEndian.AppendUint32(b, id)
	}
	return b
}

func TestCueRotation(t *testing.T) {
	p := new(orderPool)
	if err := p.readCues(cueBytes(.875, 6, 5*8192+7)); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		ids   []int
		angle float64
	}{{nil, 0}, {[]int{5}, 0}, {[]int{5, 7}, .875}, {[]int{7, 5}, 0}, {[]int{5, 0, 7}, 0}, {[]int{6, 6, 6}, .875}, {append([]int{6}, make([]int, 43)...), .4375}} {
		x := [512]float64{9: 3, 265: 4}
		p.rotate(&x, tc.ids)
		s, c := math.Sincos(tc.angle)
		if math.Abs(x[9]-(3*c-4*s)) > 1e-12 || math.Abs(x[265]-(3*s+4*c)) > 1e-12 || math.Abs(math.Hypot(x[9], x[265])-5) > 1e-12 {
			t.Fatalf("unexpected rotation for %v", tc.ids)
		}
	}
	invalid := [][]byte{nil, make([]byte, 7), make([]byte, 12), cueBytes(.25), cueBytes(1.01, 7), cueBytes(float32(math.NaN()), 8), cueBytes(.1, 8, 7), cueBytes(.5, 7, 7), cueBytes(.5, 0), cueBytes(.5, 1*8192+7), cueBytes(.5, 6*8192+2), cueBytes(.3, 1<<26), make([]byte, 4+65*4)}
	for i, b := range invalid {
		if new(orderPool).readCues(b) == nil {
			t.Errorf("accepted bad cue record %d", i)
		}
	}
}

func TestCueArchive(t *testing.T) {
	with, err := Decode(focusArchive(t, func(p map[string][]byte, _ *metadata) {
		p["pool.bin"] = append(p["pool.bin"], cueBytes(.75, 5*8192+6)...)
	}))
	if err != nil {
		t.Fatal(err)
	}
	without, err := Decode(focusArchive(t, nil))
	if err != nil {
		t.Fatal(err)
	}
	if with.Pooling() != "focus_rotation" || slices.Equal(with.Embed("a b"), without.Embed("a b")) || !slices.Equal(with.Embed("b a"), without.Embed("b a")) {
		t.Fatal("unexpected rotation activation")
	}
}
