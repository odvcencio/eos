package cuda

import (
	"m31labs.dev/eos/runtime/nedo"
	"slices"
	"testing"
)

func TestNeDOInferenceMesh(t *testing.T) {
	cfg := nedo.DefaultConfig(96)
	for _, tc := range []struct {
		rows, cols []uint32
		ok         bool
	}{
		{nil, nil, false}, {[]uint32{0}, nil, false}, {[]uint32{0, 0}, nil, true},
		{[]uint32{0, 1, 1}, []uint32{1}, true}, {[]uint32{0, 1, 1}, []uint32{2}, false},
		{[]uint32{0, 2, 1}, []uint32{1}, false}, {[]uint32{1, 1}, []uint32{0}, false}, {[]uint32{0, 1}, nil, false},
	} {
		if err := checkNeDOMesh(cfg, tc.rows, tc.cols); (err == nil) != tc.ok {
			t.Errorf("%v %v: %v", tc.rows, tc.cols, err)
		}
	}
}

func TestNeDOIncidentOrder(t *testing.T) {
	got, err := nedoIncidentCSR(4, []uint32{1, 2, 1, 0, 2, 0, 2})
	want := []uint32{0, 2, 4, 7, 7, 3, 5, 0, 2, 1, 4, 6}
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("CSR: %v %v", got, err)
	}
	if _, err := nedoIncidentCSR(1, []uint32{1}); err == nil {
		t.Fatal("accepted vertex past end")
	}
}
