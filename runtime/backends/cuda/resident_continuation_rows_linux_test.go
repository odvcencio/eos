//go:build linux && (amd64 || arm64)

package cuda

import "testing"

func TestResidentPrefillOutputLastRow(t *testing.T) {
	const base, words = uint64(4096), 4
	addr, width, err := residentPrefillOutput(base, words, 3, nil, residentOutputLast)
	if err != nil || addr != base || width != 0 {
		t.Fatalf("empty: addr=%d width=%d err=%v", addr, width, err)
	}
	addr, width, err = residentPrefillOutput(base, words, 3, make([]float32, 4), residentOutputLast)
	if err != nil || addr != base+32 || width != 4 {
		t.Fatalf("last row: addr=%d width=%d err=%v", addr, width, err)
	}
	for _, n := range []int{1, 3, 5, 12} { // 12 == tokens*streamWords: legacy strict
		if _, _, err := residentPrefillOutput(base, words, 3, make([]float32, n), residentOutputLast); err == nil {
			t.Fatalf("prefill/legacy continuation width %d accepted", n)
		}
	}
}

func TestResidentPrefillOutputAllRows(t *testing.T) {
	const base, words = uint64(4096), 4
	addr, width, err := residentPrefillOutput(base, words, 3, make([]float32, 12), residentOutputAllRows)
	if err != nil || addr != base || width != 12 {
		t.Fatalf("all rows: addr=%d width=%d err=%v", addr, width, err)
	}
	for _, n := range []int{0, 4, 11, 13} {
		if _, _, err := residentPrefillOutput(base, words, 3, make([]float32, n), residentOutputAllRows); err == nil {
			t.Fatalf("continuation rows width %d accepted", n)
		}
	}
	if _, _, err := residentPrefillOutput(base, words, 0, nil, residentOutputAllRows); err == nil {
		t.Fatal("tokens=0 accepted")
	}
	if _, _, err := residentPrefillOutput(base, 0, 1, nil, residentOutputLast); err == nil {
		t.Fatal("streamWords=0 accepted")
	}
}
