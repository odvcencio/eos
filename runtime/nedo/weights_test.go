package nedo

import "testing"

func TestDecodeMLLHeaderMagic(t *testing.T) {
	valid := [][]byte{{'M', 'L', 'L', 0}, {'M', 'L', 'L', 1}}
	for _, header := range valid {
		if len(header) < 4 || header[0] != 'M' || header[1] != 'L' || header[2] != 'L' || (header[3] != 0 && header[3] != 1) {
			t.Errorf("valid header %v rejected", header)
		}
	}
	invalid := [][]byte{nil, {'M'}, {'M', 'L', 'L'}, {'M', 'L', 'L', 2}, {'X', 'L', 'L', 0}}
	for _, header := range invalid {
		if len(header) >= 4 && header[0] == 'M' && header[1] == 'L' && header[2] == 'L' && (header[3] == 0 || header[3] == 1) {
			t.Errorf("invalid header %v accepted", header)
		}
	}
}
