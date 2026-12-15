package backend

import "testing"

func TestRecurrentMoEKVFormatParsingAndHeadBytes(t *testing.T) {
	cases := []struct {
		in        string
		want      RecurrentMoEKVFormat
		headBytes int
	}{
		{"", RecurrentMoEKVFP32, 1024},
		{"fp32", RecurrentMoEKVFP32, 1024},
		{"f32", RecurrentMoEKVFP32, 1024},
		{"fp16", RecurrentMoEKVFP16, 512},
		{"f16", RecurrentMoEKVFP16, 512},
		{"q8", RecurrentMoEKVQ8, 264},
		{"int8", RecurrentMoEKVQ8, 264},
		{"q4", RecurrentMoEKVQ4, 144},
		{"int4", RecurrentMoEKVQ4, 144},
	}
	for _, tc := range cases {
		got, err := ParseRecurrentMoEKVFormat(tc.in)
		if err != nil {
			t.Fatalf("ParseRecurrentMoEKVFormat(%q): %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("ParseRecurrentMoEKVFormat(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if b := got.HeadBytes(256); b != tc.headBytes {
			t.Fatalf("%q.HeadBytes(256) = %d, want %d", got, b, tc.headBytes)
		}
	}
	if _, err := ParseRecurrentMoEKVFormat("q2"); err == nil {
		t.Fatalf("expected error for unsupported KV format q2")
	}
}
