package backend

import "testing"

func TestQwen4KVFormatParsingAndHeadBytes(t *testing.T) {
	cases := []struct {
		in        string
		want      Qwen4KVFormat
		headBytes int
	}{
		{"", Qwen4KVFP32, 1024},
		{"fp32", Qwen4KVFP32, 1024},
		{"f32", Qwen4KVFP32, 1024},
		{"fp16", Qwen4KVFP16, 512},
		{"f16", Qwen4KVFP16, 512},
		{"q8", Qwen4KVQ8, 264},
		{"int8", Qwen4KVQ8, 264},
		{"q4", Qwen4KVQ4, 144},
		{"int4", Qwen4KVQ4, 144},
	}
	for _, tc := range cases {
		got, err := ParseQwen4KVFormat(tc.in)
		if err != nil {
			t.Fatalf("ParseQwen4KVFormat(%q): %v", tc.in, err)
		}
		if got != tc.want {
			t.Fatalf("ParseQwen4KVFormat(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if b := got.HeadBytes(256); b != tc.headBytes {
			t.Fatalf("%q.HeadBytes(256) = %d, want %d", got, b, tc.headBytes)
		}
	}
	if _, err := ParseQwen4KVFormat("q2"); err == nil {
		t.Fatalf("expected error for unsupported KV format q2")
	}
}
