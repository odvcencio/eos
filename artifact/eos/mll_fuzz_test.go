package eos

import "testing"

func FuzzDecodeMLL(f *testing.F) {
	f.Add([]byte(""))
	f.Add([]byte("MLL"))
	f.Add([]byte("not an MLL file"))
	f.Fuzz(func(t *testing.T, data []byte) { _, _ = DecodeMLL(data) })
}

func TestDecodeMLLRejectsMalformedInputs(t *testing.T) {
	for _, b := range [][]byte{nil, []byte("bad"), []byte(`{"artifact":`), []byte("MLL\x00")} {
		if _, err := DecodeMLL(b); err == nil {
			t.Errorf("DecodeMLL accepted malformed input %q", b)
		}
	}
}

func TestDecodeMLLMetadataRejectsInvalidFields(t *testing.T) {
	valid := `{"version":"manta/mll/v0alpha1","module_name":"test","module_version":"1","artifact":{}}`
	cases := []struct {
		name string
		data string
	}{
		{"invalid JSON", `{"version":`},
		{"missing module name", `{"version":"manta/mll/v0alpha1","module_version":"1","artifact":{}}`},
		{"missing module version", `{"version":"manta/mll/v0alpha1","module_name":"test","artifact":{}}`},
		{"invalid artifact JSON", `{"version":"manta/mll/v0alpha1","module_name":"test","module_version":"1","artifact":`},
		{"NaN scale", `{"version":"manta/mll/v0alpha1","module_name":"test","module_version":"1","artifact":{},"tensor_scales":{"w":NaN}}`},
		{"infinite scale", `{"version":"manta/mll/v0alpha1","module_name":"test","module_version":"1","artifact":{},"tensor_scales":{"w":Infinity}}`},
		{"negative scale", `{"version":"manta/mll/v0alpha1","module_name":"test","module_version":"1","artifact":{},"tensor_scales":{"w":-1}}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := DecodeMLLMetadata([]byte(tc.data)); err == nil {
				t.Fatal("accepted invalid metadata")
			}
			if _, err := DecodeMLL(append([]byte("not MLL: "), []byte(tc.data)...)); err == nil {
				t.Fatal("accepted malformed container")
			}
		})
	}
	if _, err := DecodeMLLMetadata([]byte(valid)); err != nil {
		t.Fatalf("valid metadata rejected: %v", err)
	}
}
