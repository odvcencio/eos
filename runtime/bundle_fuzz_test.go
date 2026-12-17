package eosruntime

import (
	"os"
	"path/filepath"
	"testing"
)

func FuzzBundleIngress(f *testing.F) {
	f.Add([]byte(""))
	f.Add([]byte("{}"))
	f.Add([]byte(`{"schema":"eos.bundle.v1"}`))
	f.Fuzz(func(t *testing.T, data []byte) {
		dir := t.TempDir()
		manifest := filepath.Join(dir, ConsumerBundleManifestName)
		if err := os.WriteFile(manifest, data, 0o600); err != nil {
			t.Fatal(err)
		}
		_, _ = LoadConsumerBundle(dir)
		_, _ = VerifyConsumerBundle(dir)
	})
}

func TestBundleIngressRejectsTraversalAndBadDigest(t *testing.T) {
	tests := []struct{ name, manifest string }{
		{"traversal", `{"schema":"eos.bundle.v1","base_model_rel_path":"../escape"}`},
		{"unsupported schema", `{"schema":"eos.bundle.v0"}`},
		{"malformed JSON", `{"schema":`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, ConsumerBundleManifestName), []byte(tc.manifest), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := LoadConsumerBundle(dir); err == nil {
				t.Fatal("LoadConsumerBundle accepted invalid manifest")
			}
			if _, err := VerifyConsumerBundle(dir); err == nil {
				t.Fatal("VerifyConsumerBundle accepted invalid manifest")
			}
		})
	}

	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "model.bin"), []byte("tampered"), 0o600); err != nil {
		t.Fatal(err)
	}
	manifest := `{"schema":"eos.bundle.v1","base_model_rel_path":"model.bin","files":[{"role":"base_lm","rel_path":"model.bin","bytes":8,"sha256":"0000000000000000000000000000000000000000000000000000000000000000"}]}`
	if err := os.WriteFile(filepath.Join(dir, ConsumerBundleManifestName), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadConsumerBundle(dir); err != nil {
		t.Fatalf("LoadConsumerBundle unexpectedly rejected structurally valid manifest: %v", err)
	}
	if _, err := VerifyConsumerBundle(dir); err == nil {
		t.Fatal("VerifyConsumerBundle accepted tampered digest")
	}
}
