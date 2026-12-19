package eosruntime

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBundleHardeningRejectsEscapingMemberSymlink(t *testing.T) {
	bundleDir := t.TempDir()
	outsideDir := t.TempDir()
	outsideMember := filepath.Join(outsideDir, "model.mll")
	if err := os.WriteFile(outsideMember, []byte("outside"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsideMember, filepath.Join(bundleDir, "model-link")); err != nil {
		t.Skipf("symlinks are unsupported: %v", err)
	}
	manifest := `{"schema":"eos.bundle.v1","base_model_rel_path":"model-link"}`
	if err := os.WriteFile(filepath.Join(bundleDir, ConsumerBundleManifestName), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}

	if _, err := LoadConsumerBundle(bundleDir); err == nil || !strings.Contains(err.Error(), "escapes bundle root") {
		t.Fatalf("LoadConsumerBundle error = %v, want bundle-root escape rejection", err)
	}
}

func TestBundleHardeningAcceptsInternalMemberSymlink(t *testing.T) {
	bundleDir := t.TempDir()
	memberDir := filepath.Join(bundleDir, "model")
	if err := os.MkdirAll(memberDir, 0o755); err != nil {
		t.Fatal(err)
	}
	member := filepath.Join(memberDir, "base.mll")
	if err := os.WriteFile(member, []byte("inside"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(bundleDir, "model-link")
	if err := os.Symlink(filepath.Join("model", "base.mll"), link); err != nil {
		t.Skipf("symlinks are unsupported: %v", err)
	}
	manifest := `{"schema":"eos.bundle.v1","base_model_rel_path":"model-link"}`
	if err := os.WriteFile(filepath.Join(bundleDir, ConsumerBundleManifestName), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}

	loaded, err := LoadConsumerBundle(bundleDir)
	if err != nil {
		t.Fatalf("LoadConsumerBundle rejected an internal symlink: %v", err)
	}
	got, err := os.ReadFile(loaded.BaseModelPath)
	if err != nil {
		t.Fatalf("read resolved member: %v", err)
	}
	if string(got) != "inside" {
		t.Fatalf("resolved member contents = %q, want %q", got, "inside")
	}
}

func TestBundleHardeningRejectsOversizedManifest(t *testing.T) {
	bundleDir := t.TempDir()
	manifestPath := filepath.Join(bundleDir, ConsumerBundleManifestName)
	manifest, err := os.Create(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.Truncate((16 << 20) + 1); err != nil {
		_ = manifest.Close()
		t.Fatal(err)
	}
	if err := manifest.Close(); err != nil {
		t.Fatal(err)
	}

	if _, err := LoadConsumerBundle(bundleDir); err == nil || !strings.Contains(err.Error(), "16 MiB") {
		t.Fatalf("LoadConsumerBundle error = %v, want 16 MiB manifest size error", err)
	}
}

func TestBundleHardeningRejectsLargeNonMLLAtMagicCheck(t *testing.T) {
	path := filepath.Join(t.TempDir(), "large.bin")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(32 << 20); err != nil {
		_ = file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}

	if _, err := InspectPretrainedLMPackage(path); err == nil || !strings.Contains(err.Error(), "not a sealed .mll package") {
		t.Fatalf("InspectPretrainedLMPackage error = %v, want MLL magic check failure", err)
	}
}
