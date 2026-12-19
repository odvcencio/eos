package eos

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestOpenMLLMetadataFileVerifiesXMTASectionDigest(t *testing.T) {
	path := filepath.Join(t.TempDir(), "artifact.mll")
	mod := NewModule("metadata-digest-test")
	if err := WriteFile(path, mod); err != nil {
		t.Fatal(err)
	}

	got, err := OpenMLLMetadataFile(path)
	if err != nil {
		t.Fatalf("read valid MLL metadata: %v", err)
	}
	if got.ModuleName != mod.Name || got.ModuleVersion != mod.Version {
		t.Fatalf("metadata = (%q, %q), want (%q, %q)", got.ModuleName, got.ModuleVersion, mod.Name, mod.Version)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	index, err := OpenMLLSectionIndex(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	span, ok := index.sections[MLLTagXMTA]
	if !ok || span.size == 0 {
		t.Fatal("missing or empty XMTA section")
	}
	data[int(span.off)] ^= 0x01
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}

	if _, err := OpenMLLMetadataFile(path); err == nil || !strings.Contains(strings.ToLower(err.Error()), "digest") {
		t.Fatalf("OpenMLLMetadataFile error = %v, want digest error", err)
	}
}

func TestMLLSectionIndexReadVerifiedSectionAcceptsEverySection(t *testing.T) {
	path := filepath.Join(t.TempDir(), "artifact.mll")
	if err := WriteFile(path, NewModule("verified-sections-test")); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	index, err := OpenMLLSectionIndex(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	tags := index.SectionTags()
	if len(tags) == 0 {
		t.Fatal("no sections")
	}
	for _, tag := range tags {
		if _, err := index.ReadVerifiedSection(tag); err != nil {
			t.Fatalf("ReadVerifiedSection(%q): %v", tag, err)
		}
	}
}
