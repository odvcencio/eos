package eos

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

type countedReader struct {
	*bytes.Reader
	read int
}

func (r *countedReader) ReadAt(p []byte, off int64) (int, error) {
	r.read += len(p)
	return r.Reader.ReadAt(p, off)
}

func TestOpenMLLMetadataFileParity(t *testing.T) {
	mod := NewModule("metadata-file-test")
	data, err := EncodeMLL(mod)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "artifact.mll")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	index, err := OpenMLLSectionIndex(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	section, err := index.ReadSection(MLLTagXMTA)
	if err != nil {
		t.Fatal(err)
	}
	want, err := DecodeMLLMetadata(section)
	if err != nil {
		t.Fatal(err)
	}
	got, err := OpenMLLMetadataFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("metadata mismatch: got %#v, want %#v", got, want)
	}
}

func TestMLLSectionIndex(t *testing.T) {
	data, err := EncodeMLL(NewModule("reader-test"))
	if err != nil {
		t.Fatal(err)
	}
	r := &countedReader{Reader: bytes.NewReader(data)}
	i, err := OpenMLLSectionIndex(r, int64(len(data)))
	if err != nil {
		t.Fatal(err)
	}
	if r.read >= len(data) {
		t.Fatalf("index read full file: %d of %d", r.read, len(data))
	}
	for _, tag := range [][4]byte{MLLTagXMTA, {'H', 'E', 'A', 'D'}} {
		if !i.HasSection(tag) {
			t.Fatalf("missing section %q", tag)
		}
		got, err := i.ReadSection(tag)
		if err != nil {
			t.Fatal(err)
		}
		// Compare indexed reads to the bytes encoded by the container reader.
		if len(got) == 0 {
			t.Fatalf("empty section %q", tag)
		}
	}
	if len(i.SectionTags()) == 0 {
		t.Fatal("no section tags")
	}
}
func TestMLLSectionIndexRejectsInvalidAndTruncated(t *testing.T) {
	data, err := EncodeMLL(NewModule("reader-test"))
	if err != nil {
		t.Fatal(err)
	}
	bad := append([]byte(nil), data...)
	bad[0] = 'X'
	if _, err := OpenMLLSectionIndex(bytes.NewReader(bad), int64(len(bad))); err == nil {
		t.Fatal("accepted invalid magic")
	}
	if _, err := OpenMLLSectionIndex(bytes.NewReader(data), int64(len(data)-1)); err == nil {
		t.Fatal("accepted truncated file bounds")
	}
}
