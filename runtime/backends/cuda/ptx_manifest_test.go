package cuda

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"testing"
)

type ptxManifestEntry struct {
	PTXGZSHA256  string            `json:"ptx_gz_sha256"`
	PTXSHA256    string            `json:"ptx_sha256"`
	Source       string            `json:"source"`
	SourceSHA256 string            `json:"source_sha256"`
	Headers      map[string]string `json:"headers"`
}

var localInclude = regexp.MustCompile(`^\s*#\s*include\s*"([^"]+)"`)

func TestPTXManifest(t *testing.T) {
	data, err := os.ReadFile("ptx_manifest.json")
	if err != nil {
		t.Fatal(err)
	}
	manifest := map[string]ptxManifestEntry{}
	if err := json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	ptxFiles, err := filepath.Glob("*.ptx.gz")
	if err != nil {
		t.Fatal(err)
	}
	listed := make([]string, 0, len(manifest))
	for name := range manifest {
		listed = append(listed, name)
	}
	sort.Strings(listed)
	if len(ptxFiles) != len(listed) {
		t.Fatalf("PTX count: disk has %d, manifest has %d", len(ptxFiles), len(listed))
	}
	for i := range ptxFiles {
		if ptxFiles[i] != listed[i] {
			t.Errorf("PTX set differs: disk %q, manifest %q", ptxFiles[i], listed[i])
		}
	}
	for ptx, entry := range manifest {
		if got := digestFile(t, ptx); got != entry.PTXGZSHA256 {
			t.Errorf("%s SHA256 = %s, want %s", ptx, got, entry.PTXGZSHA256)
		}
		compressed, err := os.ReadFile(ptx)
		if err != nil {
			t.Fatal(err)
		}
		zr, err := gzip.NewReader(bytes.NewReader(compressed))
		if err != nil {
			t.Fatalf("%s gzip: %v", ptx, err)
		}
		plain, err := io.ReadAll(zr)
		if err != nil {
			t.Fatalf("%s decompress: %v", ptx, err)
		}
		if err := zr.Close(); err != nil {
			t.Fatalf("%s close gzip: %v", ptx, err)
		}
		sum := sha256.Sum256(plain)
		if got := hex.EncodeToString(sum[:]); got != entry.PTXSHA256 {
			t.Errorf("%s decompressed SHA256 = %s, want %s", ptx, got, entry.PTXSHA256)
		}
		if got := digestFile(t, entry.Source); got != entry.SourceSHA256 {
			t.Errorf("%s SHA256 = %s, want %s", entry.Source, got, entry.SourceSHA256)
		}
		included := map[string]bool{}
		visitIncludes(t, entry.Source, included, map[string]bool{})
		for header := range included {
			want, ok := entry.Headers[header]
			if !ok {
				t.Errorf("%s includes unrecorded header %s", entry.Source, header)
				continue
			}
			if got := digestFile(t, header); got != want {
				t.Errorf("%s SHA256 = %s, want %s", header, got, want)
			}
		}
	}
}

func visitIncludes(t *testing.T, source string, seen, visiting map[string]bool) {
	t.Helper()
	if seen[source] || visiting[source] {
		return
	}
	visiting[source] = true
	data, err := os.ReadFile(source)
	if err != nil {
		t.Fatalf("read include source %s: %v", source, err)
	}
	for _, line := range regexp.MustCompile(`\n`).Split(string(data), -1) {
		match := localInclude.FindStringSubmatch(line)
		if match == nil {
			continue
		}
		header := match[1]
		if _, err := os.Stat(header); err != nil {
			continue
		}
		seen[header] = true
		visitIncludes(t, header, seen, visiting)
	}
	delete(visiting, source)
}

func digestFile(t *testing.T, name string) string {
	t.Helper()
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatalf("read %s: %v", name, err)
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
