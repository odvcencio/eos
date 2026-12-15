// Package eosfind implements offline, incremental Git search for both EOS CLIs.
package eosfind

import (
	"bytes"
	"crypto/sha256"
	_ "embed"
	"encoding/gob"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"m31labs.dev/eos/runtime/omni"
)

//go:embed refined.omni
var modelData []byte

type file struct {
	Path   string
	Sum    [32]byte
	Chunks []chunk
}
type snapshot struct {
	Files []file
	Index []byte
}
type location struct {
	*file
	*chunk
}
type catalog struct {
	rows                   []location
	idx                    *omni.Index
	files, changed, reused int
}

func cacheName(root string) (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "eos-find", fmt.Sprintf("%x.idx", sha256.Sum256([]byte("v2\x00"+root)))), nil
}

func load(name string, m *omni.Model) (snapshot, *omni.Index) {
	b, err := os.ReadFile(name)
	if err != nil || len(b) < 32 {
		return snapshot{}, nil
	}
	sum := sha256.Sum256(b[32:])
	var s snapshot
	if !bytes.Equal(sum[:], b[:32]) || gob.NewDecoder(bytes.NewReader(b[32:])).Decode(&s) != nil {
		return snapshot{}, nil
	}
	idx, err := m.OpenIndex(bytes.NewReader(s.Index), int64(len(s.Index)))
	if err != nil {
		return snapshot{}, nil
	}
	return s, idx
}

func save(name string, s snapshot) error {
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(s); err != nil {
		return err
	}
	dir := filepath.Dir(name)
	if err := os.MkdirAll(dir, 0700); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, ".find-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	sum := sha256.Sum256(buf.Bytes())
	if _, err = f.Write(sum[:]); err == nil {
		_, err = buf.WriteTo(f)
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(f.Name(), name)
}

func build(root *os.Root, paths []string, name string, force bool) (catalog, error) {
	var c catalog
	m, err := omni.Decode(modelData)
	if err != nil {
		return c, err
	}
	var old, next snapshot
	var prior *omni.Index
	if !force {
		old, prior = load(name, m)
	}
	type source struct {
		f      file
		offset int
	}
	prev := make(map[string]source)
	offset := 0
	for _, f := range old.Files {
		prev[f.Path] = source{f, offset}
		offset += len(f.Chunks)
	}
	reuse := make(map[int64]int64)
	for _, p := range paths {
		data, err := readSource(root, p)
		if err != nil {
			return c, fmt.Errorf("%s: %w", p, err)
		}
		if len(data) == 0 {
			continue
		}
		f := file{Path: p, Sum: sha256.Sum256(data)}
		if saved, ok := prev[p]; ok && f.Sum == saved.f.Sum {
			f.Chunks = saved.f.Chunks
			for j := range f.Chunks {
				reuse[int64(len(c.rows)+j)] = int64(saved.offset + j)
			}
		} else {
			c.changed++
			f.Chunks = chunks(p, data)
		}
		next.Files = append(next.Files, f)
		for i := range f.Chunks {
			c.rows = append(c.rows, location{&f, &f.Chunks[i]})
		}
	}
	c.files = len(next.Files)
	c.reused = len(reuse)
	if prior != nil && c.changed == 0 && c.files == len(old.Files) {
		c.idx = prior
		return c, nil
	}
	docs := func(yield func(string, error) bool) {
		for _, row := range c.rows {
			if !yield(row.text, nil) {
				return
			}
		}
	}
	var b bytes.Buffer
	if prior != nil {
		_, err = prior.RewriteHybrid(&b, docs, reuse)
	} else {
		_, err = m.WriteHybridIndex(&b, docs)
	}
	if err != nil {
		return c, err
	}
	next.Index = b.Bytes()
	c.idx, err = m.OpenIndex(bytes.NewReader(next.Index), int64(len(next.Index)))
	if err != nil {
		return c, err
	}
	if err = save(name, next); err != nil {
		return c, err
	}
	return c, nil
}

func (r location) preview(root *os.Root, terms []string) (string, error) {
	data, err := readSource(root, r.Path)
	if err != nil {
		return "", err
	}
	if sha256.Sum256(data) != r.Sum {
		return "", fmt.Errorf("%s changed during search, retry", r.Path)
	}
	best := ""
	count := -1
	for _, line := range strings.Split(string(data), "\n")[r.Line-1 : r.End] {
		line = strings.TrimSpace(line)
		if len(line) < 2 {
			continue
		}
		hits := 0
		s := strings.ToLower(line)
		for _, t := range terms {
			if strings.Contains(s, t) {
				hits++
			}
		}
		if hits > count {
			best = line
			count = hits
		}
	}
	if len(best) > 170 {
		best = strings.ToValidUTF8(best[:167], "") + "..."
	}
	return best, nil
}
