package moecheckpoint

import (
	"errors"
	"fmt"
	"os"
	"sync"
	"syscall"

	"m31labs.dev/eos/runtime/backend"
)

// Max uses 40 pairs. Keep a fixed upper bound on retained descriptors even
// when a checkpoint declares many more layers, and reserve descriptor headroom
// so subsequent dense shard opens cannot hit EMFILE.
const (
	maxOpenQ4Layers = 64
	minQ4FDHeadroom = 256
)

// Q4ExpertFiles holds a pair of immutable prepared banks per layer. Concurrent
// ReadAt calls share the files but write into disjoint staging buffers.
type Q4ExpertFiles struct {
	files                         []*os.File
	experts, gateBytes, downBytes int
	closeOnce                     sync.Once
	closeErr                      error
}

// OpenQ4ExpertFiles returns nil, nil to keep the per-page reader when the
// entire bank set would exceed the descriptor budget or an OS limit.
func (s *RecurrentSource) OpenQ4ExpertFiles() (*Q4ExpertFiles, error) {
	return s.openQ4ExpertFilesWithBudget(os.Open, hasQ4FDHeadroom)
}

func (s *RecurrentSource) openQ4ExpertFiles(open func(string) (*os.File, error)) (*Q4ExpertFiles, error) {
	return s.openQ4ExpertFilesWithBudget(open, hasQ4FDHeadroom)
}

func (s *RecurrentSource) openQ4ExpertFilesWithBudget(open func(string) (*os.File, error), hasBudget func(needed, reserve int) bool) (*Q4ExpertFiles, error) {
	gate, down, err := s.expertPageSizes(backend.ExpertQ4)
	if err != nil {
		return nil, err
	}
	if s.Config.NumLayers < 1 || s.Config.NumLayers > maxOpenQ4Layers {
		return nil, nil
	}
	if hasBudget == nil || !hasBudget(2*s.Config.NumLayers, minQ4FDHeadroom) {
		return nil, nil
	}
	b := &Q4ExpertFiles{experts: s.Config.NumExperts, gateBytes: gate, downBytes: down}
	for layer := range s.Config.NumLayers {
		for i, size := range [2]int{gate, down} {
			f, err := open(s.bank(layer, i == 1).path)
			if err != nil {
				if errors.Is(err, syscall.EMFILE) || errors.Is(err, syscall.ENFILE) {
					return nil, b.Close()
				}
				return nil, errors.Join(err, b.Close())
			}
			b.files = append(b.files, f)
			info, err := f.Stat()
			if err != nil {
				return nil, errors.Join(err, b.Close())
			}
			if !info.Mode().IsRegular() || info.Size() != int64(b.experts)*int64(size) {
				return nil, errors.Join(fmt.Errorf("invalid Q4 expert bank %s", f.Name()), b.Close())
			}
			fadviseRandom(f)
		}
	}
	return b, nil
}

// ReadInto fills both matrices for one expert. Discard both buffers on error.
func (b *Q4ExpertFiles) ReadInto(layer, id int, gateUp, down []byte) error {
	if layer < 0 || layer >= len(b.files)/2 || id < 0 || id >= b.experts {
		return fmt.Errorf("invalid RecurrentMoE expert %d in layer %d", id, layer)
	}
	if len(gateUp) != b.gateBytes || len(down) != b.downBytes {
		return fmt.Errorf("Q4 expert buffers have %d and %d bytes, want %d and %d", len(gateUp), len(down), b.gateBytes, b.downBytes)
	}
	if err := readExpertFileAt(b.files[2*layer], id, gateUp); err != nil {
		return err
	}
	return readExpertFileAt(b.files[2*layer+1], id, down)
}

// Close releases all retained files after the mapped pager has stopped.
func (b *Q4ExpertFiles) Close() error {
	b.closeOnce.Do(func() {
		for _, f := range b.files {
			b.closeErr = errors.Join(b.closeErr, f.Close())
		}
	})
	return b.closeErr
}
