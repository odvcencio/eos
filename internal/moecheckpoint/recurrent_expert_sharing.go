package moecheckpoint

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"os"

	"m31labs.dev/eos/runtime/backend"
)

// SharedTQ3Banks compares the prepared expert banks of two pinned checkpoints.
// A zero digest denotes a bank that needs a separate upload.
func SharedTQ3Banks(ctx context.Context, left, right *RecurrentSource) ([][2][sha256.Size]byte, error) {
	a, b := left.Config, right.Config
	if a.NumLayers != b.NumLayers || a.NumExperts != b.NumExperts || a.HiddenSize != b.HiddenSize || a.ExpertWidth != b.ExpertWidth {
		return nil, fmt.Errorf("RecurrentMoE checkpoint expert geometries differ")
	}
	const packing = backend.ExpertTQ3
	for _, source := range []*RecurrentSource{left, right} {
		if _, _, _, err := source.expertLayout(packing); err != nil {
			return nil, err
		}
	}
	digests := make([][2][sha256.Size]byte, a.NumLayers)
	for layer := range digests {
		for bank := range digests[layer] {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			x, err := digestExpertBank(left.packedBank(layer, bank == 1, packing).path)
			if err != nil {
				return nil, err
			}
			y, err := digestExpertBank(right.packedBank(layer, bank == 1, packing).path)
			if err != nil {
				return nil, err
			}
			if x == y {
				digests[layer][bank] = x
			}
		}
	}
	return digests, nil
}

func digestExpertBank(path string) ([sha256.Size]byte, error) {
	var digest [sha256.Size]byte
	file, err := os.Open(path)
	if err != nil {
		return digest, err
	}
	defer file.Close()
	hash := sha256.New()
	if _, err := io.Copy(hash, file); err != nil {
		return digest, err
	}
	hash.Sum(digest[:0])
	return digest, nil
}
