// Package kudamap shares Kuda's compiled pointwise kernels between the
// offline .mll compiler and the CUDA training and inference runtime.
package kudamap

import (
	_ "embed"
	"fmt"
	"regexp"
	"strings"
)

//go:generate kuda build --target=ptx maps.kd maps.ptx

//go:embed maps.ptx
var module string

// Module returns all entries for a single driver load before graph capture.
func Module() string { return module }

var identifier = regexp.MustCompile(`^[A-Za-z_][A-Za-z_0-9]*$`)

// Binary links one entry under the name used by the artifact's CUDA ABI.
// Kuda's map target emits self-contained entries with no module-level data.
func Binary(op, entry string) ([]byte, error) {
	if !identifier.MatchString(entry) {
		return nil, fmt.Errorf("invalid Kuda PTX entry %q", entry)
	}
	const marker = ".visible .entry "
	header, _, _ := strings.Cut(module, marker)
	_, body, found := strings.Cut(module, marker+"eos_"+op+"(")
	if !found {
		return nil, fmt.Errorf("missing Kuda PTX for %q", op)
	}
	body, _, _ = strings.Cut(body, marker)
	return []byte(header + marker + entry + "(" + body), nil
}
