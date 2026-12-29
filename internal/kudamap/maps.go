// Package kudamap shares Kuda's pointwise and row kernels between the
// offline .mll compiler and the CUDA training and inference runtime.
package kudamap

import (
	_ "embed"
	"fmt"
	"regexp"
	"strings"
)

//go:generate kuda build --target=ptx maps.kd maps.ptx

//go:generate kuda build --target=ptx gelu.kd gelu.ptx

//go:generate sh -c "kuda run norm.kd > norm.ptx.tmp && mv norm.ptx.tmp norm.ptx"

//go:embed maps.ptx
var maps string

//go:embed norm.ptx
var norms string

//go:embed gelu.ptx
var activations string

// All entries target SM 75 and own their constants and shared storage.
const marker = ".visible .entry "

const header = ".version 6.5\n.target sm_75\n.address_size 64\n"

var module = maps + strings.TrimPrefix(norms, header) + strings.TrimPrefix(activations, header)

// Module returns all entries for a single driver load before graph capture.
func Module() string { return module }

var identifier = regexp.MustCompile(`^[A-Za-z_][A-Za-z_0-9]*$`)

// Binary links one entry under the name used by the artifact's CUDA ABI.
// Kuda's map target emits self-contained entries with no module-level data.
func Binary(op, entry string) ([]byte, error) {
	if entry == "_" || !identifier.MatchString(entry) {
		return nil, fmt.Errorf("invalid Kuda PTX entry %q", entry)
	}
	_, body, found := strings.Cut(module, marker+"eos_"+op+"(")
	if !found {
		return nil, fmt.Errorf("missing Kuda PTX for %q", op)
	}
	body, _, _ = strings.Cut(body, marker)
	return []byte(header + marker + entry + "(" + body), nil
}
