package webgpu

// AdapterCapabilities reports optional WebGPU device features discovered from
// GPUAdapter.features during runtime initialization.
type AdapterCapabilities struct {
	Subgroups bool
	ShaderF16 bool
}

// WGSLTier selects which shader specialization tier to compile for a WebGPU adapter.
type WGSLTier uint8

const (
	// WGSLTierBaseline targets portable WebGPU 1.0 with zero optional extensions.
	WGSLTierBaseline WGSLTier = iota
	// WGSLTierSubgroups enables `enable subgroups;` (subgroupAdd / subgroupMax).
	WGSLTierSubgroups
	// WGSLTierF16Subgroups enables both `enable f16;` and `enable subgroups;`.
	WGSLTierF16Subgroups
)

// String returns the canonical tier identifier.
func (t WGSLTier) String() string {
	switch t {
	case WGSLTierSubgroups:
		return "subgroups"
	case WGSLTierF16Subgroups:
		return "f16_subgroups"
	default:
		return "baseline"
	}
}

// RequiresSubgroups reports whether the tier emits `enable subgroups;`.
func (t WGSLTier) RequiresSubgroups() bool {
	return t == WGSLTierSubgroups || t == WGSLTierF16Subgroups
}

// RequiresF16 reports whether the tier emits `enable f16;`.
func (t WGSLTier) RequiresF16() bool {
	return t == WGSLTierF16Subgroups
}

// EnableDirectives returns the WGSL `enable ...;` prelude lines for the tier.
func (t WGSLTier) EnableDirectives() string {
	switch t {
	case WGSLTierF16Subgroups:
		return "enable f16;\nenable subgroups;\n"
	case WGSLTierSubgroups:
		return "enable subgroups;\n"
	default:
		return ""
	}
}

// SelectWGSLTier picks the fastest WGSL shader tier supported by caps,
// automatically falling back to WGSLTierBaseline (portable WebGPU 1.0) when
// subgroups are unavailable.
func SelectWGSLTier(caps AdapterCapabilities) WGSLTier {
	if caps.Subgroups && caps.ShaderF16 {
		return WGSLTierF16Subgroups
	}
	if caps.Subgroups {
		return WGSLTierSubgroups
	}
	return WGSLTierBaseline
}
