package eos

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestKernelBinaryRoundTripAndValidation(t *testing.T) {
	data := []byte("offline ptx placeholder")
	sum := sha256.Sum256(data)
	source := `extern "C" __global__ void embed_cuda() {}`
	sourceSum := sha256.Sum256([]byte(source))
	module := NewModule("offline-kernel")
	module.Requirements.SupportedBackends = []BackendKind{BackendCUDA}
	module.Kernels = []Kernel{{
		Name: "embed",
		Variants: []KernelVariant{{
			Backend: BackendCUDA,
			Entry:   "embed_cuda",
			Source:  source,
			Binary: &KernelBinary{
				Format:       "ptx",
				Arch:         "sm_90",
				SourceSHA256: hex.EncodeToString(sourceSum[:]),
				SHA256:       hex.EncodeToString(sum[:]),
				Data:         data,
			},
		}},
	}}
	if err := module.Validate(); err != nil {
		t.Fatalf("validate: %v", err)
	}
	encoded, err := EncodeJSON(module)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	decoded, err := DecodeJSON(encoded)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	binary := decoded.Kernels[0].Variants[0].Binary
	if binary == nil || binary.Format != "ptx" || string(binary.Data) != string(data) {
		t.Fatalf("offline binary did not round-trip: %+v", binary)
	}
	mllData, err := EncodeMLL(module)
	if err != nil {
		t.Fatalf("encode MLL: %v", err)
	}
	fromMLL, err := DecodeMLL(mllData)
	if err != nil {
		t.Fatalf("decode MLL: %v", err)
	}
	if got := fromMLL.Kernels[0].Variants[0].Binary; got == nil || string(got.Data) != string(data) {
		t.Fatalf("offline binary did not round-trip through MLL: %+v", got)
	}
}

func TestValidateRejectsKernelBinaryHashMismatch(t *testing.T) {
	source := `extern "C" __global__ void embed_cuda() {}`
	sourceSum := sha256.Sum256([]byte(source))
	module := NewModule("bad-offline-kernel")
	module.Requirements.SupportedBackends = []BackendKind{BackendCUDA}
	module.Kernels = []Kernel{{
		Name: "embed",
		Variants: []KernelVariant{{
			Backend: BackendCUDA,
			Entry:   "embed_cuda",
			Source:  source,
			Binary:  &KernelBinary{Format: "ptx", SourceSHA256: hex.EncodeToString(sourceSum[:]), SHA256: strings.Repeat("0", 64), Data: []byte("not-matching")},
		}},
	}}
	if err := module.Validate(); err == nil || !strings.Contains(err.Error(), "does not match data") {
		t.Fatalf("validate error = %v, want binary hash mismatch", err)
	}
}

func TestEncodeDecodeJSONRoundTrip(t *testing.T) {
	module := NewModule("demo")
	module.Requirements.SupportedBackends = []BackendKind{BackendCUDA, BackendMetal}
	module.Params = []Param{
		{
			Name:    "token_embedding",
			Binding: "weights/token_embedding",
			Type: ValueType{
				Kind:   ValueTensor,
				Tensor: &TensorType{DType: "f16", Shape: []string{"V", "D"}},
			},
		},
	}
	module.EntryPoints = []EntryPoint{
		{
			Name: "embed",
			Kind: EntryPointPipeline,
			Inputs: []ValueBinding{
				{Name: "tokens", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "i32", Shape: []string{"T"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "embeddings", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
		},
	}
	module.Buffers = []Buffer{
		{Name: "x", DType: "f16", Shape: []string{"N", "D"}, StorageClass: "device_local"},
	}
	module.Kernels = []Kernel{
		{
			Name: "rmsnorm",
			Inputs: []ValueBinding{
				{Name: "x", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "y", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
			Hints: ScheduleHints{Tile: []int{128}, VectorWidth: 4, Subgroup: true, Memory: "device_local"},
			Body: []KernelOp{
				{Kind: KernelOpPointwise, Name: "normalize", Op: "normalize", Inputs: []string{"x"}, Outputs: []string{"y"}},
				{Kind: KernelOpReturn, Op: "return", Outputs: []string{"y"}},
			},
			Variants: []KernelVariant{
				{Backend: BackendCUDA, Entry: "rmsnorm_cuda", Source: "extern \"C\" __global__ void rmsnorm_cuda() {}"},
				{Backend: BackendMetal, Entry: "rmsnorm_metal", Source: "kernel void rmsnorm_metal() {}"},
			},
		},
	}
	module.Steps = []Step{
		{Entry: "embed", Kind: StepGather, Name: "embed_lookup", Inputs: []string{"token_embedding", "tokens"}, Outputs: []string{"x"}},
		{Entry: "embed", Kind: StepReturn, Outputs: []string{"embeddings"}},
	}

	jsonData, err := EncodeJSON(module)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}

	got, err := DecodeJSON(jsonData)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}

	if got.Name != module.Name {
		t.Fatalf("name mismatch: got %q want %q", got.Name, module.Name)
	}
	if len(got.Params) != 1 || got.Params[0].Binding != "weights/token_embedding" {
		t.Fatalf("param binding mismatch: %+v", got.Params)
	}
	if !got.SupportsBackend(BackendCUDA) || !got.SupportsBackend(BackendMetal) {
		t.Fatalf("expected CUDA and Metal support: %+v", got.Requirements.SupportedBackends)
	}
	if len(got.Steps) != len(module.Steps) {
		t.Fatalf("step count mismatch: got %d want %d", len(got.Steps), len(module.Steps))
	}
	if len(got.Kernels) != 1 || len(got.Kernels[0].Body) != 2 {
		t.Fatalf("kernel body mismatch: %+v", got.Kernels)
	}

	path := filepath.Join(t.TempDir(), "demo.mll")
	if err := WriteFile(path, module); err != nil {
		t.Fatalf("write file: %v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read raw file: %v", err)
	}
	if !IsMLLBytes(data) {
		t.Fatal("expected MLL file bytes")
	}
	fromFile, err := ReadFile(path)
	if err != nil {
		t.Fatalf("read file: %v", err)
	}
	if fromFile.Name != module.Name || len(fromFile.Kernels) != 1 {
		t.Fatalf("file roundtrip mismatch: %+v", fromFile)
	}

	jsonPath := filepath.Join(t.TempDir(), "json-artifact.mll")
	if err := os.WriteFile(jsonPath, jsonData, 0o644); err != nil {
		t.Fatalf("write json artifact: %v", err)
	}
	if _, err := ReadFile(jsonPath); err == nil || !strings.Contains(err.Error(), "not an MLL file") {
		t.Fatalf("expected non-MLL artifact rejection, got %v", err)
	}
}

func TestMirageV1ArtifactSurfaceRoundTrip(t *testing.T) {
	module := NewModule("mirage_v1_smoke")
	module.Requirements.Capabilities = []string{CapabilityImageOps, CapabilityTrainingLosses, CapabilityTurboQuant}
	module.EntryPoints = []EntryPoint{
		{
			Name: "quantize",
			Kind: EntryPointPipeline,
			Inputs: []ValueBinding{
				{Name: "x", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"1", "4", "1", "1"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "coords", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "q2", Shape: []string{"1", "4", "1", "1"}}}},
				{Name: "norms", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "q_norm", Shape: []string{"1", "1", "1"}}}},
			},
		},
	}
	module.Buffers = []Buffer{
		{Name: "coords", DType: "q2", Shape: []string{"1", "4", "1", "1"}},
		{Name: "norms", DType: "q_norm", Shape: []string{"1", "1", "1"}},
	}
	module.Kernels = []Kernel{
		{
			Name:  "conv2d_wgsl_smoke",
			Hints: ScheduleHints{Tile2D: []int{8, 8}, Subgroup2D: []int{8, 4}, Halo: []int{1, 1}, Memory: "workgroup_local"},
			Inputs: []ValueBinding{
				{Name: "x", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"1", "1", "4", "4"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "y", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"1", "1", "4", "4"}}}},
			},
			Body: []KernelOp{{Kind: KernelOpReturn, Op: "return", Outputs: []string{"x"}}},
			Variants: []KernelVariant{
				{Backend: BackendCUDA, Entry: "conv2d_cuda", Source: "extern \"C\" __global__ void conv2d_cuda() {}"},
				{Backend: BackendMetal, Entry: "conv2d_metal", Source: "kernel void conv2d_metal() {}"},
				{Backend: BackendVulkan, Entry: "conv2d_vulkan", Source: "void conv2d_vulkan() {}"},
				{Backend: BackendDirectML, Entry: "conv2d_directml", Source: "eos_directml_graph conv2d_directml() {}"},
				{Backend: BackendWebGPU, Entry: "conv2d_webgpu", Source: "@compute @workgroup_size(8, 8) fn conv2d_webgpu() {}"},
			},
		},
	}
	module.Steps = []Step{
		{Entry: "quantize", Kind: StepTurboQEncode, Name: "tq", Inputs: []string{"x"}, Outputs: []string{"coords", "norms"}, Attributes: map[string]string{"bits": "2"}},
		{Entry: "quantize", Kind: StepReturn, Outputs: []string{"coords", "norms"}},
	}
	data, err := EncodeJSON(module)
	if err != nil {
		t.Fatalf("encode JSON: %v", err)
	}
	got, err := DecodeJSON(data)
	if err != nil {
		t.Fatalf("decode JSON: %v", err)
	}
	if got.Kernels[0].Hints.Tile2D[0] != 8 || got.Kernels[0].Hints.Halo[0] != 1 {
		t.Fatalf("2D schedule hints did not round-trip: %+v", got.Kernels[0].Hints)
	}
	if _, err := EncodeMLL(got); err != nil {
		t.Fatalf("EncodeMLL with q2/q_norm: %v", err)
	}
}

func TestQ1MLLRoundTrip(t *testing.T) {
	module := NewModule("q1_mll_smoke")
	module.Params = []Param{
		{
			Name:    "weights",
			Binding: "weights/weights",
			Type: ValueType{
				Kind:   ValueTensor,
				Tensor: &TensorType{DType: "q1", Shape: []string{"1", "4"}},
			},
		},
	}
	module.Buffers = []Buffer{
		{Name: "codes", DType: "q1", Shape: []string{"1", "4"}},
	}
	module.EntryPoints = []EntryPoint{
		{
			Name: "quantize",
			Kind: EntryPointPipeline,
			Outputs: []ValueBinding{
				{Name: "codes", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "q1", Shape: []string{"1", "4"}}}},
			},
		},
	}
	data, err := EncodeMLL(module)
	if err != nil {
		t.Fatalf("EncodeMLL with q1: %v", err)
	}
	got, err := DecodeMLL(data)
	if err != nil {
		t.Fatalf("DecodeMLL with q1: %v", err)
	}
	if len(got.Params) != 1 || got.Params[0].Type.Tensor == nil || got.Params[0].Type.Tensor.DType != "q1" {
		t.Fatalf("q1 param did not round-trip: %+v", got.Params)
	}
	if len(got.Buffers) != 1 || got.Buffers[0].DType != "q1" {
		t.Fatalf("q1 buffer did not round-trip: %+v", got.Buffers)
	}
	if len(got.EntryPoints) != 1 || len(got.EntryPoints[0].Outputs) != 1 || got.EntryPoints[0].Outputs[0].Type.Tensor == nil || got.EntryPoints[0].Outputs[0].Type.Tensor.DType != "q1" {
		t.Fatalf("q1 entry output did not round-trip: %+v", got.EntryPoints)
	}
}

func TestTQ3MLLRoundTrip(t *testing.T) {
	module := NewModule("tq3_mll_smoke")
	module.Params = []Param{
		{
			Name:    "weights",
			Binding: "weights/weights",
			Type: ValueType{
				Kind:   ValueTensor,
				Tensor: &TensorType{DType: "tq3", Shape: []string{"1", "4"}},
			},
		},
	}
	module.Buffers = []Buffer{
		{Name: "codes", DType: "tq3", Shape: []string{"1", "4"}},
	}
	module.EntryPoints = []EntryPoint{
		{
			Name: "quantize",
			Kind: EntryPointPipeline,
			Outputs: []ValueBinding{
				{Name: "codes", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "tq3", Shape: []string{"1", "4"}}}},
			},
		},
	}
	data, err := EncodeMLL(module)
	if err != nil {
		t.Fatalf("EncodeMLL with tq3: %v", err)
	}
	got, err := DecodeMLL(data)
	if err != nil {
		t.Fatalf("DecodeMLL with tq3: %v", err)
	}
	if len(got.Params) != 1 || got.Params[0].Type.Tensor == nil || got.Params[0].Type.Tensor.DType != "tq3" {
		t.Fatalf("tq3 param did not round-trip: %+v", got.Params)
	}
	if len(got.Buffers) != 1 || got.Buffers[0].DType != "tq3" {
		t.Fatalf("tq3 buffer did not round-trip: %+v", got.Buffers)
	}
	if len(got.EntryPoints) != 1 || len(got.EntryPoints[0].Outputs) != 1 || got.EntryPoints[0].Outputs[0].Type.Tensor == nil || got.EntryPoints[0].Outputs[0].Type.Tensor.DType != "tq3" {
		t.Fatalf("tq3 entry output did not round-trip: %+v", got.EntryPoints)
	}
}

func TestValidateRejectsUnknownStepEntry(t *testing.T) {
	module := NewModule("bad")
	module.EntryPoints = []EntryPoint{
		{
			Name: "embed",
			Kind: EntryPointPipeline,
			Inputs: []ValueBinding{
				{Name: "tokens", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "i32", Shape: []string{"T"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "embeddings", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
		},
	}
	module.Buffers = []Buffer{{Name: "x", DType: "f16", Shape: []string{"T", "D"}}}
	module.Steps = []Step{
		{Entry: "missing", Kind: StepGather, Inputs: []string{"tokens"}, Outputs: []string{"x"}},
	}

	if err := module.Validate(); err == nil {
		t.Fatal("expected validate error")
	}
}

func TestValidateRejectsDuplicateDeclarationNames(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(m *Module)
		wantSub string
	}{
		{
			name: "param",
			mutate: func(m *Module) {
				m.Params = []Param{
					{Name: "weights", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f32"}}, Binding: "binding:0"},
					{Name: "weights", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f32"}}, Binding: "binding:1"},
				}
			},
			wantSub: `duplicate param "weights"`,
		},
		{
			name: "buffer",
			mutate: func(m *Module) {
				m.Buffers = []Buffer{
					{Name: "scratch", DType: "f32"},
					{Name: "scratch", DType: "f32"},
				}
			},
			wantSub: `duplicate buffer "scratch"`,
		},
		{
			name: "kernel",
			mutate: func(m *Module) {
				variant := KernelVariant{
					Backend: BackendWebGPU,
					Entry:   "duplicate_kernel",
					Source:  "@compute @workgroup_size(1) fn duplicate_kernel() {}",
				}
				m.Requirements.SupportedBackends = []BackendKind{BackendWebGPU}
				m.Kernels = []Kernel{
					{Name: "duplicate_kernel", Variants: []KernelVariant{variant}},
					{Name: "duplicate_kernel", Variants: []KernelVariant{variant}},
				}
			},
			wantSub: `duplicate kernel "duplicate_kernel"`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			module := NewModule("duplicate-decl")
			tc.mutate(module)

			err := module.Validate()
			if err == nil {
				t.Fatal("expected validate error")
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got %v", tc.wantSub, err)
			}
		})
	}
}

func TestValidateRejectsDuplicateEntrypointNames(t *testing.T) {
	module := NewModule("duplicate-entry")
	module.EntryPoints = []EntryPoint{
		{
			Name: "embed",
			Kind: EntryPointPipeline,
		},
		{
			Name: "embed",
			Kind: EntryPointPipeline,
		},
	}

	err := module.Validate()
	if err == nil {
		t.Fatal("expected validate error")
	}
	if !strings.Contains(err.Error(), `duplicate entrypoint "embed"`) {
		t.Fatalf("expected duplicate entrypoint error, got %v", err)
	}
}

func TestValidateRejectsDuplicateValueBindingNames(t *testing.T) {
	valueType := ValueType{
		Kind:   ValueTensor,
		Tensor: &TensorType{DType: "f32"},
	}

	cases := []struct {
		name    string
		module  *Module
		wantSub string
	}{
		{
			name: "entrypoint_inputs",
			module: &Module{
				Version:      Version,
				Name:         "mod",
				Requirements: Requirements{SupportedBackends: []BackendKind{BackendWebGPU}},
				EntryPoints: []EntryPoint{{
					Name:   "ep",
					Inputs: []ValueBinding{{Name: "value", Type: valueType}, {Name: "value", Type: valueType}},
				}},
			},
			wantSub: `duplicate entrypoint "ep" input value binding name "value"`,
		},
		{
			name: "entrypoint_outputs",
			module: &Module{
				Version:      Version,
				Name:         "mod",
				Requirements: Requirements{SupportedBackends: []BackendKind{BackendWebGPU}},
				EntryPoints: []EntryPoint{{
					Name:    "ep",
					Outputs: []ValueBinding{{Name: "value", Type: valueType}, {Name: "value", Type: valueType}},
				}},
			},
			wantSub: `duplicate entrypoint "ep" output value binding name "value"`,
		},
		{
			name: "kernel_inputs",
			module: &Module{
				Version:      Version,
				Name:         "mod",
				Requirements: Requirements{SupportedBackends: []BackendKind{BackendWebGPU}},
				Kernels: []Kernel{{
					Name:   "binding_kernel",
					Inputs: []ValueBinding{{Name: "value", Type: valueType}, {Name: "value", Type: valueType}},
					Variants: []KernelVariant{{
						Backend: BackendWebGPU,
						Entry:   "binding_kernel",
						Source:  "@compute @workgroup_size(1) fn binding_kernel() {}",
					}},
				}},
			},
			wantSub: `duplicate kernel "binding_kernel" input value binding name "value"`,
		},
		{
			name: "kernel_outputs",
			module: &Module{
				Version:      Version,
				Name:         "mod",
				Requirements: Requirements{SupportedBackends: []BackendKind{BackendWebGPU}},
				Kernels: []Kernel{{
					Name:    "binding_kernel",
					Outputs: []ValueBinding{{Name: "value", Type: valueType}, {Name: "value", Type: valueType}},
					Variants: []KernelVariant{{
						Backend: BackendWebGPU,
						Entry:   "binding_kernel",
						Source:  "@compute @workgroup_size(1) fn binding_kernel() {}",
					}},
				}},
			},
			wantSub: `duplicate kernel "binding_kernel" output value binding name "value"`,
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			err := tc.module.Validate()
			if err == nil {
				t.Fatal("Validate accepted duplicate value binding names")
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantSub)
			}
		})
	}
}

func TestValidateAcceptsCrossScopeDuplicateValueBindingNames(t *testing.T) {
	valueType := ValueType{
		Kind:   ValueTensor,
		Tensor: &TensorType{DType: "f32"},
	}
	module := &Module{
		Version:      Version,
		Name:         "mod",
		Requirements: Requirements{SupportedBackends: []BackendKind{BackendWebGPU}},
		EntryPoints: []EntryPoint{
			{Name: "ep_a", Inputs: []ValueBinding{{Name: "value", Type: valueType}}},
			{Name: "ep_b", Outputs: []ValueBinding{{Name: "value", Type: valueType}}},
		},
	}
	if err := module.Validate(); err != nil {
		t.Fatalf("Validate rejected cross-scope duplicate binding names: %v", err)
	}
}

func TestValidateRejectsMissingKernelVariantSource(t *testing.T) {
	module := NewModule("bad-kernel")
	module.EntryPoints = []EntryPoint{
		{
			Name: "embed",
			Kind: EntryPointPipeline,
			Inputs: []ValueBinding{
				{Name: "tokens", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "i32", Shape: []string{"T"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "embeddings", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
		},
	}
	module.Buffers = []Buffer{{Name: "embeddings", DType: "f16", Shape: []string{"T", "D"}}}
	module.Kernels = []Kernel{
		{
			Name: "embed_kernel",
			Inputs: []ValueBinding{
				{Name: "x", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "result", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
			Body: []KernelOp{
				{Kind: KernelOpPointwise, Op: "identity", Inputs: []string{"x"}, Outputs: []string{"result"}},
				{Kind: KernelOpReturn, Op: "return", Outputs: []string{"result"}},
			},
			Variants: []KernelVariant{
				{Backend: BackendCUDA, Entry: "embed_kernel_cuda", Source: "extern \"C\" __global__ void embed_kernel_cuda() {}"},
				{Backend: BackendMetal, Entry: "embed_kernel_metal"},
			},
		},
	}
	module.Steps = []Step{
		{Entry: "embed", Kind: StepLaunchKernel, Name: "embed_kernel", Kernel: "embed_kernel", Inputs: []string{"tokens"}, Outputs: []string{"embeddings"}},
		{Entry: "embed", Kind: StepReturn, Outputs: []string{"embeddings"}},
	}

	if err := module.Validate(); err == nil {
		t.Fatal("expected validate error")
	}
}

func TestValidateRejectsKernelVariantEntryMismatch(t *testing.T) {
	module := NewModule("bad-kernel-entry")
	module.Requirements.SupportedBackends = []BackendKind{BackendWebGPU}
	module.EntryPoints = []EntryPoint{
		{
			Name: "embed",
			Kind: EntryPointPipeline,
			Inputs: []ValueBinding{
				{Name: "tokens", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "i32", Shape: []string{"T"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "embeddings", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
		},
	}
	module.Buffers = []Buffer{{Name: "embeddings", DType: "f16", Shape: []string{"T", "D"}}}
	module.Kernels = []Kernel{
		{
			Name: "embed_kernel",
			Inputs: []ValueBinding{
				{Name: "x", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "result", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"T", "D"}}}},
			},
			Body: []KernelOp{
				{Kind: KernelOpPointwise, Op: "identity", Inputs: []string{"x"}, Outputs: []string{"result"}},
				{Kind: KernelOpReturn, Op: "return", Outputs: []string{"result"}},
			},
			Variants: []KernelVariant{
				{Backend: BackendWebGPU, Entry: "embed_kernel_webgpu", Source: "@compute @workgroup_size(1) fn other_webgpu() {}"},
			},
		},
	}
	module.Steps = []Step{
		{Entry: "embed", Kind: StepLaunchKernel, Name: "embed_kernel", Kernel: "embed_kernel", Inputs: []string{"tokens"}, Outputs: []string{"embeddings"}},
		{Entry: "embed", Kind: StepReturn, Outputs: []string{"embeddings"}},
	}

	err := module.Validate()
	if err == nil {
		t.Fatal("expected validate error")
	}
	if !strings.Contains(err.Error(), `source "embed_kernel"`) || !strings.Contains(err.Error(), `entry "embed_kernel_webgpu"`) {
		t.Fatalf("validate error = %v", err)
	}
}

func TestPrismSourceForKernelVariant(t *testing.T) {
	src, err := PrismSourceForKernelVariant("embed_kernel", KernelVariant{
		Backend: BackendWebGPU,
		Entry:   "embed_kernel_webgpu",
		Source:  "@compute @workgroup_size(1) fn embed_kernel_webgpu() {}",
	})
	if err != nil {
		t.Fatalf("PrismSourceForKernelVariant: %v", err)
	}
	if src.Name != "embed_kernel" || string(src.Backend) != string(BackendWebGPU) || src.Entry != "embed_kernel_webgpu" {
		t.Fatalf("unexpected Prism source descriptor: %+v", src)
	}
}

func TestValidateCandidatePackEntryPoint(t *testing.T) {
	module := NewModule("packed")
	module.Requirements.SupportedBackends = []BackendKind{BackendCUDA, BackendMetal}
	module.EntryPoints = []EntryPoint{
		{
			Name: "rerank_candidates_packed",
			Kind: EntryPointPipeline,
			Inputs: []ValueBinding{
				{Name: "query", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"D"}}}},
				{Name: "docs", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "q4", Shape: []string{"N", "D"}}}},
				{Name: "candidate_ids", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "i64", Shape: []string{"N"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "candidates", Type: ValueType{Kind: ValueCandidatePack, CandidatePack: &CandidatePackType{Shape: []string{"K", "D"}}}},
			},
		},
	}
	module.Buffers = []Buffer{
		{Name: "scores", DType: "f32", Shape: []string{"N"}},
		{Name: "top_indices", DType: "i32", Shape: []string{"K"}},
		{Name: "top_candidate_ids", DType: "i64", Shape: []string{"K"}},
		{Name: "top_scores", DType: "f32", Shape: []string{"K"}},
		{Name: "top_docs", DType: "q4", Shape: []string{"K", "D"}},
		{Name: "candidates", DType: "candidate_pack", Shape: []string{"K", "D"}},
	}
	module.Kernels = []Kernel{
		{
			Name: "cosine",
			Inputs: []ValueBinding{
				{Name: "query", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f16", Shape: []string{"D"}}}},
				{Name: "docs", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "q4", Shape: []string{"N", "D"}}}},
			},
			Outputs: []ValueBinding{
				{Name: "scores", Type: ValueType{Kind: ValueTensor, Tensor: &TensorType{DType: "f32", Shape: []string{"N"}}}},
			},
			Body: []KernelOp{
				{Kind: KernelOpBuiltin, Op: "cosine", Inputs: []string{"query", "docs"}, Outputs: []string{"scores"}},
				{Kind: KernelOpReturn, Op: "return", Outputs: []string{"scores"}},
			},
			Variants: []KernelVariant{
				{Backend: BackendCUDA, Entry: "cosine_cuda", Source: "extern \"C\" __global__ void cosine_cuda() {}"},
				{Backend: BackendMetal, Entry: "cosine_metal", Source: "kernel void cosine_metal() {}"},
			},
		},
	}
	module.Steps = []Step{
		{Entry: "rerank_candidates_packed", Kind: StepLaunchKernel, Name: "cosine", Kernel: "cosine", Inputs: []string{"query", "docs"}, Outputs: []string{"scores"}},
		{Entry: "rerank_candidates_packed", Kind: StepTopK, Name: "topk", Inputs: []string{"scores"}, Outputs: []string{"top_indices"}, Attributes: map[string]string{"k": "2"}},
		{Entry: "rerank_candidates_packed", Kind: StepGather, Name: "gather_ids", Inputs: []string{"candidate_ids", "top_indices"}, Outputs: []string{"top_candidate_ids"}},
		{Entry: "rerank_candidates_packed", Kind: StepGather, Name: "gather_scores", Inputs: []string{"scores", "top_indices"}, Outputs: []string{"top_scores"}},
		{Entry: "rerank_candidates_packed", Kind: StepGather, Name: "gather_docs", Inputs: []string{"docs", "top_indices"}, Outputs: []string{"top_docs"}},
		{Entry: "rerank_candidates_packed", Kind: StepPack, Name: "pack_candidates", Inputs: []string{"top_candidate_ids", "top_scores", "top_docs"}, Outputs: []string{"candidates"}},
		{Entry: "rerank_candidates_packed", Kind: StepReturn, Outputs: []string{"candidates"}},
	}

	if err := module.Validate(); err != nil {
		t.Fatalf("validate candidate pack: %v", err)
	}
}
