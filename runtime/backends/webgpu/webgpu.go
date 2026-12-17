package webgpu

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

var ErrDeviceExecutionUnavailable = errors.New("device execution unavailable")

type cachedLoad struct {
	compiled map[string]backend.CompiledKernel
	native   map[string]backend.NativeKernelProgram
	device   *deviceRuntime
}

// Backend is the WebGPU backend surface. Kernel sources and launch plans are
// selected here; until a browser/device binding is attached, numerical
// execution uses the shared reference implementation and records that fact in
// step metadata.
type Backend struct {
	mu             sync.Mutex
	loadCache      map[string]cachedLoad
	cacheHits      int
	cacheMisses    int
	externalDevice any // an externally-owned GPU device to adopt, or nil
	requireDevice  bool
}

// New returns the WebGPU backend surface.
func New() *Backend {
	return &Backend{loadCache: map[string]cachedLoad{}}
}

func (b *Backend) SetRequireDeviceExecution(require bool) {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.requireDevice = require
	b.mu.Unlock()
}

// SetExternalDevice adopts an externally-owned WebGPU device (a syscall/js
// GPUDevice value on wasm, e.g. from GoSX's jsgpu.Device.NativeDevice()) so
// Eos inference shares the renderer's device instead of requesting its own.
// Pass nil to clear. Takes effect on the next uncached Load.
func (b *Backend) SetExternalDevice(handle any) {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.externalDevice = handle
	b.mu.Unlock()
}

var _ backend.DeviceInjector = (*Backend)(nil)

func (b *Backend) Kind() eosartifact.BackendKind {
	return eosartifact.BackendWebGPU
}

func (b *Backend) Capabilities() []string {
	return []string{
		eosartifact.CapabilityCandidatePack,
		eosartifact.CapabilityKVCache,
		eosartifact.CapabilityMaskedMeanPool,
		eosartifact.CapabilityHostFallback,
		eosartifact.CapabilityImageOps,
		eosartifact.CapabilityTrainingLosses,
		eosartifact.CapabilityTurboQuant,
		eosartifact.CapabilitySparseAttention,
	}
}

func (b *Backend) CanLoad(mod *eosartifact.Module) bool {
	return b != nil && mod != nil && mod.SupportsBackend(eosartifact.BackendWebGPU)
}

func (b *Backend) Load(ctx context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding) (backend.Executor, error) {
	return b.load(ctx, mod, weights, "")
}

func (b *Backend) LoadWithCacheKey(ctx context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding, cacheKey string) (backend.Executor, error) {
	return b.load(ctx, mod, weights, cacheKey)
}

func (b *Backend) load(ctx context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding, cacheKey string) (backend.Executor, error) {
	if b == nil {
		return nil, fmt.Errorf("nil WebGPU backend")
	}
	if cacheKey != "" {
		if cached, ok := b.cachedLoad(cacheKey); ok {
			return &executor{module: mod, weights: weights, compiled: cached.compiled, native: cached.native, device: cached.device, requireDevice: b.requireDevice}, nil
		}
	}
	compiled, err := backend.CompileVariants(mod, eosartifact.BackendWebGPU)
	if err != nil {
		return nil, err
	}
	var device *deviceRuntime
	if b.externalDevice != nil {
		device, err = adoptDeviceRuntime(b.externalDevice)
	} else {
		device, err = newDeviceRuntime(ctx)
	}
	if err != nil {
		return nil, err
	}
	native := map[string]backend.NativeKernelProgram{}
	for _, kernel := range mod.Kernels {
		prog, err := backend.CompileNativeKernelProgram(eosartifact.BackendWebGPU, kernel, compiled[kernel.Name])
		if err != nil {
			return nil, err
		}
		if prog.LaunchConfig == nil {
			prog.LaunchConfig = map[string]any{}
		}
		prog.LaunchConfig["device_execution"] = false
		prog.LaunchConfig["execution_mode"] = "host_fallback"
		prog.LaunchConfig["fallback_reason"] = "webgpu_device_runtime_not_bound"
		native[kernel.Name] = prog
	}
	if cacheKey != "" {
		b.storeCachedLoad(cacheKey, cachedLoad{compiled: compiled, native: native, device: device})
	}
	return &executor{module: mod, weights: weights, compiled: compiled, native: native, device: device, requireDevice: b.requireDevice}, nil
}

func (b *Backend) cachedLoad(cacheKey string) (cachedLoad, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	cached, ok := b.loadCache[cacheKey]
	if ok {
		b.cacheHits++
	} else {
		b.cacheMisses++
	}
	return cached, ok
}

func (b *Backend) storeCachedLoad(cacheKey string, cached cachedLoad) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.loadCache[cacheKey] = cached
}

type executor struct {
	module        *eosartifact.Module
	weights       map[string]backend.WeightBinding
	compiled      map[string]backend.CompiledKernel
	native        map[string]backend.NativeKernelProgram
	device        *deviceRuntime
	requireDevice bool
}

func (e *executor) strictDeviceRequired() bool {
	return e.requireDevice || os.Getenv("EOS_REQUIRE_DEVICE_EXECUTION") == "1"
}

func (e *executor) Backend() eosartifact.BackendKind {
	return eosartifact.BackendWebGPU
}

func (e *executor) Run(ctx context.Context, req backend.Request) (backend.Result, error) {
	return backend.ExecuteSymbolic(ctx, e.module, e.weights, e.compiled, e.dispatchKernel, e.dispatchStep, eosartifact.BackendWebGPU, req)
}

func (e *executor) dispatchKernel(_ context.Context, kernel eosartifact.Kernel, inputs []*backend.Tensor) (backend.KernelDispatchResult, error) {
	if e.strictDeviceRequired() {
		return backend.KernelDispatchResult{}, fmt.Errorf("WebGPU backend: %w (host fallback disabled)", ErrDeviceExecutionUnavailable)
	}
	prog, ok := e.native[kernel.Name]
	if !ok {
		return backend.KernelDispatchResult{}, fmt.Errorf("WebGPU kernel %q is not compiled", kernel.Name)
	}
	meta := cloneLaunchConfig(prog.LaunchConfig)
	meta["device_execution"] = false
	meta["execution_mode"] = "host_fallback"
	meta["fallback_reason"] = "webgpu_device_runtime_not_bound"
	out, err := prog.Fallback(inputs)
	if err != nil {
		return backend.KernelDispatchResult{}, err
	}
	return backend.KernelDispatchResult{
		Outputs:      out,
		VariantEntry: prog.Compiled.Entry,
		SourceHash:   prog.Compiled.SourceHash,
		Metadata:     meta,
	}, nil
}

func (e *executor) dispatchStep(ctx context.Context, step eosartifact.Step, _ eosartifact.ValueType, inputs []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	if e.device == nil && e.strictDeviceRequired() {
		return backend.StepDispatchResult{}, false, fmt.Errorf("WebGPU backend: %w (host fallback disabled)", ErrDeviceExecutionUnavailable)
	}
	kernel, ok := BuiltinForStep(step.Kind)
	if !ok {
		return backend.StepDispatchResult{}, false, nil
	}
	if e.device != nil {
		result, handled, err := e.device.dispatchStep(ctx, step, inputs)
		if err != nil || handled {
			return result, handled, err
		}
		if e.strictDeviceRequired() {
			return backend.StepDispatchResult{}, false, fmt.Errorf("WebGPU backend: %w (host fallback disabled)", ErrDeviceExecutionUnavailable)
		}
	}
	out, ok, err := runBuiltinReference(step, inputs)
	if err != nil || !ok {
		return backend.StepDispatchResult{}, ok, err
	}
	return backend.StepDispatchResult{
		Outputs:      out,
		VariantEntry: kernel.Entry,
		SourceHash:   kernel.SourceHash(),
		Metadata:     kernel.Metadata(),
	}, true, nil
}

func runBuiltinReference(step eosartifact.Step, inputs []*backend.Tensor) ([]*backend.Tensor, bool, error) {
	switch step.Kind {
	case eosartifact.StepConv2D:
		if len(inputs) < 2 || len(inputs) > 3 || inputs[0] == nil || inputs[1] == nil {
			return nil, false, nil
		}
		var bias *backend.Tensor
		if len(inputs) == 3 {
			bias = inputs[2]
		}
		out, err := backend.Conv2DReference(inputs[0], inputs[1], bias, step.Attributes)
		return []*backend.Tensor{out}, true, err
	case eosartifact.StepConv2DTrans:
		if len(inputs) < 2 || len(inputs) > 3 || inputs[0] == nil || inputs[1] == nil {
			return nil, false, nil
		}
		var bias *backend.Tensor
		if len(inputs) == 3 {
			bias = inputs[2]
		}
		out, err := backend.Conv2DTransposeReference(inputs[0], inputs[1], bias, step.Attributes)
		return []*backend.Tensor{out}, true, err
	case eosartifact.StepGDN, eosartifact.StepIGDN:
		if len(inputs) < 1 || len(inputs) > 3 || inputs[0] == nil {
			return nil, false, nil
		}
		var beta, gamma *backend.Tensor
		if len(inputs) > 1 {
			beta = inputs[1]
		}
		if len(inputs) > 2 {
			gamma = inputs[2]
		}
		out, err := backend.GDNReference(inputs[0], beta, gamma, step.Kind == eosartifact.StepIGDN)
		return []*backend.Tensor{out}, true, err
	case eosartifact.StepTurboQDecode:
		if len(inputs) != 2 || inputs[0] == nil || inputs[1] == nil {
			return nil, false, nil
		}
		out, err := backend.TurboQuantDecodeReference(inputs[0], inputs[1], step.Attributes)
		return []*backend.Tensor{out}, true, err
	default:
		return nil, false, nil
	}
}

func cloneLaunchConfig(in map[string]any) map[string]any {
	if len(in) == 0 {
		return map[string]any{}
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}
