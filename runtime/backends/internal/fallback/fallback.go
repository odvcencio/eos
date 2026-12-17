package fallback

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
}

// KernelOverride can promote a kernel while preserving the host fallback for
// operators and tensor layouts it does not handle.
type KernelOverride func(context.Context, eosartifact.Kernel, []*backend.Tensor) (backend.KernelDispatchResult, bool, error)

// Backend loads symbolic plans with optional native dispatch and host fallbacks.
type Backend struct {
	kind          eosartifact.BackendKind
	label         string
	mu            sync.Mutex
	loadCache     map[string]cachedLoad
	cacheHits     int
	cacheMisses   int
	kernel        KernelOverride
	step          backend.StepDispatcher
	requireDevice bool
}

func New(kind eosartifact.BackendKind, label string) *Backend {
	return NewWithDispatch(kind, label, nil, nil)
}

// NewWithDispatch keeps the normal plan loader and enables selected native ops.
func NewWithDispatch(kind eosartifact.BackendKind, label string, kernel KernelOverride, step backend.StepDispatcher) *Backend {
	return &Backend{kind: kind, label: label, loadCache: map[string]cachedLoad{}, kernel: kernel, step: step}
}

func (b *Backend) SetRequireDeviceExecution(require bool) {
	if b == nil {
		return
	}
	b.mu.Lock()
	b.requireDevice = require
	b.mu.Unlock()
}

func (b *Backend) requireDeviceExecution() bool {
	if b == nil {
		return os.Getenv("EOS_REQUIRE_DEVICE_EXECUTION") == "1"
	}
	b.mu.Lock()
	required := b.requireDevice
	b.mu.Unlock()
	return required || os.Getenv("EOS_REQUIRE_DEVICE_EXECUTION") == "1"
}
func (b *Backend) Kind() eosartifact.BackendKind {
	if b == nil {
		return ""
	}
	return b.kind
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
	return b != nil && mod != nil && mod.SupportsBackend(b.kind)
}

func (b *Backend) Load(ctx context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding) (backend.Executor, error) {
	return b.load(ctx, mod, weights, "")
}

func (b *Backend) LoadWithCacheKey(ctx context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding, cacheKey string) (backend.Executor, error) {
	return b.load(ctx, mod, weights, cacheKey)
}

func (b *Backend) load(_ context.Context, mod *eosartifact.Module, weights map[string]backend.WeightBinding, cacheKey string) (backend.Executor, error) {
	if b == nil {
		return nil, fmt.Errorf("nil fallback backend")
	}
	if cacheKey != "" {
		if cached, ok := b.cachedLoad(cacheKey); ok {
			return &executor{kind: b.kind, label: b.label, module: mod, weights: weights, compiled: cached.compiled, native: cached.native, kernel: b.kernel, step: b.step, requireDevice: b.requireDevice}, nil
		}
	}
	compiled, err := backend.CompileVariants(mod, b.kind)
	if err != nil {
		return nil, err
	}
	native := map[string]backend.NativeKernelProgram{}
	for _, kernel := range mod.Kernels {
		prog, err := backend.CompileNativeKernelProgram(b.kind, kernel, compiled[kernel.Name])
		if err != nil {
			return nil, err
		}
		if prog.LaunchConfig == nil {
			prog.LaunchConfig = map[string]any{}
		}
		prog.LaunchConfig["device_execution"] = false
		prog.LaunchConfig["execution_mode"] = "host_fallback"
		prog.LaunchConfig["fallback_reason"] = "device_runtime_not_implemented"
		native[kernel.Name] = prog
	}
	if cacheKey != "" {
		b.storeCachedLoad(cacheKey, cachedLoad{compiled: compiled, native: native})
	}
	return &executor{kind: b.kind, label: b.label, module: mod, weights: weights, compiled: compiled, native: native, kernel: b.kernel, step: b.step, requireDevice: b.requireDevice}, nil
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
	kind          eosartifact.BackendKind
	label         string
	module        *eosartifact.Module
	weights       map[string]backend.WeightBinding
	compiled      map[string]backend.CompiledKernel
	native        map[string]backend.NativeKernelProgram
	kernel        KernelOverride
	step          backend.StepDispatcher
	requireDevice bool
}

func (e *executor) Backend() eosartifact.BackendKind {
	return e.kind
}

func (e *executor) Run(ctx context.Context, req backend.Request) (backend.Result, error) {
	return backend.ExecuteSymbolic(ctx, e.module, e.weights, e.compiled, e.dispatchKernel, e.dispatchStep, e.kind, req)
}

func (e *executor) dispatchKernel(ctx context.Context, kernel eosartifact.Kernel, inputs []*backend.Tensor) (backend.KernelDispatchResult, error) {
	if e.requireDevice || os.Getenv("EOS_REQUIRE_DEVICE_EXECUTION") == "1" {
		return backend.KernelDispatchResult{}, fmt.Errorf("%s backend: %w (host fallback disabled)", e.label, ErrDeviceExecutionUnavailable)
	}
	if e.kernel != nil {
		if result, handled, err := e.kernel(ctx, kernel, inputs); handled || err != nil {
			return result, err
		}
	}
	prog, ok := e.native[kernel.Name]
	if !ok {
		return backend.KernelDispatchResult{}, fmt.Errorf("%s kernel %q is not compiled", e.label, kernel.Name)
	}
	meta := cloneLaunchConfig(prog.LaunchConfig)
	meta["device_execution"] = false
	meta["execution_mode"] = "host_fallback"
	meta["fallback_reason"] = "device_runtime_not_implemented"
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

func (e *executor) dispatchStep(ctx context.Context, step eosartifact.Step, output eosartifact.ValueType, inputs []*backend.Tensor) (backend.StepDispatchResult, bool, error) {
	if e.requireDevice || os.Getenv("EOS_REQUIRE_DEVICE_EXECUTION") == "1" {
		return backend.StepDispatchResult{}, false, fmt.Errorf("%s backend: %w (host fallback disabled)", e.label, ErrDeviceExecutionUnavailable)
	}
	if e.step != nil {
		return e.step(ctx, step, output, inputs)
	}
	return backend.StepDispatchResult{}, false, nil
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
