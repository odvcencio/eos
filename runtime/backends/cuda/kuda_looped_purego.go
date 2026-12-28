//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"math"
	"unsafe"
)

//go:generate go run kuda/generate.go
//go:embed kuda_looped.ptx.gz
var kudaLoopedPTX []byte

// The workspace owns one module, shared by training and inference. Resolve
// functions before graph capture so replay never depends on a lazy lookup.
type kudaLooped struct {
	kv                                  kudaKVKernels
	enabled                             bool
	module                              uintptr
	sconv2, sconv4, adamW               uintptr
	q4Group, q4, q4Batch, f32Group, f32 uintptr
	q4Gate, q4Indexed                   uintptr
	rms4Group, rms4                     uintptr
	copyGroup, fillGroup, advance       uintptr
	biasGroup                           uintptr
	loraF32, loraBF16, loraQ4           kudaLoRAKernels
	mix2, mix4                          uintptr
	standalone                          bool
}

// Callers hold r.mu with the workspace's CUDA context current.
func (r *RoutedQ4) loadKudaLooped() error {
	if !r.kuda.enabled || r.kuda.module != 0 {
		return nil
	}
	k := kudaLooped{enabled: true, standalone: r.kuda.standalone}
	if err := routedCUDAError("load Kuda looped PTX", loadPTXGZ(r.d.load, &k.module, kudaLoopedPTX)); err != nil {
		return err
	}
	for _, f := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_sconv2_add", &k.sconv2},
		{"eos_sconv4_add", &k.sconv4},
		{"eos_moe_sconv2_add", &k.mix2},
		{"eos_moe_sconv4_add", &k.mix4},
		{"eos_adamw", &k.adamW},
		{"eos_q4_matvec_grouped", &k.q4Group},
		{"eos_q4_matvec", &k.q4},
		{"eos_q4_matvec_batch", &k.q4Batch},
		{"eos_q4_gate_indexed", &k.q4Gate},
		{"eos_q4_matvec_indexed", &k.q4Indexed},
		{"eos_f32_matvec_grouped", &k.f32Group},
		{"eos_f32_matvec", &k.f32},
		{"eos_rms4_grouped", &k.rms4Group},
		{"eos_rms4", &k.rms4},
		{"eos_copy_words_grouped", &k.copyGroup},
		{"eos_fill_words_grouped", &k.fillGroup},
		{"eos_advance", &k.advance},
		{"eos_router_bias_grouped", &k.biasGroup},
		{"eos_lora_input_block_grouped", &k.loraF32.input},
		{"eos_lora_output_grouped", &k.loraF32.output},
		{"eos_lora_input_bf16_block_grouped", &k.loraBF16.input},
		{"eos_lora_output_bf16_grouped", &k.loraBF16.output},
		{"eos_lora_input_q4_block_grouped", &k.loraQ4.input},
		{"eos_lora_output_q4_grouped", &k.loraQ4.output},
		{"eos_kv_dynamic1_rows_grouped", &k.kv.dynamic1},
		{"eos_kv_dynamic2_rows_grouped", &k.kv.dynamic2},
		{"eos_kv_dynamic4_rows_grouped", &k.kv.dynamic4},
		{"eos_kv_static2_rows_grouped", &k.kv.static2},
		{"eos_kv_static4_rows_grouped", &k.kv.static4},
	} {
		if err := routedCUDAError(f.name, r.d.function(f.fn, k.module, f.name)); err != nil {
			return errors.Join(err, routedCUDAError("unload partial Kuda module", r.d.unload(k.module)))
		}
	}
	r.kuda = k
	return nil
}

// The trace records the pre-add value. Preserve it and use the original
// pair of launches when requested or when the convolution has another width.
func (ld *residentLoopedDevice) launchSConvAdd(x, w, state, residual, tmp, out uint64, channels, kernel int, trace bool) error {
	r := ld.model.r
	var fn uintptr
	if !trace && w != 0 {
		switch kernel {
		case 2:
			fn = r.kuda.sconv2
		case 4:
			fn = r.kuda.sconv4
		}
	}
	if fn == 0 {
		if err := ld.launchStaticSConv(x, w, state, tmp, channels, kernel); err != nil {
			return err
		}
		return ld.launchVecAdd(residual, tmp, out, channels)
	}
	if x == 0 || state == 0 || residual == 0 || out == 0 {
		return errors.New("Kuda convolution needs input, history, residual and output buffers")
	}
	n := uint32(channels)
	scale := float32(1) / float32(math.Sqrt(float64(kernel+1)))
	err := r.gpuLaunch(fn, (channels+255)/256, 1, 256,
		unsafe.Pointer(&x), unsafe.Pointer(&w), unsafe.Pointer(&state),
		unsafe.Pointer(&residual), unsafe.Pointer(&out), unsafe.Pointer(&scale), unsafe.Pointer(&n))
	if err == nil {
		r.stats.KudaSConv = true
	}
	return err
}

// The Kuda optimizer uses the same scratch buffers and ABI as the CUDA
// optimizer. It can run independently of the LoRA kernels.
func (m *ResidentExperts) adamWKernelLocked() (*loopedTrainDevice, uintptr, error) {
	r := m.r
	if !r.kuda.enabled {
		td, err := m.ensureLoopedTrainLocked()
		if err != nil {
			return nil, 0, err
		}
		return td, td.kAdamW, nil
	}
	if err := r.loadKudaLooped(); err != nil {
		return nil, 0, err
	}
	return m.loopedTrainBuffersLocked(), r.kuda.adamW, nil
}
