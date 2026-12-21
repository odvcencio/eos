//go:build (linux || windows) && cgo

package vulkan

/*
#include "matmul.h"
*/
import "C"

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"os"
	"unsafe"

	eosartifact "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/eos/runtime/backends/internal/portable"
)

//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o decoder.spv decoder.comp
//go:generate glslangValidator -V --target-env vulkan1.1 -Os -o decoder_subgroup.spv decoder_subgroup.comp
//go:embed decoder.spv
var decoderSPIRV []byte

//go:embed decoder_subgroup.spv
var decoderSubgroupSPIRV []byte

type decoderDevice struct {
	native *C.vkmm_device
	limits C.vkmm_limits
}

type decoderBuffer struct {
	device *decoderDevice
	ptr    *C.vkmm_buffer
}

func init() {
	backend.RegisterPortableDecoder(eosartifact.BackendVulkan, newDecoder)
}

func newDecoder(cfg backend.FastDecoderConfig, embed backend.FastDecoderLinearWeight, layers []backend.FastDecoderLayerWeights, norm []float32, head backend.FastDecoderLinearWeight) (backend.PortableDecoder, error) {
	d := &decoderDevice{}
	var failure C.vkmm_error
	if C.vkmm_open((*C.uint32_t)(&matmulSPIRV[0]), C.size_t(len(matmulSPIRV)*4), &d.native, &d.limits, &failure) != 0 {
		return nil, vkError(&failure)
	}
	if d.native == nil {
		return nil, fmt.Errorf("no Vulkan decoder compute device")
	}
	if !isHardwareGPU(d.limits.device_type) {
		d.Close()
		return nil, fmt.Errorf("Vulkan decoder requires a hardware GPU")
	}
	spv := decoderSPIRV
	if d.limits.has_subgroup_arith != 0 && os.Getenv("EOS_VULKAN_NO_SUBGROUPS") != "1" && len(decoderSubgroupSPIRV) >= 20 {
		spv = decoderSubgroupSPIRV
	}
	code := make([]uint32, len(spv)/4)
	if _, err := binary.Decode(spv, binary.LittleEndian, code); err != nil {
		d.Close()
		return nil, fmt.Errorf("invalid Vulkan decoder shader: %w", err)
	}
	if C.vkmm_enable_decoder(d.native, (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(code))), C.size_t(len(spv)), &failure) != 0 {
		if spv != nil && len(spv) == len(decoderSubgroupSPIRV) && len(decoderSPIRV) >= 20 {
			// Fallback to baseline decoder SPIR-V if driver rejects subgroup module.
			baseCode := make([]uint32, len(decoderSPIRV)/4)
			if _, err := binary.Decode(decoderSPIRV, binary.LittleEndian, baseCode); err != nil {
				d.Close()
				return nil, fmt.Errorf("invalid Vulkan decoder shader: %w", err)
			}
			if C.vkmm_enable_decoder(d.native, (*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(baseCode))), C.size_t(len(decoderSPIRV)), &failure) != 0 {
				d.Close()
				return nil, vkError(&failure)
			}
		} else {
			d.Close()
			return nil, vkError(&failure)
		}
	}
	return portable.New(d, cfg, embed, layers, norm, head)
}

func (d *decoderDevice) Upload(data []byte) (portable.Buffer, error) {
	return d.alloc(len(data), unsafe.Pointer(unsafe.SliceData(data)))
}

func (d *decoderDevice) Allocate(size int) (portable.Buffer, error) {
	return d.alloc(size, nil)
}

func (d *decoderDevice) alloc(size int, data unsafe.Pointer) (portable.Buffer, error) {
	if size <= 0 || uint64(size) > uint64(d.limits.max_buffer_bytes) {
		return nil, fmt.Errorf("Vulkan decoder buffer size %d exceeds device range %d", size, d.limits.max_buffer_bytes)
	}
	b := &decoderBuffer{device: d}
	var failure C.vkmm_error
	if C.vkmm_alloc_device(d.native, C.size_t(size), data, &b.ptr, &failure) != 0 {
		return nil, vkError(&failure)
	}
	return b, nil
}

func (b *decoderBuffer) Close() { C.vkmm_free(b.device.native, b.ptr) }
func (d *decoderDevice) Close() { C.vkmm_close(d.native) }

func (d *decoderDevice) Execute(groups []portable.Group, commands []portable.Dispatch, outputOffset uint32, out []float32) error {
	for _, step := range commands {
		if step.X > uint32(d.limits.max_groups[0]) || step.Y > uint32(d.limits.max_groups[1]) {
			return fmt.Errorf("Vulkan decoder grid %dx%d exceeds device dispatch limits", step.X, step.Y)
		}
	}
	sets := make([]C.vkmm_decoder_group, len(groups))
	for i, group := range groups {
		sets[i] = C.vkmm_decoder_group{weights: group.Weights.(*decoderBuffer).ptr,
			scratch: group.Scratch.(*decoderBuffer).ptr, kv: group.KV.(*decoderBuffer).ptr}
	}
	var failure C.vkmm_error
	if C.vkmm_run_decoder(d.native, unsafe.SliceData(sets), C.uint32_t(len(sets)), (*C.eos_decoder_dispatch)(unsafe.Pointer(unsafe.SliceData(commands))),
		C.size_t(len(commands)), C.size_t(outputOffset)*4, C.size_t(len(out))*4, (*C.float)(unsafe.Pointer(unsafe.SliceData(out))), &failure) != 0 {
		return vkError(&failure)
	}
	return nil
}
