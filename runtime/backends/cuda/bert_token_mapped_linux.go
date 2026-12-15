//go:build linux && cgo

package cuda

/*
#cgo CFLAGS: -I/usr/local/cuda/include
#include <string.h>
#include "eos_cuda_abi.h"

// Keep the driver context current for this whole operation even if the Go
// caller changes threads between cgo calls. No Go memory is registered.
static CUresult eosBERTMapTable(EosCudaRuntime* rt, const void* src, size_t n,
                                void** host, CUdeviceptr* device) {
	CUresult err = cuCtxSetCurrent(rt->ctx);
	if (err != CUDA_SUCCESS) return err;
	err = cuMemHostAlloc(host, n, CU_MEMHOSTALLOC_DEVICEMAP);
	if (err != CUDA_SUCCESS) return err;
	err = cuMemHostGetDevicePointer(device, *host, 0);
	if (err != CUDA_SUCCESS) {
		cuMemFreeHost(*host);
		*host = NULL;
		return err;
	}
	memcpy(*host, src, n);
	return CUDA_SUCCESS;
}

static void eosBERTUnmapTable(EosCudaRuntime* rt, void* host) {
	cuCtxSetCurrent(rt->ctx);
	cuMemFreeHost(host);
}
*/
import "C"

import (
	"fmt"
	"unsafe"
)

func (rt *deviceRuntime) mapBERTTable(src unsafe.Pointer, size int) (unsafe.Pointer, uint64, error) {
	var host unsafe.Pointer
	var ptr C.CUdeviceptr
	if res := C.eosBERTMapTable(rt.ptr, src, C.size_t(size), &host, &ptr); res != C.CUDA_SUCCESS {
		return nil, 0, fmt.Errorf("cuda: mapping %d bytes of BERT token weights failed (driver result %d)", size, int(res))
	}
	return host, uint64(ptr), nil
}

func (rt *deviceRuntime) unmapBERTTable(host unsafe.Pointer) {
	C.eosBERTUnmapTable(rt.ptr, host)
}
