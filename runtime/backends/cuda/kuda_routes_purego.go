//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	_ "embed"
	"errors"
	"unsafe"
)

//go:embed kuda_routes.ptx.gz
var kudaRoutesPTX []byte

type kudaRoutes struct {
	module, sigmoid, softmax uintptr
}

// A warp can retain up to eight candidates per lane and one selected
// index per lane. Leave tiny routers on the existing path unless the
// caller explicitly requests all supported kernels.
func (r *RoutedQ4) useKudaRoutes(experts, k int) bool {
	return r.kuda.enabled && experts <= 256 && k > 0 && k <= 32 && k <= experts &&
		(experts >= 32 || r.kuda.standalone)
}

// Resolve both entries before graph capture. The workspace owns the
// module and unloads it after releasing its CUDA graphs.
func (r *RoutedQ4) loadKudaRoutes(experts, topK int) error {
	if !r.useKudaRoutes(experts, topK) || r.routes.module != 0 {
		return nil
	}
	var k kudaRoutes
	if err := routedCUDAError("load Kuda routes PTX", loadPTXGZ(r.d.load, &k.module, kudaRoutesPTX)); err != nil {
		return err
	}
	for _, entry := range []struct {
		name string
		fn   *uintptr
	}{
		{"eos_route_sigmoid", &k.sigmoid},
		{"eos_route_softmax", &k.softmax},
	} {
		if err := routedCUDAError(entry.name, r.d.function(entry.fn, k.module, entry.name)); err != nil {
			return errors.Join(err, routedCUDAError("unload partial Kuda routes module", r.d.unload(k.module)))
		}
	}
	r.routes = k
	return nil
}

// The optional bias changes selection order only. Both the IDs and the
// normalized, unbiased scores stay on the expert stream.
func (ld *residentLoopedDevice) launchKudaRoutes(logits, bias uint64) error {
	r := ld.model.r
	fn := r.routes.sigmoid
	if ld.isSoftmax {
		fn = r.routes.softmax
	}
	ids, weights := ld.model.ids, r.coef
	n, k, scale := uint32(ld.numExperts), uint32(ld.topK), ld.routeScale
	if err := r.gpuLaunch(fn, 1, 1, 32, unsafe.Pointer(&logits), unsafe.Pointer(&bias),
		unsafe.Pointer(&ids), unsafe.Pointer(&weights), unsafe.Pointer(&scale),
		unsafe.Pointer(&n), unsafe.Pointer(&k)); err != nil {
		return err
	}
	r.stats.KudaRouter = true
	return nil
}
