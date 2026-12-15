//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"time"
	"unsafe"

	"m31labs.dev/eos/runtime/backend"
)

type residentIndexedKV struct {
	keys, values    uint64
	idxKeys, idxSum uint64
	position        int
}

type residentIndexedDecode struct {
	allocation      uint64
	bytes, capacity int
	kvFormat        backend.RecurrentMoEKVFormat
	kvRowBytes      int
	planeBytes      int
	fp16KV          bool
	idxAlloc        uint64
	idxBytes        int
	idxKeysBytes    int
	idxSumBytes     int
	layerIDs        []int
	layers          []residentIndexedKV
}

func quantizeHostKVQ8(src []float32, width int) []byte {
	heads := len(src) / width
	headBytes := backend.RecurrentMoEKVQ8.HeadBytes(width)
	out := make([]byte, heads*headBytes)
	groups := width / 64
	for h := range heads {
		in := src[h*width : (h+1)*width]
		dst := out[h*headBytes : (h+1)*headBytes]
		for g := range groups {
			var gmax float32
			for i := range 64 {
				v := float32(math.Abs(float64(in[g*64+i])))
				if v > gmax {
					gmax = v
				}
			}
			scH := float32ToFloat16(gmax / 127.0)
			binary.LittleEndian.PutUint16(dst[width+2*g:], scH)
			scF := float16ToFloat32(scH)
			var inv float32
			if scF > 0 {
				inv = 1.0 / scF
			}
			for i := range 64 {
				q := int(math.Round(float64(in[g*64+i] * inv)))
				if q < -127 {
					q = -127
				} else if q > 127 {
					q = 127
				}
				dst[g*64+i] = byte(int8(q))
			}
		}
	}
	return out
}

func quantizeHostKVQ4(src []float32, width int) []byte {
	heads := len(src) / width
	headBytes := backend.RecurrentMoEKVQ4.HeadBytes(width)
	out := make([]byte, heads*headBytes)
	groups := width / 64
	for h := range heads {
		in := src[h*width : (h+1)*width]
		dst := out[h*headBytes : (h+1)*headBytes]
		for g := range groups {
			gmin, gmax := in[g*64], in[g*64]
			for i := 1; i < 64; i++ {
				v := in[g*64+i]
				if v < gmin {
					gmin = v
				}
				if v > gmax {
					gmax = v
				}
			}
			minH := float32ToFloat16(gmin)
			minF := float16ToFloat32(minH)
			scH := float32ToFloat16((gmax - minF) / 15.0)
			scF := float16ToFloat32(scH)
			binary.LittleEndian.PutUint16(dst[width/2+4*g:], minH)
			binary.LittleEndian.PutUint16(dst[width/2+4*g+2:], scH)
			var inv float32
			if scF > 0 {
				inv = 1.0 / scF
			}
			for i := 0; i < 64; i += 2 {
				q0 := max(0, min(15, int(math.Round(float64((in[g*64+i]-minF)*inv)))))
				q1 := max(0, min(15, int(math.Round(float64((in[g*64+i+1]-minF)*inv)))))
				dst[(g*64+i)/2] = byte(q0 | (q1 << 4))
			}
		}
	}
	return out
}

func float16ToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= 0x3ff
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
	if exp == 31 {
		return math.Float32frombits(sign | (0xff << 23) | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

func (s *deltaNetDecodeSession) LoadIndexedAttentionContext(boundaries []backend.IndexedAttentionBoundary, capacity int) (bool, error) {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	a := s.model.indexed
	if r.lib == 0 || s.failed || s.allocation == 0 || s.indexed != nil || a == nil || capacity < 1 || capacity > a.shape.maxVisible ||
		len(boundaries) == 0 || len(boundaries) > len(a.layers) {
		return false, fmt.Errorf("invalid resident indexed decode context")
	}
	stride := a.shape.stride()
	kvFmt := s.model.kvFormat
	if kvFmt == "" {
		kvFmt = backend.RecurrentMoEKVFP32
	}
	if kvFmt == backend.RecurrentMoEKVFP32 && s.model.fp16KV {
		kvFmt = backend.RecurrentMoEKVFP16
	}
	kvRowBytes := a.shape.kvHeads * kvFmt.HeadBytes(a.shape.width)
	planeBytes := align16Bytes(capacity * kvRowBytes)
	layerBytes := 2 * planeBytes
	layerIDs := make([]int, len(boundaries))
	cache := &residentIndexedDecode{
		capacity:   capacity,
		bytes:      len(boundaries) * layerBytes,
		kvFormat:   kvFmt,
		kvRowBytes: kvRowBytes,
		planeBytes: planeBytes,
		fp16KV:     kvFmt == backend.RecurrentMoEKVFP16,
		layerIDs:   layerIDs,
		layers:     make([]residentIndexedKV, len(a.layers)),
	}
	seen := make([]bool, len(a.layers))
	for i, b := range boundaries {
		if b.Layer < 0 || b.Layer >= len(a.layers) || a.layers[b.Layer].q == 0 || seen[b.Layer] ||
			len(b.Keys) != len(b.Values) || len(b.Keys)%stride != 0 || len(b.Keys)/stride >= capacity {
			return false, fmt.Errorf("invalid resident indexed decode boundary")
		}
		seen[b.Layer] = true
		layerIDs[i] = b.Layer
	}
	var idxKeysBytes, idxSumBytes, idxStride int
	if a.sparseIndexer && a.idxBlock > 0 && a.idxWidth > 0 {
		maxBlocks := max(1, capacity/a.idxBlock)
		idxKeysBytes = align16Bytes(maxBlocks * a.idxWidth * 2)
		idxSumBytes = align16Bytes(4 * a.idxWidth)
		idxStride = idxKeysBytes + idxSumBytes
		cache.idxKeysBytes = idxKeysBytes
		cache.idxSumBytes = idxSumBytes
		cache.idxBytes = len(boundaries) * idxStride
	}
	err := r.withContext(func() (err error) {
		const cudaOutOfMemory = 2
		code := r.d.alloc(&cache.allocation, uintptr(cache.bytes))
		if code == cudaOutOfMemory {
			return nil
		}
		if err = routedCUDAError("allocate indexed decode KV", code); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				if cache.idxAlloc != 0 {
					err = errors.Join(err, routedCUDAError("free incomplete indexed decode indexer state", r.d.free(cache.idxAlloc)))
				}
				err = errors.Join(err, routedCUDAError("free incomplete indexed decode KV", r.d.free(cache.allocation)))
			}
		}()
		if cache.idxBytes > 0 {
			code = r.d.alloc(&cache.idxAlloc, uintptr(cache.idxBytes))
			if code == cudaOutOfMemory {
				_ = r.d.free(cache.allocation)
				cache.allocation = 0
				return nil
			}
			if err = routedCUDAError("allocate indexed decode sparse indexer state", code); err != nil {
				return err
			}
			for i := range boundaries {
				sumAddr := cache.idxAlloc + uint64(i*idxStride+idxKeysBytes)
				if err = routedCUDAError("clear indexed decode indexer sum", r.d.memset32(sumAddr, 0, uintptr(idxSumBytes/4))); err != nil {
					return err
				}
			}
		}
		var uploaded uint64
		for i, b := range boundaries {
			keys := cache.allocation + uint64(i*layerBytes)
			values := keys + uint64(planeBytes)
			if len(b.Keys) > 0 {
				switch kvFmt {
				case backend.RecurrentMoEKVFP16:
					halfK := float32SliceToFP16(b.Keys)
					halfV := float32SliceToFP16(b.Values)
					if err = routedCUDAError("upload FP16 indexed decode keys", r.d.upload(keys, unsafe.Pointer(unsafe.SliceData(halfK)), uintptr(2*len(halfK)))); err != nil {
						return err
					}
					if err = routedCUDAError("upload FP16 indexed decode values", r.d.upload(values, unsafe.Pointer(unsafe.SliceData(halfV)), uintptr(2*len(halfV)))); err != nil {
						return err
					}
					uploaded += uint64(4 * len(b.Keys))
				case backend.RecurrentMoEKVQ8:
					qK := quantizeHostKVQ8(b.Keys, a.shape.width)
					qV := quantizeHostKVQ8(b.Values, a.shape.width)
					if err = routedCUDAError("upload Q8 indexed decode keys", r.d.upload(keys, unsafe.Pointer(&qK[0]), uintptr(len(qK)))); err != nil {
						return err
					}
					if err = routedCUDAError("upload Q8 indexed decode values", r.d.upload(values, unsafe.Pointer(&qV[0]), uintptr(len(qV)))); err != nil {
						return err
					}
					uploaded += uint64(len(qK) + len(qV))
				case backend.RecurrentMoEKVQ4:
					qK := quantizeHostKVQ4(b.Keys, a.shape.width)
					qV := quantizeHostKVQ4(b.Values, a.shape.width)
					if err = routedCUDAError("upload Q4 indexed decode keys", r.d.upload(keys, unsafe.Pointer(&qK[0]), uintptr(len(qK)))); err != nil {
						return err
					}
					if err = routedCUDAError("upload Q4 indexed decode values", r.d.upload(values, unsafe.Pointer(&qV[0]), uintptr(len(qV)))); err != nil {
						return err
					}
					uploaded += uint64(len(qK) + len(qV))
				default:
					if err = r.uploadPrefillVectors(prefillVector{&keys, b.Keys}, prefillVector{&values, b.Values}); err != nil {
						return err
					}
					uploaded += uint64(8 * len(b.Keys))
				}
			}
			var idxKeysAddr, idxSumAddr uint64
			if cache.idxAlloc != 0 {
				idxKeysAddr = cache.idxAlloc + uint64(i*idxStride)
				idxSumAddr = idxKeysAddr + uint64(idxKeysBytes)
			}
			cache.layers[b.Layer] = residentIndexedKV{
				keys: keys, values: values,
				idxKeys: idxKeysAddr, idxSum: idxSumAddr,
				position: len(b.Keys) / stride,
			}
		}
		r.allocations = append(r.allocations, cache.allocation)
		r.stats.TotalDeviceBufferBytes += uint64(cache.bytes)
		if cache.idxAlloc != 0 {
			r.allocations = append(r.allocations, cache.idxAlloc)
			r.stats.TotalDeviceBufferBytes += uint64(cache.idxBytes)
		}
		r.stats.IndexedDecodeKVBytesUploaded += uploaded
		s.indexed = cache
		return nil
	})
	return s.indexed != nil, err
}

func (s *deltaNetDecodeSession) KVCapacity() int {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if s.indexed == nil {
		return 0
	}
	return s.indexed.capacity
}

func (s *deltaNetDecodeSession) GrowKV(newCapacity int) error {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.failed || s.allocation == 0 {
		return fmt.Errorf("cannot grow KV on closed or failed CUDA session")
	}
	if s.indexed == nil || newCapacity <= s.indexed.capacity {
		return nil
	}
	return r.withContext(func() error {
		return s.growKVLocked(newCapacity)
	})
}

func (s *deltaNetDecodeSession) growKVLocked(newCapacity int) error {
	m := s.model
	r, a, cache := m.r, m.indexed, s.indexed
	if cache == nil || a == nil || newCapacity <= cache.capacity {
		return nil
	}
	if newCapacity > a.shape.maxVisible {
		return fmt.Errorf("CUDA GrowKV capacity %d exceeds maxVisible %d", newCapacity, a.shape.maxVisible)
	}
	newPlaneBytes := align16Bytes(newCapacity * cache.kvRowBytes)
	newLayerBytes := 2 * newPlaneBytes
	newKVBytes := len(cache.layerIDs) * newLayerBytes
	var newAlloc, newIdxAlloc uint64
	if err := routedCUDAError("allocate grown indexed KV", r.d.alloc(&newAlloc, uintptr(newKVBytes))); err != nil {
		return err
	}
	var newIdxKeysBytes, newIdxBytes, newIdxStride int
	hasIdx := cache.idxAlloc != 0 && a.idxBlock > 0 && a.idxWidth > 0
	if hasIdx {
		newBlocks := max(1, newCapacity/a.idxBlock)
		newIdxKeysBytes = align16Bytes(newBlocks * a.idxWidth * 2)
		newIdxStride = newIdxKeysBytes + cache.idxSumBytes
		newIdxBytes = len(cache.layerIDs) * newIdxStride
		if err := routedCUDAError("allocate grown indexer keys", r.d.alloc(&newIdxAlloc, uintptr(newIdxBytes))); err != nil {
			_ = r.d.free(newAlloc)
			return err
		}
	}
	rollback := func() {
		if newIdxAlloc != 0 {
			_ = r.d.free(newIdxAlloc)
		}
		_ = r.d.free(newAlloc)
	}

	for i, l := range cache.layerIDs {
		oldKV := cache.layers[l]
		dstKeys := newAlloc + uint64(i*newLayerBytes)
		dstVals := dstKeys + uint64(newPlaneBytes)
		if oldKV.position > 0 {
			activeKV := uintptr(oldKV.position * cache.kvRowBytes)
			if err := routedCUDAError("grow copy KV keys D2D", r.d.copy(dstKeys, oldKV.keys, activeKV)); err != nil {
				rollback()
				return err
			}
			if err := routedCUDAError("grow copy KV values D2D", r.d.copy(dstVals, oldKV.values, activeKV)); err != nil {
				rollback()
				return err
			}
		}
		if hasIdx {
			dstIdxKeys := newIdxAlloc + uint64(i*newIdxStride)
			dstIdxSum := dstIdxKeys + uint64(newIdxKeysBytes)
			if activeBlk := oldKV.position / a.idxBlock; activeBlk > 0 {
				activeIdx := uintptr(activeBlk * a.idxWidth * 2)
				if err := routedCUDAError("grow copy indexer keys D2D", r.d.copy(dstIdxKeys, oldKV.idxKeys, activeIdx)); err != nil {
					rollback()
					return err
				}
			}
			if err := routedCUDAError("grow copy indexer sum D2D", r.d.copy(dstIdxSum, oldKV.idxSum, uintptr(cache.idxSumBytes))); err != nil {
				rollback()
				return err
			}
		}
	}

	oldAlloc, oldBytes := cache.allocation, cache.bytes
	oldIdxAlloc, oldIdxBytes := cache.idxAlloc, cache.idxBytes

	cache.allocation = newAlloc
	cache.bytes = newKVBytes
	cache.capacity = newCapacity
	cache.planeBytes = newPlaneBytes
	if hasIdx {
		cache.idxAlloc = newIdxAlloc
		cache.idxBytes = newIdxBytes
		cache.idxKeysBytes = newIdxKeysBytes
	}
	for i, l := range cache.layerIDs {
		dstKeys := newAlloc + uint64(i*newLayerBytes)
		dstVals := dstKeys + uint64(newPlaneBytes)
		cache.layers[l].keys = dstKeys
		cache.layers[l].values = dstVals
		if hasIdx {
			dstIdxKeys := newIdxAlloc + uint64(i*newIdxStride)
			cache.layers[l].idxKeys = dstIdxKeys
			cache.layers[l].idxSum = dstIdxKeys + uint64(newIdxKeysBytes)
		}
	}
	r.allocations = append(r.allocations, newAlloc)
	r.stats.TotalDeviceBufferBytes += uint64(newKVBytes)
	if err := r.freePrefillBuffer(oldAlloc, oldBytes); err != nil {
		return err
	}
	if hasIdx {
		r.allocations = append(r.allocations, newIdxAlloc)
		r.stats.TotalDeviceBufferBytes += uint64(newIdxBytes)
		if err := r.freePrefillBuffer(oldIdxAlloc, oldIdxBytes); err != nil {
			return err
		}
	}
	// Release single-session routed decode graphs so they recapture with the new KV pointers.
	if s.routed != nil && r.decodeGraphs != nil {
		for mode, exec := range s.routed.graphExec {
			if exec != 0 {
				if err := r.decodeGraphs.release(exec); err != nil {
					return err
				}
				s.routed.graphExec[mode] = 0
			}
		}
	}
	return nil
}

func (s *deltaNetDecodeSession) ForwardIndexedAttentionToken(layer int, dst, input, rotary []float32) error {
	r := s.model.r
	r.mu.Lock()
	defer r.mu.Unlock()
	a, cache := s.model.indexed, s.indexed
	if r.lib == 0 || s.failed || cache == nil || layer < 0 || layer >= len(cache.layers) || len(input) != a.shape.hidden ||
		len(dst) != len(input) || len(rotary) != 2*a.shape.rotaryHalf {
		return fmt.Errorf("invalid resident indexed decode token")
	}
	kv := &cache.layers[layer]
	if kv.keys == 0 || kv.position >= cache.capacity {
		return fmt.Errorf("resident indexed decode context capacity exceeded")
	}
	started := time.Now()
	if err := r.withContext(func() error {
		if a.sparseIndexer && a.idxBlock > 0 {
			if err := a.ensureIdxScores(r, (kv.position+1)/a.idxBlock); err != nil {
				return err
			}
		}
		if err := r.uploadPrefillVectors(prefillVector{&a.input, input}, prefillVector{&a.rotary, rotary}); err != nil {
			return err
		}
		if err := a.forwardWithFormat(r, a.layers[layer], a.input, a.rotary, kv.keys, kv.values, kv.idxKeys, kv.idxSum, 0, 0, kv.position, 1, cache.kvFormat); err != nil {
			return err
		}
		return r.readPrefillVectors(prefillVector{&a.output, dst})
	}); err != nil {
		s.failed = true
		return err
	}
	kv.position++
	r.stats.IndexedAttentionBlocks++
	r.stats.IndexedAttentionTokens++
	r.stats.IndexedAttentionNanos += uint64(time.Since(started))
	r.stats.IndexedDecodeKVCalls++
	return nil
}
