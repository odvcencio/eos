//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"errors"
	"fmt"

	"m31labs.dev/eos/runtime/backend"
)

// Clone allocates a new resident decode session on the same device and copies
// all active DeltaNet, IndexedAttention KV, and PLE state GPU-to-GPU.
func (s *deltaNetDecodeSession) Clone() (_ backend.DeltaNetDecodeSession, err error) {
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.failed || s.allocation == 0 {
		return nil, fmt.Errorf("cannot clone closed or failed RecurrentMoE CUDA decode session")
	}
	dst := &deltaNetDecodeSession{
		model:        m,
		state:        make([]uint64, len(s.state)),
		bytes:        s.bytes,
		fp16Delta:    s.fp16Delta,
		adapter:      s.adapter,
		adapterIdent: s.adapterIdent,
	}
	if dst.adapter != nil {
		dst.adapter.acquireLocked()
	}
	err = r.withContext(func() (err error) {
		if err = s.syncPingPongToPrimary(); err != nil {
			return err
		}
		if err = m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		if err = routedCUDAError("allocate cloned DeltaNet decode state", r.d.alloc(&dst.allocation, uintptr(dst.bytes))); err != nil {
			return err
		}
		defer func() {
			if err != nil {
				if dst.dflash != nil {
					err = errors.Join(err, dst.closeResidentDFlash())
				}
				if dst.routed != nil && dst.routed.allocation != 0 {
					err = errors.Join(err, routedCUDAError("free incomplete cloned PLE history", r.d.free(dst.routed.allocation)))
				}
				if dst.indexed != nil {
					if dst.indexed.idxAlloc != 0 {
						err = errors.Join(err, routedCUDAError("free incomplete cloned indexer state", r.d.free(dst.indexed.idxAlloc)))
					}
					if dst.indexed.allocation != 0 {
						err = errors.Join(err, routedCUDAError("free incomplete cloned KV cache", r.d.free(dst.indexed.allocation)))
					}
				}
				if dst.allocation != 0 {
					err = errors.Join(err, routedCUDAError("free incomplete cloned DeltaNet state", r.d.free(dst.allocation)))
				}
				if dst.adapter != nil {
					err = errors.Join(err, dst.adapter.releaseLocked())
					dst.adapter = nil
				}
			}
		}()
		for l, addr := range s.state {
			if addr != 0 {
				dst.state[l] = dst.allocation + (addr - s.allocation)
			}
		}

		if s.indexed != nil {
			cache := &residentIndexedDecode{
				bytes:        s.indexed.bytes,
				capacity:     s.indexed.capacity,
				kvFormat:     s.indexed.kvFormat,
				kvRowBytes:   s.indexed.kvRowBytes,
				planeBytes:   s.indexed.planeBytes,
				fp16KV:       s.indexed.fp16KV,
				idxBytes:     s.indexed.idxBytes,
				idxKeysBytes: s.indexed.idxKeysBytes,
				idxSumBytes:  s.indexed.idxSumBytes,
				layerIDs:     append([]int(nil), s.indexed.layerIDs...),
				layers:       make([]residentIndexedKV, len(s.indexed.layers)),
			}
			if err = routedCUDAError("allocate cloned indexed decode KV", r.d.alloc(&cache.allocation, uintptr(cache.bytes))); err != nil {
				return err
			}
			if cache.idxBytes > 0 {
				if err = routedCUDAError("allocate cloned indexed decode indexer state", r.d.alloc(&cache.idxAlloc, uintptr(cache.idxBytes))); err != nil {
					dst.indexed = cache
					return err
				}
			}
			for l, kv := range s.indexed.layers {
				if kv.keys != 0 {
					var idxK, idxS uint64
					if cache.idxAlloc != 0 && kv.idxKeys != 0 {
						idxK = cache.idxAlloc + (kv.idxKeys - s.indexed.idxAlloc)
						idxS = cache.idxAlloc + (kv.idxSum - s.indexed.idxAlloc)
					}
					cache.layers[l] = residentIndexedKV{
						keys:     cache.allocation + (kv.keys - s.indexed.allocation),
						values:   cache.allocation + (kv.values - s.indexed.allocation),
						idxKeys:  idxK,
						idxSum:   idxS,
						position: kv.position,
					}
				}
			}
			dst.indexed = cache
		}

		if s.routed != nil {
			routed := &residentRoutedDecodeState{
				history:      make([]uint64, len(s.routed.history)),
				bytes:        s.routed.bytes,
				indexedCount: s.routed.indexedCount,
				normalize:    s.routed.normalize,
			}
			if routed.bytes != 0 {
				if err = routedCUDAError("allocate cloned PLE decode history", r.d.alloc(&routed.allocation, uintptr(routed.bytes))); err != nil {
					return err
				}
				for l, addr := range s.routed.history {
					if addr != 0 {
						routed.history[l] = routed.allocation + (addr - s.routed.allocation)
					}
				}
			}
			dst.routed = routed
		}

		if s.dflash != nil {
			df, dfErr := m.allocDFlashSessionLocked(s.dflash.pos)
			if dfErr != nil {
				return dfErr
			}
			dst.dflash = df
		}

		if err = copySessionStateD2D(r, m, dst, s); err != nil {
			return err
		}

		r.allocations = append(r.allocations, dst.allocation)
		r.stats.TotalDeviceBufferBytes += uint64(dst.bytes)
		if dst.indexed != nil {
			r.allocations = append(r.allocations, dst.indexed.allocation)
			r.stats.TotalDeviceBufferBytes += uint64(dst.indexed.bytes)
			if dst.indexed.idxAlloc != 0 {
				r.allocations = append(r.allocations, dst.indexed.idxAlloc)
				r.stats.TotalDeviceBufferBytes += uint64(dst.indexed.idxBytes)
			}
		}
		if dst.routed != nil && dst.routed.allocation != 0 {
			r.allocations = append(r.allocations, dst.routed.allocation)
			r.stats.TotalDeviceBufferBytes += uint64(dst.routed.bytes)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return dst, nil
}

// CopyFrom overwrites this session's on-device state in-place from src via
// GPU-to-GPU copy with zero new VRAM allocations (for tree-search beam pruning).
func (s *deltaNetDecodeSession) CopyFrom(raw backend.DeltaNetDecodeSession) error {
	if raw == s {
		return nil
	}
	src, ok := raw.(*deltaNetDecodeSession)
	if !ok || src == nil || src.model != s.model {
		return fmt.Errorf("CopyFrom requires a resident CUDA session from the same model")
	}
	m := s.model
	r := m.r
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.lib == 0 || s.failed || src.failed || s.allocation == 0 || src.allocation == 0 {
		return fmt.Errorf("cannot CopyFrom closed or failed RecurrentMoE CUDA decode session")
	}
	if s.bytes != src.bytes || s.fp16Delta != src.fp16Delta || len(s.state) != len(src.state) {
		return fmt.Errorf("CopyFrom DeltaNet state layout mismatch")
	}
	if (s.indexed == nil) != (src.indexed == nil) {
		return fmt.Errorf("CopyFrom indexed attention state presence mismatch")
	}
	if s.indexed != nil {
		if s.indexed.kvFormat != src.indexed.kvFormat || len(s.indexed.layers) != len(src.indexed.layers) ||
			(s.indexed.idxAlloc != 0) != (src.indexed.idxAlloc != 0) {
			return fmt.Errorf("CopyFrom indexed KV layout mismatch")
		}
	}
	if (s.routed == nil) != (src.routed == nil) {
		return fmt.Errorf("CopyFrom routed decode state presence mismatch")
	}
	if s.routed != nil && (s.routed.bytes != src.routed.bytes || s.routed.normalize != src.routed.normalize) {
		return fmt.Errorf("CopyFrom PLE state layout mismatch")
	}

	err := r.withContext(func() error {
		if err := src.syncPingPongToPrimary(); err != nil {
			return err
		}
		if err := s.syncPingPongToPrimary(); err != nil {
			return err
		}
		if err := m.flushPendingDFlashLocked(); err != nil {
			return err
		}
		if src.dflash != nil && s.dflash == nil {
			df, dfErr := m.allocDFlashSessionLocked(src.dflash.pos)
			if dfErr != nil {
				return dfErr
			}
			s.dflash = df
		}
		if s.indexed != nil && src.indexed != nil {
			maxSrcPos := 0
			for _, kv := range src.indexed.layers {
				if kv.position > maxSrcPos {
					maxSrcPos = kv.position
				}
			}
			if s.indexed.capacity < maxSrcPos {
				if err := s.growKVLocked(src.indexed.capacity); err != nil {
					return err
				}
			}
		}
		if err := copySessionStateD2D(r, m, s, src); err != nil {
			return err
		}
		if s.indexed != nil {
			for l := range s.indexed.layers {
				s.indexed.layers[l].position = src.indexed.layers[l].position
			}
		}
		if s.mtp != nil {
			s.mtp.anchored = false
		}
		if s.dflash != nil && src.dflash != nil {
			s.dflash.pos = src.dflash.pos
			s.dflash.pendingCount = 0
		}
		if s.adapter != src.adapter {
			if src.adapter != nil {
				src.adapter.acquireLocked()
			}
			if s.adapter != nil {
				if relErr := s.adapter.releaseLocked(); relErr != nil {
					return relErr
				}
			}
			s.adapter = src.adapter
		}
		s.adapterIdent = src.adapterIdent
		return nil
	})
	if err != nil {
		s.failed = true
		return err
	}
	return nil
}

func copySessionStateD2D(r *RoutedQ4, m *ResidentExperts, dst, src *deltaNetDecodeSession) error {
	if err := routedCUDAError("copy DeltaNet decode state D2D", r.d.copy(dst.allocation, src.allocation, uintptr(src.bytes))); err != nil {
		return err
	}
	if src.indexed != nil && m.indexed != nil {
		a := m.indexed
		rowBytes := src.indexed.kvRowBytes
		for l, srcKV := range src.indexed.layers {
			if srcKV.keys == 0 {
				continue
			}
			dstKV := dst.indexed.layers[l]
			if srcKV.position > 0 {
				activeBytes := uintptr(srcKV.position * rowBytes)
				if err := routedCUDAError("copy indexed decode keys D2D", r.d.copy(dstKV.keys, srcKV.keys, activeBytes)); err != nil {
					return err
				}
				if err := routedCUDAError("copy indexed decode values D2D", r.d.copy(dstKV.values, srcKV.values, activeBytes)); err != nil {
					return err
				}
			}
			if srcKV.idxKeys != 0 && dstKV.idxKeys != 0 && a.idxBlock > 0 && a.idxWidth > 0 {
				if activeBlk := srcKV.position / a.idxBlock; activeBlk > 0 {
					activeIdx := uintptr(activeBlk * a.idxWidth * 2)
					if err := routedCUDAError("copy indexed decode indexer keys D2D", r.d.copy(dstKV.idxKeys, srcKV.idxKeys, activeIdx)); err != nil {
						return err
					}
				}
				if err := routedCUDAError("copy indexed decode indexer sum D2D", r.d.copy(dstKV.idxSum, srcKV.idxSum, uintptr(src.indexed.idxSumBytes))); err != nil {
					return err
				}
			}
		}
	}
	if src.routed != nil && src.routed.bytes != 0 {
		if err := routedCUDAError("copy PLE decode history D2D", r.d.copy(dst.routed.allocation, src.routed.allocation, uintptr(src.routed.bytes))); err != nil {
			return err
		}
	}
	if src.dflash != nil && dst.dflash != nil && src.dflash.totalBytes > 0 {
		if err := routedCUDAError("copy DFlash2 ring KV D2D", r.d.copy(dst.dflash.kvBuf, src.dflash.kvBuf, uintptr(src.dflash.totalBytes))); err != nil {
			return err
		}
	}
	return nil
}
