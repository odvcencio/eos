package eosruntime

import (
	"context"
	"errors"
	"slices"
	"sync/atomic"
	"testing"
	"time"

	art "m31labs.dev/eos/artifact/eos"
	"m31labs.dev/eos/runtime/backend"
)

type serveBatchCache struct {
	id     int32
	closed atomic.Bool
}

func (*serveBatchCache) Reset()               {}
func (*serveBatchCache) StorageBytes() uint64 { return 0 }
func (c *serveBatchCache) Close()             { c.closed.Store(true) }

type serveBatchFake struct {
	cancel   context.CancelFunc
	arrivals atomic.Int32
	ready    chan struct{}
	resume   chan struct{}
	inFlight chan []backend.PortableDecoderCache
	failure  error
	width    int
}

func (*serveBatchFake) NewCache(int) (backend.PortableDecoderCache, error) {
	return &serveBatchCache{}, nil
}
func (*serveBatchFake) Close()                              {}
func (*serveBatchFake) MaxDecodeBatch() int                 { return 8 }
func (*serveBatchFake) Stats() backend.PortableDecoderStats { return backend.PortableDecoderStats{} }
func (f *serveBatchFake) logits(id int32) []float32 {
	v := make([]float32, f.width)
	v[id] = 1
	return v
}
func (f *serveBatchFake) Forward(ids []int32, cache backend.PortableDecoderCache, _ bool) ([]float32, error) {
	c := cache.(*serveBatchCache)
	if f.cancel != nil {
		f.cancel()
	}
	if len(ids) == 2 {
		c.id = ids[0]
		if f.arrivals.Add(1) == 2 {
			close(f.ready)
		}
		select {
		case <-f.ready:
		case <-time.After(2 * time.Second):
			return nil, errors.New("admission timeout")
		}
	}
	return f.logits(c.id), nil
}
func (f *serveBatchFake) DecodeBatch(ids []int32, caches []backend.PortableDecoderCache) ([][]float32, error) {
	out := make([][]float32, len(ids))
	for i, cache := range caches {
		c := cache.(*serveBatchCache)
		if ids[i] != c.id {
			return nil, errors.New("crossed request histories")
		}
		out[i] = f.logits(c.id)
	}
	f.inFlight <- caches
	<-f.resume
	return out, f.failure
}

func TestServeDecodeQueue(t *testing.T) {
	for _, mode := range []string{"joined", "canceled", "fallback", "execution-error"} {
		t.Run(mode, func(t *testing.T) {
			pkg := loadSyntheticTestLMPackage(t, "batch")
			m := pkg.Model
			m.Config.EOSTokenID = nil
			m.Config.EOSTokenIDs = nil
			f := &serveBatchFake{ready: make(chan struct{}), resume: make(chan struct{}), inFlight: make(chan []backend.PortableDecoderCache, 2), width: m.Config.VocabSize}
			if mode == "fallback" {
				f.failure = backend.ErrDecodeBatchUnavailable
			}
			if mode == "execution-error" {
				f.failure = errors.New("submit failed")
			}
			m.portable = &portableDecoderState{kind: art.BackendMetal, engine: f}
			s, err := NewEmbedServer(context.Background(), EmbedServerConfig{LMs: map[string]*PretrainedLMPackage{"a": pkg, "b": pkg}, MaxBatchSize: 2, MaxBatchWait: time.Second})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			defer func() {
				select {
				case <-f.resume:
				default:
					close(f.resume)
				}
			}()
			q := s.lms["a"].decode
			if q == nil || q != s.lms["b"].decode || cap(q.slots) != 2 {
				t.Fatal("aliases did not share one bounded queue")
			}
			type result struct {
				res GenerateResult
				err error
			}
			ch := []chan result{make(chan result, 1), make(chan result, 1)}
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			// Hold both prefills until admission, independent of goroutine order.
			for i, alias := range []string{"a", "b"} {
				go func() {
					request := context.Background()
					if i == 0 {
						request = ctx
					}
					id := int32(i + 1)
					res, _, err := s.lms[alias].generate(request, []int32{id, 0}, GenerateOptions{MaxNewTokens: 2, StopTokenIDs: []int32{-1}})
					ch[i] <- result{res, err}
				}()
			}
			var peers []backend.PortableDecoderCache
			select {
			case peers = <-f.inFlight:
			case <-time.After(3 * time.Second):
				t.Fatal("decode rows did not join")
			}
			if mode == "canceled" {
				cancel()
			}
			for _, c := range peers {
				if c.(*serveBatchCache).closed.Load() {
					t.Fatal("released in-flight cache")
				}
			}
			close(f.resume)
			for i := range ch {
				r := <-ch[i]
				if mode == "canceled" && i == 0 {
					if !errors.Is(r.err, context.Canceled) {
						t.Fatal(r.err)
					}
				} else if mode == "execution-error" {
					if !errors.Is(r.err, f.failure) {
						t.Fatal(r.err)
					}
				} else if r.err != nil || !slices.Equal(r.res.GeneratedTokens, []int32{int32(i + 1), int32(i + 1)}) {
					t.Fatalf("row %d result %+v err %v", i, r.res, r.err)
				}
			}
			if len(q.slots) != 0 {
				t.Fatal("admission slots leaked")
			}
			for _, c := range peers {
				if !c.(*serveBatchCache).closed.Load() {
					t.Fatal("cache leaked")
				}
			}
		})
	}
}

func TestServeDecodeCanceledDuringSoloStep(t *testing.T) {
	pkg := loadSyntheticTestLMPackage(t, "solo")
	m := pkg.Model
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	f := &serveBatchFake{cancel: cancel, width: m.Config.VocabSize}
	m.portable = &portableDecoderState{kind: art.BackendMetal, engine: f}
	defer m.Close()
	cache, err := m.NewKVCache(KVCacheModeDense, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer cache.Close()
	q := newDecodeQueue(m, 2, time.Second)
	q.slots <- struct{}{}
	if _, err := q.step(ctx, 1, cache); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation lost during final scalar step: %v", err)
	}
}
