package mistral

import (
	"fmt"
)

// Device runs synchronous projections and owns all accelerator storage for a
// single decoder. Close it when the sequence (including any replays) is done.
// Allocation IDs are opaque. Replace may only overwrite a same-sized buffer.
type Device interface {
	Upload([]byte) (uint64, error)
	Replace(uint64, []byte) error
	Free(uint64) error
	MatVec(id uint64, format, rows, cols, groups int, gain float32, x []float32) ([]float32, error)
	Attention(layer, pos, capacity, heads, dim, extra int, scale float32, q, k, v []float32, positions []int) ([]float32, error)
	Delta(layer, pos, heads, keyDim, valueDim, steps int, q, k, v, beta, decay []float32) ([]float32, error)
	Close() error
}

// DeviceStats counts actual weight traffic. Budgets exclude live activations,
// recurrent state, KV, allocator overhead and the one transient upload slot.
type DeviceStats struct {
	DenseBytes     uint64 `json:"dense_bytes"`
	ExpertBytes    uint64 `json:"expert_bytes"`
	ScratchBytes   uint64 `json:"scratch_bytes"`
	KVBytes        uint64 `json:"kv_bytes"`
	RecurrentBytes uint64 `json:"recurrent_bytes"`
	Uploaded       uint64 `json:"weight_bytes_uploaded"`
	Projections    uint64 `json:"matrix_batches"`
	DenseHits      uint64 `json:"dense_hits"`
	ExpertHits     uint64 `json:"expert_hits"`
	ExpertMisses   uint64 `json:"expert_misses"`
	Evictions      uint64 `json:"evictions"`
}

type weightKey struct {
	name  string
	first int
}
type gpuWeight struct {
	key    weightKey
	id     uint64
	size   int
	gain   float32
	format int
}
type accelerator struct {
	Device
	weights    map[weightKey]*gpuWeight
	denseLimit uint64
	bank       expertBank
	scratch    gpuWeight
	staging    []byte
	mla        mlaStaging
	stats      DeviceStats
}

// NewGPUDecoder uses a fresh device and two independent weight budgets. The
// caller owns w and dev, including cleanup after an unsuccessful decode.
func NewGPUDecoder(c Config, w *Weights, capacity int, dev Device, denseBytes, expertBytes uint64) (*Decoder, error) {
	if dev == nil {
		return nil, fmt.Errorf("mistral: missing GPU device")
	}
	d, err := NewDecoder(c, w, capacity)
	if err != nil {
		return nil, err
	}
	d.gpu = &accelerator{Device: dev, weights: make(map[weightKey]*gpuWeight), denseLimit: denseBytes}
	if err := d.initExpertBank(expertBytes); err != nil {
		return nil, err
	}
	if d.nano != nil {
		d.installNanoDevice()
	}
	return d, nil
}

func (d *Decoder) DeviceStats() *DeviceStats {
	if d.gpu == nil {
		return nil
	}
	st := d.gpu.stats
	if dev, ok := d.gpu.Device.(interface{ MistralStateBytes() (uint64, uint64) }); ok {
		st.KVBytes, st.RecurrentBytes = dev.MistralStateBytes()
	}
	return &st
}

func (g *accelerator) get(key weightKey) *gpuWeight {
	a := g.weights[key]
	if a != nil {
		g.stats.DenseHits++
	}
	return a
}

func (g *accelerator) buffer(n int) []byte {
	if n > cap(g.staging) {
		g.staging = make([]byte, n)
	}
	return g.staging[:n]
}

// Dense tiles stay bound even if the entire dense stack cannot fit. Replacing
// them in layer order would evict every tile just before its next use. Routed
// projections use a separate per-layer planner.
func (g *accelerator) bind(key weightKey, data []byte, format int, gain float32) (*gpuWeight, error) {
	n := uint64(len(data))
	keep := n <= g.denseLimit-g.stats.DenseBytes
	a := &g.scratch
	if keep {
		a = &gpuWeight{}
	}
	if err := g.transfer(a, key, data, format, gain); err != nil {
		return nil, err
	}
	if keep {
		g.weights[key] = a
		g.stats.DenseBytes += n
	} else {
		g.stats.ScratchBytes = n
	}
	return a, nil
}

// Failed transfers never expose a key to another projection.
func (g *accelerator) transfer(a *gpuWeight, key weightKey, data []byte, format int, gain float32) error {
	if a.size != 0 && a.size != len(data) {
		if err := g.Free(a.id); err != nil {
			return err
		}
		*a = gpuWeight{}
		if a == &g.scratch {
			g.stats.ScratchBytes = 0
		}
	}
	id := a.id
	var err error
	if a.size != 0 {
		err = g.Replace(id, data)
	} else {
		id, err = g.Upload(data)
	}
	if err != nil {
		return fmt.Errorf("mistral: uploading %s: %w", key.name, err)
	}
	*a = gpuWeight{key: key, size: len(data), id: id, format: format, gain: gain}
	g.stats.Uploaded += uint64(len(data))
	return nil
}

func (g *accelerator) apply(a *gpuWeight, rows, cols, groups int, x []float32) ([]float32, error) {
	y, err := g.MatVec(a.id, a.format, rows, cols, groups, a.gain, x)
	if err != nil {
		return nil, fmt.Errorf("mistral: %s projection: %w", a.key.name, err)
	}
	g.stats.Projections++
	return y, nil
}

func (d *Decoder) project(name string, x []float32, rows int) ([]float32, error) {
	if d.gpu == nil {
		return d.w.Project(name, x, rows)
	}
	return d.gpu.project(d.w, name, x, rows)
}

const deviceTileBytes = 32 << 20

func (g *accelerator) project(w *Weights, name string, x []float32, rows int) ([]float32, error) {
	cols := len(x)
	if rows <= 0 || cols <= 0 || rows > maxWeightFloats || cols > projectionBytes/4 {
		return nil, fmt.Errorf("mistral: invalid GPU shape")
	}
	t, ok := w.tensors[name+".weight"]
	if !ok || t.dtype == "U8" {
		key := weightKey{name, 0}
		a := g.get(key)
		if a == nil {
			var src packedSource
			var err error
			format := 3
			if ok {
				format = 4
				src, err = w.mxSource(name, rows, cols)
			} else {
				var gain [4]byte
				src, err = w.packedSource(name, rows, cols, gain[:])
			}
			if err != nil {
				return nil, err
			}
			total := rows * (src.codes.shape[1] + src.scales.shape[1])
			if total > deviceTileBytes {
				return nil, fmt.Errorf("mistral: packed matrix exceeds %d bytes", deviceTileBytes)
			}
			buf := g.buffer(total)
			split := rows * src.codes.shape[1]
			if err := src.readRows(0, buf[:split], buf[split:]); err != nil {
				return nil, err
			}
			a, err = g.bind(key, buf, format, src.multiplier)
			if err != nil {
				return nil, err
			}
		}
		return g.apply(a, rows, cols, 1, x)
	}
	t, err := w.tensor(name+".weight", rows, cols)
	if err != nil {
		return nil, err
	}
	format, err := deviceFormat(t)
	if err != nil {
		return nil, err
	}
	stride := cols * t.width
	count := deviceTileBytes / stride
	var out []float32
	for first := 0; first < rows; first += count {
		n := min(rows-first, count)
		key := weightKey{name, first}
		a := g.get(key)
		if a == nil {
			buf := g.buffer(n * stride)
			if _, err := t.file.ReadAt(buf, t.offset+int64(first)*int64(stride)); err != nil {
				return nil, err
			}
			a, err = g.bind(key, buf, format, 1)
			if err != nil {
				return nil, err
			}
		}
		part, err := g.apply(a, n, cols, 1, x)
		if err != nil || n == rows {
			return part, err
		}
		if out == nil {
			out = make([]float32, rows)
		}
		copy(out[first:], part)
	}
	return out, nil
}

func deviceFormat(t weightTensor) (int, error) {
	switch t.dtype {
	case "F32":
		return 0, nil
	case "BF16":
		return 1, nil
	case "F16":
		return 2, nil
	}
	return 0, fmt.Errorf("mistral: unsupported dense dtype %s", t.dtype)
}

func (d *Decoder) gpuMLA(layer int, name string, a *MLA, q, kv, kRope []float32, scale float64) ([]float32, error) {
	rot := a.rotations(d.c.RopeTheta)
	plain := make([]float32, a.heads*a.nope)
	for h := range a.heads {
		copy(plain[h*a.nope:(h+1)*a.nope], q[h*(a.nope+a.rope):])
	}
	absorbed, err := d.mlaProjection(name, a, true, plain)
	if err != nil {
		return nil, err
	}
	heads := make([]float32, a.heads*(a.rank+a.rope))
	for h := range a.heads {
		dst := heads[h*(a.rank+a.rope):]
		copy(dst[:a.rank], absorbed[h*a.rank:])
		rotatePairs(dst[a.rank:], q[h*(a.nope+a.rope)+a.nope:], rot)
	}
	k := make([]float32, a.rank+a.rope)
	copy(k, kv)
	rotatePairs(k[a.rank:], kRope, rot)
	reduced, err := d.gpu.Attention(layer, d.position, d.capacity, a.heads, a.rank, a.rope, float32(scale), heads, k, k[:a.rank], nil)
	if err != nil {
		return nil, err
	}
	return d.mlaProjection(name, a, false, reduced)
}
