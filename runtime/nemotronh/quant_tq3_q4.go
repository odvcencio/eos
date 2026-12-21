package nemotronh

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Float16 helpers (IEEE 754 binary16, round-to-nearest-even).

func Float32ToHalf(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		mant |= 0x800000
		shift := uint(14 - exp)
		half := mant >> shift
		rem := mant & ((1 << shift) - 1)
		mid := uint32(1) << (shift - 1)
		if rem > mid || (rem == mid && (half&1) != 0) {
			half++
		}
		return sign | uint16(half)
	}
	if exp >= 31 {
		if (bits & 0x7f800000) == 0x7f800000 {
			if mant != 0 {
				return sign | 0x7e00
			}
			return sign | 0x7c00
		}
		return sign | 0x7c00
	}
	round := uint32(0x1000)
	mant += round
	if mant&0x800000 != 0 {
		mant = 0
		exp++
		if exp >= 31 {
			return sign | 0x7c00
		}
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func HalfToFloat32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := (h >> 10) & 31
	frac := uint32(h & 1023)
	var bits uint32
	switch exp {
	case 0:
		if frac == 0 {
			bits = sign
		} else {
			e := -14
			for frac&0x400 == 0 {
				frac <<= 1
				e--
			}
			frac &= 0x3ff
			bits = sign | uint32(e+127)<<23 | frac<<13
		}
	case 31:
		bits = sign | 0x7f800000 | frac<<13
	default:
		bits = sign | uint32(int(exp)-15+127)<<23 | frac<<13
	}
	return math.Float32frombits(bits)
}

// =========================================================================
// Q4_0 Matrix Packing / Dequantization (block size 32, symmetric FP16 scale)
// Layout: for each block of 32 weights:
//   - scales[b] = FP16(max_abs / 7.0)
//   - codes[b*16 + j] = (q(w[b*32+2*j]) + 8) | ((q(w[b*32+2*j+1]) + 8) << 4)
//     with q in [-8..+7] clamped to [-7..+7] (symmetric around 0, +8 bias).
// =========================================================================

const Q4BlockSize = 32

type Q4Matrix struct {
	Rows   int
	Cols   int // padded or exact; each row has ceil(Cols/32) blocks
	Codes  []byte
	Scales []uint16
}

func PackQ4_0(weights []float32, rows, cols int) (Q4Matrix, error) {
	if rows <= 0 || cols <= 0 || len(weights) != rows*cols {
		return Q4Matrix{}, fmt.Errorf("q4: invalid shape %dx%d for len=%d", rows, cols, len(weights))
	}
	blocksPerRow := (cols + Q4BlockSize - 1) / Q4BlockSize
	totalBlocks := rows * blocksPerRow
	m := Q4Matrix{
		Rows:   rows,
		Cols:   cols,
		Codes:  make([]byte, totalBlocks*(Q4BlockSize/2)),
		Scales: make([]uint16, totalBlocks),
	}
	for r := 0; r < rows; r++ {
		row := weights[r*cols : (r+1)*cols]
		for b := 0; b < blocksPerRow; b++ {
			start := b * Q4BlockSize
			end := start + Q4BlockSize
			if end > cols {
				end = cols
			}
			var maxAbs float32
			for i := start; i < end; i++ {
				if a := float32(math.Abs(float64(row[i]))); a > maxAbs {
					maxAbs = a
				}
			}
			scale := maxAbs / 7.0
			scaleH := Float32ToHalf(scale)
			scaleQ := HalfToFloat32(scaleH)
			var invScale float32
			if scaleQ > 0 {
				invScale = 1.0 / scaleQ
			}
			bi := r*blocksPerRow + b
			m.Scales[bi] = scaleH
			cbase := bi * (Q4BlockSize / 2)
			for j := 0; j < Q4BlockSize/2; j++ {
				idx0 := start + 2*j
				idx1 := idx0 + 1
				var q0, q1 int
				if idx0 < end && invScale > 0 {
					q0 = int(math.Round(float64(row[idx0] * invScale)))
					if q0 < -7 {
						q0 = -7
					} else if q0 > 7 {
						q0 = 7
					}
				}
				if idx1 < end && invScale > 0 {
					q1 = int(math.Round(float64(row[idx1] * invScale)))
					if q1 < -7 {
						q1 = -7
					} else if q1 > 7 {
						q1 = 7
					}
				}
				m.Codes[cbase+j] = byte((q0 + 8) | ((q1 + 8) << 4))
			}
		}
	}
	return m, nil
}

func UnpackQ4_0Row(m Q4Matrix, row int, dst []float32) error {
	if row < 0 || row >= m.Rows || len(dst) < m.Cols {
		return fmt.Errorf("q4: invalid row %d or dst len %d", row, len(dst))
	}
	blocksPerRow := (m.Cols + Q4BlockSize - 1) / Q4BlockSize
	for b := 0; b < blocksPerRow; b++ {
		bi := row*blocksPerRow + b
		scale := HalfToFloat32(m.Scales[bi])
		cbase := bi * (Q4BlockSize / 2)
		start := b * Q4BlockSize
		for j := 0; j < Q4BlockSize/2; j++ {
			packed := m.Codes[cbase+j]
			q0 := int(packed&0x0f) - 8
			q1 := int(packed>>4) - 8
			if c0 := start + 2*j; c0 < m.Cols {
				dst[c0] = float32(q0) * scale
			}
			if c1 := start + 2*j + 1; c1 < m.Cols {
				dst[c1] = float32(q1) * scale
			}
		}
	}
	return nil
}

func Q4_0GEMV(m Q4Matrix, x []float32, out []float32) error {
	if len(x) != m.Cols || len(out) < m.Rows {
		return fmt.Errorf("q4 gemv: shape mismatch x=%d out=%d for %dx%d", len(x), len(out), m.Rows, m.Cols)
	}
	blocksPerRow := (m.Cols + Q4BlockSize - 1) / Q4BlockSize
	for r := 0; r < m.Rows; r++ {
		var acc float32
		for b := 0; b < blocksPerRow; b++ {
			bi := r*blocksPerRow + b
			scale := HalfToFloat32(m.Scales[bi])
			cbase := bi * (Q4BlockSize / 2)
			start := b * Q4BlockSize
			var bsum float32
			for j := 0; j < Q4BlockSize/2; j++ {
				packed := m.Codes[cbase+j]
				q0 := float32(int(packed&0x0f) - 8)
				q1 := float32(int(packed>>4) - 8)
				if c0 := start + 2*j; c0 < m.Cols {
					bsum += q0 * x[c0]
				}
				if c1 := start + 2*j + 1; c1 < m.Cols {
					bsum += q1 * x[c1]
				}
			}
			acc += bsum * scale
		}
		out[r] = acc
	}
	return nil
}

// =========================================================================
// TQ3 Hadamard Packing / Dequantization (3-bit + FP16 scale per 32-elem block)
// Applies a fast Walsh-Hadamard transform (FWHT) per block of 32 elements to
// suppress weight outliers prior to 3-bit signed uniform quantization ([-4..+3]).
// =========================================================================

const TQ3BlockSize = 32

type TQ3Matrix struct {
	Rows     int
	Cols     int
	Hadamard bool
	Codes    []byte   // packed 3-bit signed codes (little-endian bitstream)
	Scales   []uint16 // IEEE FP16 scale per 32-element block
}

// fwht32 performs an orthonormal in-place 32-point Walsh-Hadamard transform (involution: H*H = I).
func fwht32(v *[32]float32) {
	for h := 1; h < 32; h <<= 1 {
		for i := 0; i < 32; i += h << 1 {
			for j := i; j < i+h; j++ {
				a := v[j]
				b := v[j+h]
				v[j] = a + b
				v[j+h] = a - b
			}
		}
	}
	const invSqrt32 = float32(0.17677669529663687) // 1 / sqrt(32)
	for i := 0; i < 32; i++ {
		v[i] *= invSqrt32
	}
}

func PackTQ3(weights []float32, rows, cols int, hadamard bool) (TQ3Matrix, error) {
	if rows <= 0 || cols <= 0 || len(weights) != rows*cols {
		return TQ3Matrix{}, fmt.Errorf("tq3: invalid shape %dx%d for len=%d", rows, cols, len(weights))
	}
	blocksPerRow := (cols + TQ3BlockSize - 1) / TQ3BlockSize
	totalBlocks := rows * blocksPerRow
	totalElems := totalBlocks * TQ3BlockSize
	m := TQ3Matrix{
		Rows:     rows,
		Cols:     cols,
		Hadamard: hadamard,
		Codes:    make([]byte, (totalElems*3+7)/8),
		Scales:   make([]uint16, totalBlocks),
	}
	var blk [32]float32
	for r := 0; r < rows; r++ {
		row := weights[r*cols : (r+1)*cols]
		for b := 0; b < blocksPerRow; b++ {
			start := b * TQ3BlockSize
			for k := 0; k < 32; k++ {
				if idx := start + k; idx < cols {
					blk[k] = row[idx]
				} else {
					blk[k] = 0
				}
			}
			if hadamard {
				fwht32(&blk)
			}
			var maxAbs float32
			for k := 0; k < 32; k++ {
				if a := float32(math.Abs(float64(blk[k]))); a > maxAbs {
					maxAbs = a
				}
			}
			scale := maxAbs / 3.5
			if scale == 0 {
				scale = 1
			}
			scaleH := Float32ToHalf(scale)
			scaleQ := HalfToFloat32(scaleH)
			if scaleQ == 0 {
				scaleQ = 1
			}
			bi := r*blocksPerRow + b
			m.Scales[bi] = scaleH
			elemBase := bi * TQ3BlockSize
			for k := 0; k < 32; k++ {
				q := int(math.Round(float64(blk[k] / scaleQ)))
				if q < -4 {
					q = -4
				} else if q > 3 {
					q = 3
				}
				v := uint32(q) & 7
				bit := (elemBase + k) * 3
				for bp := 0; bp < 3; bp++ {
					if v&(1<<bp) != 0 {
						m.Codes[(bit+bp)/8] |= 1 << uint((bit+bp)%8)
					}
				}
			}
		}
	}
	return m, nil
}

func UnpackTQ3Row(m TQ3Matrix, row int, dst []float32) error {
	if row < 0 || row >= m.Rows || len(dst) < m.Cols {
		return fmt.Errorf("tq3: invalid row %d or dst len %d", row, len(dst))
	}
	blocksPerRow := (m.Cols + TQ3BlockSize - 1) / TQ3BlockSize
	var blk [32]float32
	for b := 0; b < blocksPerRow; b++ {
		bi := row*blocksPerRow + b
		scale := HalfToFloat32(m.Scales[bi])
		elemBase := bi * TQ3BlockSize
		for k := 0; k < 32; k++ {
			bit := (elemBase + k) * 3
			v := 0
			for bp := 0; bp < 3; bp++ {
				v |= int((m.Codes[(bit+bp)/8]>>uint((bit+bp)%8))&1) << bp
			}
			if v&4 != 0 {
				v -= 8
			}
			blk[k] = float32(v) * scale
		}
		if m.Hadamard {
			fwht32(&blk)
		}
		start := b * TQ3BlockSize
		for k := 0; k < 32; k++ {
			if idx := start + k; idx < m.Cols {
				dst[idx] = blk[k]
			}
		}
	}
	return nil
}

// TQ3GEMV computes out = m @ x. When Hadamard is enabled, it transforms each 32-element
// block of x via orthonormal FWHT once (using orthogonality <Hy, Hx> = <y, x>).
func TQ3GEMV(m TQ3Matrix, x []float32, out []float32) error {
	if len(x) != m.Cols || len(out) < m.Rows {
		return fmt.Errorf("tq3 gemv: shape mismatch x=%d out=%d for %dx%d", len(x), len(out), m.Rows, m.Cols)
	}
	blocksPerRow := (m.Cols + TQ3BlockSize - 1) / TQ3BlockSize
	xTrans := make([]float32, blocksPerRow*TQ3BlockSize)
	for b := 0; b < blocksPerRow; b++ {
		var blk [32]float32
		start := b * TQ3BlockSize
		for k := 0; k < 32; k++ {
			if idx := start + k; idx < m.Cols {
				blk[k] = x[idx]
			}
		}
		if m.Hadamard {
			fwht32(&blk)
		}
		copy(xTrans[b*32:(b+1)*32], blk[:])
	}
	for r := 0; r < m.Rows; r++ {
		var acc float32
		for b := 0; b < blocksPerRow; b++ {
			bi := r*blocksPerRow + b
			scale := HalfToFloat32(m.Scales[bi])
			elemBase := bi * TQ3BlockSize
			xb := xTrans[b*32 : (b+1)*32]
			var bsum float32
			for k := 0; k < 32; k++ {
				bit := (elemBase + k) * 3
				v := 0
				for bp := 0; bp < 3; bp++ {
					v |= int((m.Codes[(bit+bp)/8]>>uint((bit+bp)%8))&1) << bp
				}
				if v&4 != 0 {
					v -= 8
				}
				bsum += float32(v) * xb[k]
			}
			acc += bsum * scale
		}
		out[r] = acc
	}
	return nil
}

func CosineSimilarity(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, aa, bb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	if aa == 0 || bb == 0 {
		return 0
	}
	return dot / math.Sqrt(aa*bb)
}

// =========================================================================
// Symmetric Q4 KV helpers (group size 16, FP16 scale, identical to EOSKV1)
// =========================================================================

const Q4KVGroupSize = 16

func QuantizeQ4KVRow(src []float32, codes []byte, scales []uint16) error {
	if len(src)%Q4KVGroupSize != 0 {
		return fmt.Errorf("q4kv: len %d not multiple of %d", len(src), Q4KVGroupSize)
	}
	nGroups := len(src) / Q4KVGroupSize
	if len(codes) < len(src)/2 || len(scales) < nGroups {
		return fmt.Errorf("q4kv: dst buffers too small")
	}
	for g := 0; g < nGroups; g++ {
		base := g * Q4KVGroupSize
		var maxAbs float32
		for i := 0; i < Q4KVGroupSize; i++ {
			if a := float32(math.Abs(float64(src[base+i]))); a > maxAbs {
				maxAbs = a
			}
		}
		scale := maxAbs / 7.0
		sh := Float32ToHalf(scale)
		sq := HalfToFloat32(sh)
		var inv float32
		if sq > 0 {
			inv = 1.0 / sq
		}
		scales[g] = sh
		cbase := g * (Q4KVGroupSize / 2)
		for j := 0; j < Q4KVGroupSize/2; j++ {
			var q0, q1 int
			if inv > 0 {
				q0 = int(math.Round(float64(src[base+2*j] * inv)))
				q1 = int(math.Round(float64(src[base+2*j+1] * inv)))
				if q0 < -7 {
					q0 = -7
				} else if q0 > 7 {
					q0 = 7
				}
				if q1 < -7 {
					q1 = -7
				} else if q1 > 7 {
					q1 = 7
				}
			}
			codes[cbase+j] = byte((q0 + 8) | ((q1 + 8) << 4))
		}
	}
	return nil
}

func DequantizeQ4KVRow(codes []byte, scales []uint16, dst []float32) error {
	if len(dst)%Q4KVGroupSize != 0 {
		return fmt.Errorf("q4kv: dst len %d not multiple of %d", len(dst), Q4KVGroupSize)
	}
	nGroups := len(dst) / Q4KVGroupSize
	if len(codes) < len(dst)/2 || len(scales) < nGroups {
		return fmt.Errorf("q4kv: src buffers too small")
	}
	for g := 0; g < nGroups; g++ {
		sq := HalfToFloat32(scales[g])
		base := g * Q4KVGroupSize
		cbase := g * (Q4KVGroupSize / 2)
		for j := 0; j < Q4KVGroupSize/2; j++ {
			p := codes[cbase+j]
			dst[base+2*j] = float32(int(p&0x0f)-8) * sq
			dst[base+2*j+1] = float32(int(p>>4)-8) * sq
		}
	}
	return nil
}

// =========================================================================
// Streaming backbone.layers.* Safetensors Reader
// =========================================================================

type TensorMeta struct {
	Name       string
	Shard      string
	DType      string
	Shape      []int
	DataOffset int64
	ByteLen    int64
}

type SafetensorsReader struct {
	dir     string
	tensors map[string]TensorMeta
	files   map[string]*os.File
}

func OpenSafetensors(dir string) (*SafetensorsReader, error) {
	r := &SafetensorsReader{
		dir:     dir,
		tensors: map[string]TensorMeta{},
		files:   map[string]*os.File{},
	}
	var shards []string
	idxPath := filepath.Join(dir, "model.safetensors.index.json")
	if b, err := os.ReadFile(idxPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(b, &idx); err != nil {
			return nil, fmt.Errorf("safetensors index: %w", err)
		}
		seen := map[string]bool{}
		for _, s := range idx.WeightMap {
			if !seen[s] {
				seen[s] = true
				shards = append(shards, s)
			}
		}
		sort.Strings(shards)
	} else if !os.IsNotExist(err) {
		return nil, err
	} else {
		shards = []string{"model.safetensors"}
	}
	for _, shard := range shards {
		f, err := os.Open(filepath.Join(dir, shard))
		if err != nil {
			r.Close()
			return nil, err
		}
		r.files[shard] = f
		var lbuf [8]byte
		if _, err := f.ReadAt(lbuf[:], 0); err != nil {
			r.Close()
			return nil, fmt.Errorf("safetensors header len %s: %w", shard, err)
		}
		hlen := binary.LittleEndian.Uint64(lbuf[:])
		if hlen > uint64(math.MaxInt32) {
			r.Close()
			return nil, fmt.Errorf("safetensors header too large in %s", shard)
		}
		hbuf := make([]byte, int(hlen))
		if _, err := f.ReadAt(hbuf, 8); err != nil {
			r.Close()
			return nil, fmt.Errorf("safetensors header %s: %w", shard, err)
		}
		var meta map[string]struct {
			DType   string  `json:"dtype"`
			Shape   []int   `json:"shape"`
			Offsets []int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(hbuf, &meta); err != nil {
			r.Close()
			return nil, fmt.Errorf("safetensors json %s: %w", shard, err)
		}
		for name, tm := range meta {
			if name == "__metadata__" {
				continue
			}
			if len(tm.Offsets) != 2 || tm.Offsets[0] < 0 || tm.Offsets[1] < tm.Offsets[0] {
				r.Close()
				return nil, fmt.Errorf("safetensors bad offsets for %s", name)
			}
			r.tensors[name] = TensorMeta{
				Name:       name,
				Shard:      shard,
				DType:      tm.DType,
				Shape:      tm.Shape,
				DataOffset: int64(8+hlen) + tm.Offsets[0],
				ByteLen:    tm.Offsets[1] - tm.Offsets[0],
			}
		}
	}
	return r, nil
}

func (r *SafetensorsReader) Close() error {
	var first error
	for k, f := range r.files {
		if err := f.Close(); err != nil && first == nil {
			first = err
		}
		delete(r.files, k)
	}
	return first
}

func (r *SafetensorsReader) TensorNames() []string {
	out := make([]string, 0, len(r.tensors))
	for k := range r.tensors {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func (r *SafetensorsReader) Info(name string) (TensorMeta, bool) {
	tm, ok := r.tensors[name]
	return tm, ok
}

// LayerTensorNames returns sorted tensor names matching backbone.layers.<layerIdx>.*
func (r *SafetensorsReader) LayerTensorNames(layerIdx int) []string {
	prefix := fmt.Sprintf("backbone.layers.%d.", layerIdx)
	var out []string
	for k := range r.tensors {
		if strings.HasPrefix(k, prefix) {
			out = append(out, k)
		}
	}
	sort.Strings(out)
	return out
}

// StreamTensor streams a tensor in bounded chunks without allocating the whole tensor in RAM.
func (r *SafetensorsReader) StreamTensor(name string, chunkBytes int, fn func(chunk []byte, offset int64) error) error {
	tm, ok := r.tensors[name]
	if !ok {
		return fmt.Errorf("safetensors: tensor %q not found", name)
	}
	f := r.files[tm.Shard]
	if f == nil {
		return fmt.Errorf("safetensors: shard %q closed", tm.Shard)
	}
	if chunkBytes <= 0 {
		chunkBytes = 4 << 20 // 4 MiB
	}
	buf := make([]byte, chunkBytes)
	var off int64
	for off < tm.ByteLen {
		n := int64(len(buf))
		if rem := tm.ByteLen - off; rem < n {
			n = rem
		}
		got, err := f.ReadAt(buf[:n], tm.DataOffset+off)
		if got > 0 {
			if cerr := fn(buf[:got], off); cerr != nil {
				return cerr
			}
			off += int64(got)
		}
		if err != nil && err != io.EOF {
			return err
		}
		if got == 0 {
			return fmt.Errorf("safetensors: unexpected EOF reading %s at %d/%d", name, off, tm.ByteLen)
		}
	}
	return nil
}

// ReadFloat32 reads a single tensor and decodes F32/BF16/F16 into float32.
func (r *SafetensorsReader) ReadFloat32(name string) ([]float32, []int, error) {
	tm, ok := r.tensors[name]
	if !ok {
		return nil, nil, fmt.Errorf("safetensors: tensor %q not found", name)
	}
	b := make([]byte, tm.ByteLen)
	if _, err := r.files[tm.Shard].ReadAt(b, tm.DataOffset); err != nil {
		return nil, nil, err
	}
	n := 1
	for _, d := range tm.Shape {
		n *= d
	}
	out := make([]float32, n)
	switch tm.DType {
	case "F32":
		if len(b) != n*4 {
			return nil, nil, fmt.Errorf("safetensors: bad F32 byte len for %s", name)
		}
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
	case "BF16":
		if len(b) != n*2 {
			return nil, nil, fmt.Errorf("safetensors: bad BF16 byte len for %s", name)
		}
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[i*2:])) << 16)
		}
	case "F16":
		if len(b) != n*2 {
			return nil, nil, fmt.Errorf("safetensors: bad F16 byte len for %s", name)
		}
		for i := range out {
			out[i] = HalfToFloat32(binary.LittleEndian.Uint16(b[i*2:]))
		}
	default:
		return nil, nil, fmt.Errorf("safetensors: unsupported dtype %q for %s", tm.DType, name)
	}
	return out, tm.Shape, nil
}

// =========================================================================
// EOSKV2 Hybrid State Snapshot Codec
// Covers Mamba-2 conv+SSM states (23 layers for Cascade-3) + NoPE GQA Q4/FP16
// KV caches (6 layers for Cascade-3) with magic header, version, flags, CRC32.
//
// Wire Header (64 bytes, little-endian):
//   [0..8]   Magic = "EOSKV2\x00\x00"
//   [8..12]  Version = 2
//   [12..16] Flags (bit0 = Q4 KV, bit1 = FP16 Mamba state)
//   [16..20] NumMambaLayers
//   [20..24] NumAttnLayers
//   [24..28] SeqLen
//   [28..32] FirstToken (int32)
//   [32..36] MambaConvDim
//   [36..40] MambaConvKernel
//   [40..44] MambaNumHeads
//   [44..48] MambaHeadDim
//   [48..50] SSMStateSize (uint16)
//   [50..52] NumKVHeads (uint16)
//   [52..54] AttnHeadDim (uint16)
//   [54..56] Reserved (uint16 = 0)
//   [56..60] PayloadLen (uint32, up to 4 GiB; or extend to uint64 if needed)
//   [60..64] CRC32-IEEE covering header[0..60] + payload
//
// Note: We actually use a 68-byte header to store uint64 PayloadLen cleanly!
//   [56..64] PayloadLen (uint64)
//   [64..68] CRC32-IEEE covering header[0..64] + payload
// =========================================================================

const (
	EOSKV2Version         = uint32(2)
	eosKV2HeaderSize      = 68
	EOSKV2FlagKVQ4        = uint32(1 << 0)
	EOSKV2FlagMambaFP16   = uint32(1 << 1)
	eosKV2MaxPayloadBytes = uint64(16) << 30 // 16 GiB safety cap
)

var EOSKV2Magic = [8]byte{'E', 'O', 'S', 'K', 'V', '2', 0, 0}

type MambaLayerSnapshot struct {
	LayerIdx  int
	ConvState []byte // ConvDim * ConvKernel * (2 if FP16 else 4)
	SSMState  []byte // NumHeads * HeadDim * SSMStateSize * (2 if FP16 else 4)
}

type AttnLayerKVSnapshot struct {
	LayerIdx int
	// Q4 KV (when EOSKV2FlagKVQ4 is set)
	KCodes  []byte // SeqLen * NumKVHeads * (AttnHeadDim/2)
	KScales []byte // SeqLen * NumKVHeads * (AttnHeadDim/16) * 2
	VCodes  []byte
	VScales []byte
	// FP16 KV (when EOSKV2FlagKVQ4 is unset)
	KCache []byte // SeqLen * NumKVHeads * AttnHeadDim * 2
	VCache []byte
}

type HybridStateSnapshot struct {
	Flags           uint32
	SeqLen          int
	FirstToken      int
	MambaConvDim    int
	MambaConvKernel int
	MambaNumHeads   int
	MambaHeadDim    int
	SSMStateSize    int
	NumKVHeads      int
	AttnHeadDim     int
	MambaLayers     []MambaLayerSnapshot
	AttnLayers      []AttnLayerKVSnapshot
}

func (s *HybridStateSnapshot) MambaElemBytes() int {
	if s.Flags&EOSKV2FlagMambaFP16 != 0 {
		return 2
	}
	return 4
}

func (s *HybridStateSnapshot) IsKVQ4() bool {
	return s.Flags&EOSKV2FlagKVQ4 != 0
}

func (s *HybridStateSnapshot) Validate() error {
	if s.SeqLen < 0 {
		return fmt.Errorf("eoskv2: negative seq_len %d", s.SeqLen)
	}
	elemB := s.MambaElemBytes()
	wantConv := s.MambaConvDim * s.MambaConvKernel * elemB
	wantSSM := s.MambaNumHeads * s.MambaHeadDim * s.SSMStateSize * elemB
	for i, m := range s.MambaLayers {
		if len(m.ConvState) != wantConv {
			return fmt.Errorf("eoskv2: mamba layer %d conv len=%d want %d", i, len(m.ConvState), wantConv)
		}
		if len(m.SSMState) != wantSSM {
			return fmt.Errorf("eoskv2: mamba layer %d ssm len=%d want %d", i, len(m.SSMState), wantSSM)
		}
	}
	for i, a := range s.AttnLayers {
		if s.IsKVQ4() {
			if s.AttnHeadDim%Q4KVGroupSize != 0 {
				return fmt.Errorf("eoskv2: attn head_dim=%d not divisible by %d", s.AttnHeadDim, Q4KVGroupSize)
			}
			wantC := s.SeqLen * s.NumKVHeads * (s.AttnHeadDim / 2)
			wantS := s.SeqLen * s.NumKVHeads * (s.AttnHeadDim / Q4KVGroupSize) * 2
			if len(a.KCodes) != wantC || len(a.VCodes) != wantC || len(a.KScales) != wantS || len(a.VScales) != wantS {
				return fmt.Errorf("eoskv2: attn layer %d q4 buffer mismatch (got kc=%d ks=%d vc=%d vs=%d, want c=%d s=%d)",
					i, len(a.KCodes), len(a.KScales), len(a.VCodes), len(a.VScales), wantC, wantS)
			}
		} else {
			want := s.SeqLen * s.NumKVHeads * s.AttnHeadDim * 2
			if len(a.KCache) != want || len(a.VCache) != want {
				return fmt.Errorf("eoskv2: attn layer %d fp16 buffer mismatch (got k=%d v=%d, want %d)",
					i, len(a.KCache), len(a.VCache), want)
			}
		}
	}
	return nil
}

func (s *HybridStateSnapshot) WireSize() (int64, error) {
	if err := s.Validate(); err != nil {
		return 0, err
	}
	var payload uint64
	for _, m := range s.MambaLayers {
		payload += 4 + uint64(len(m.ConvState)+len(m.SSMState))
	}
	for _, a := range s.AttnLayers {
		payload += 4
		if s.IsKVQ4() {
			payload += uint64(len(a.KCodes) + len(a.KScales) + len(a.VCodes) + len(a.VScales))
		} else {
			payload += uint64(len(a.KCache) + len(a.VCache))
		}
	}
	return int64(eosKV2HeaderSize) + int64(payload), nil
}

func EncodeHybridState(w io.Writer, snap *HybridStateSnapshot) error {
	if snap == nil {
		return fmt.Errorf("eoskv2: nil snapshot")
	}
	if err := snap.Validate(); err != nil {
		return err
	}
	var payloadLen uint64
	for _, m := range snap.MambaLayers {
		payloadLen += 4 + uint64(len(m.ConvState)+len(m.SSMState))
	}
	for _, a := range snap.AttnLayers {
		payloadLen += 4
		if snap.IsKVQ4() {
			payloadLen += uint64(len(a.KCodes) + len(a.KScales) + len(a.VCodes) + len(a.VScales))
		} else {
			payloadLen += uint64(len(a.KCache) + len(a.VCache))
		}
	}
	if payloadLen > eosKV2MaxPayloadBytes {
		return fmt.Errorf("eoskv2: payload %d exceeds cap %d", payloadLen, eosKV2MaxPayloadBytes)
	}

	var hdr [eosKV2HeaderSize]byte
	copy(hdr[0:8], EOSKV2Magic[:])
	binary.LittleEndian.PutUint32(hdr[8:12], EOSKV2Version)
	binary.LittleEndian.PutUint32(hdr[12:16], snap.Flags)
	binary.LittleEndian.PutUint32(hdr[16:20], uint32(len(snap.MambaLayers)))
	binary.LittleEndian.PutUint32(hdr[20:24], uint32(len(snap.AttnLayers)))
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(snap.SeqLen))
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(int32(snap.FirstToken)))
	binary.LittleEndian.PutUint32(hdr[32:36], uint32(snap.MambaConvDim))
	binary.LittleEndian.PutUint32(hdr[36:40], uint32(snap.MambaConvKernel))
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(snap.MambaNumHeads))
	binary.LittleEndian.PutUint32(hdr[44:48], uint32(snap.MambaHeadDim))
	binary.LittleEndian.PutUint16(hdr[48:50], uint16(snap.SSMStateSize))
	binary.LittleEndian.PutUint16(hdr[50:52], uint16(snap.NumKVHeads))
	binary.LittleEndian.PutUint16(hdr[52:54], uint16(snap.AttnHeadDim))
	binary.LittleEndian.PutUint16(hdr[54:56], 0)
	binary.LittleEndian.PutUint64(hdr[56:64], payloadLen)

	crc := crc32.NewIEEE()
	_, _ = crc.Write(hdr[0:64])
	var idxBuf [4]byte
	for _, m := range snap.MambaLayers {
		binary.LittleEndian.PutUint32(idxBuf[:], uint32(m.LayerIdx))
		_, _ = crc.Write(idxBuf[:])
		_, _ = crc.Write(m.ConvState)
		_, _ = crc.Write(m.SSMState)
	}
	for _, a := range snap.AttnLayers {
		binary.LittleEndian.PutUint32(idxBuf[:], uint32(a.LayerIdx))
		_, _ = crc.Write(idxBuf[:])
		if snap.IsKVQ4() {
			_, _ = crc.Write(a.KCodes)
			_, _ = crc.Write(a.KScales)
			_, _ = crc.Write(a.VCodes)
			_, _ = crc.Write(a.VScales)
		} else {
			_, _ = crc.Write(a.KCache)
			_, _ = crc.Write(a.VCache)
		}
	}
	binary.LittleEndian.PutUint32(hdr[64:68], crc.Sum32())

	if _, err := w.Write(hdr[:]); err != nil {
		return fmt.Errorf("eoskv2: write header: %w", err)
	}
	for _, m := range snap.MambaLayers {
		binary.LittleEndian.PutUint32(idxBuf[:], uint32(m.LayerIdx))
		if _, err := w.Write(idxBuf[:]); err != nil {
			return err
		}
		if len(m.ConvState) > 0 {
			if _, err := w.Write(m.ConvState); err != nil {
				return err
			}
		}
		if len(m.SSMState) > 0 {
			if _, err := w.Write(m.SSMState); err != nil {
				return err
			}
		}
	}
	for _, a := range snap.AttnLayers {
		binary.LittleEndian.PutUint32(idxBuf[:], uint32(a.LayerIdx))
		if _, err := w.Write(idxBuf[:]); err != nil {
			return err
		}
		var chunks [][]byte
		if snap.IsKVQ4() {
			chunks = [][]byte{a.KCodes, a.KScales, a.VCodes, a.VScales}
		} else {
			chunks = [][]byte{a.KCache, a.VCache}
		}
		for _, ch := range chunks {
			if len(ch) == 0 {
				continue
			}
			if _, err := w.Write(ch); err != nil {
				return err
			}
		}
	}
	return nil
}

func DecodeHybridState(r io.Reader) (*HybridStateSnapshot, error) {
	var hdr [eosKV2HeaderSize]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("eoskv2: read header: %w", err)
	}
	if !bytes.Equal(hdr[0:8], EOSKV2Magic[:]) {
		return nil, fmt.Errorf("eoskv2: bad magic %q", hdr[0:8])
	}
	ver := binary.LittleEndian.Uint32(hdr[8:12])
	if ver != EOSKV2Version {
		return nil, fmt.Errorf("eoskv2: unsupported version %d (want %d)", ver, EOSKV2Version)
	}
	flags := binary.LittleEndian.Uint32(hdr[12:16])
	nMamba := int(binary.LittleEndian.Uint32(hdr[16:20]))
	nAttn := int(binary.LittleEndian.Uint32(hdr[20:24]))
	seqLen := int(binary.LittleEndian.Uint32(hdr[24:28]))
	firstTok := int(int32(binary.LittleEndian.Uint32(hdr[28:32])))
	convDim := int(binary.LittleEndian.Uint32(hdr[32:36]))
	convKernel := int(binary.LittleEndian.Uint32(hdr[36:40]))
	mambaHeads := int(binary.LittleEndian.Uint32(hdr[40:44]))
	mambaHeadDim := int(binary.LittleEndian.Uint32(hdr[44:48]))
	ssmState := int(binary.LittleEndian.Uint16(hdr[48:50]))
	numKV := int(binary.LittleEndian.Uint16(hdr[50:52]))
	attnHeadDim := int(binary.LittleEndian.Uint16(hdr[52:54]))
	payloadLen := binary.LittleEndian.Uint64(hdr[56:64])
	wantCRC := binary.LittleEndian.Uint32(hdr[64:68])
	if payloadLen > eosKV2MaxPayloadBytes {
		return nil, fmt.Errorf("eoskv2: payload %d exceeds cap %d", payloadLen, eosKV2MaxPayloadBytes)
	}

	snap := &HybridStateSnapshot{
		Flags:           flags,
		SeqLen:          seqLen,
		FirstToken:      firstTok,
		MambaConvDim:    convDim,
		MambaConvKernel: convKernel,
		MambaNumHeads:   mambaHeads,
		MambaHeadDim:    mambaHeadDim,
		SSMStateSize:    ssmState,
		NumKVHeads:      numKV,
		AttnHeadDim:     attnHeadDim,
		MambaLayers:     make([]MambaLayerSnapshot, nMamba),
		AttnLayers:      make([]AttnLayerKVSnapshot, nAttn),
	}

	elemB := snap.MambaElemBytes()
	convBytes := convDim * convKernel * elemB
	ssmBytes := mambaHeads * mambaHeadDim * ssmState * elemB
	isQ4 := snap.IsKVQ4()
	var kvCodeBytes, kvScaleBytes, kvFP16Bytes int
	if isQ4 {
		kvCodeBytes = seqLen * numKV * (attnHeadDim / 2)
		kvScaleBytes = seqLen * numKV * (attnHeadDim / Q4KVGroupSize) * 2
	} else {
		kvFP16Bytes = seqLen * numKV * attnHeadDim * 2
	}

	expectedPayload := uint64(nMamba)*(4+uint64(convBytes)+uint64(ssmBytes))
	if isQ4 {
		expectedPayload += uint64(nAttn) * (4 + 2*uint64(kvCodeBytes+kvScaleBytes))
	} else {
		expectedPayload += uint64(nAttn) * (4 + 2*uint64(kvFP16Bytes))
	}
	if payloadLen != expectedPayload {
		return nil, fmt.Errorf("eoskv2: payload length mismatch: header=%d computed=%d", payloadLen, expectedPayload)
	}

	crc := crc32.NewIEEE()
	_, _ = crc.Write(hdr[0:64])
	tr := io.TeeReader(r, crc)

	var idxBuf [4]byte
	for i := 0; i < nMamba; i++ {
		if _, err := io.ReadFull(tr, idxBuf[:]); err != nil {
			return nil, fmt.Errorf("eoskv2: read mamba layer %d idx: %w", i, err)
		}
		conv := make([]byte, convBytes)
		ssm := make([]byte, ssmBytes)
		if _, err := io.ReadFull(tr, conv); err != nil {
			return nil, fmt.Errorf("eoskv2: read mamba layer %d conv: %w", i, err)
		}
		if _, err := io.ReadFull(tr, ssm); err != nil {
			return nil, fmt.Errorf("eoskv2: read mamba layer %d ssm: %w", i, err)
		}
		snap.MambaLayers[i] = MambaLayerSnapshot{
			LayerIdx:  int(binary.LittleEndian.Uint32(idxBuf[:])),
			ConvState: conv,
			SSMState:  ssm,
		}
	}
	for i := 0; i < nAttn; i++ {
		if _, err := io.ReadFull(tr, idxBuf[:]); err != nil {
			return nil, fmt.Errorf("eoskv2: read attn layer %d idx: %w", i, err)
		}
		al := AttnLayerKVSnapshot{
			LayerIdx: int(binary.LittleEndian.Uint32(idxBuf[:])),
		}
		if isQ4 {
			al.KCodes = make([]byte, kvCodeBytes)
			al.KScales = make([]byte, kvScaleBytes)
			al.VCodes = make([]byte, kvCodeBytes)
			al.VScales = make([]byte, kvScaleBytes)
			for _, dst := range [][]byte{al.KCodes, al.KScales, al.VCodes, al.VScales} {
				if len(dst) > 0 {
					if _, err := io.ReadFull(tr, dst); err != nil {
						return nil, fmt.Errorf("eoskv2: read attn layer %d q4: %w", i, err)
					}
				}
			}
		} else {
			al.KCache = make([]byte, kvFP16Bytes)
			al.VCache = make([]byte, kvFP16Bytes)
			for _, dst := range [][]byte{al.KCache, al.VCache} {
				if len(dst) > 0 {
					if _, err := io.ReadFull(tr, dst); err != nil {
						return nil, fmt.Errorf("eoskv2: read attn layer %d fp16: %w", i, err)
					}
				}
			}
		}
		snap.AttnLayers[i] = al
	}
	gotCRC := crc.Sum32()
	if gotCRC != wantCRC {
		return nil, fmt.Errorf("eoskv2: CRC32 mismatch: got 0x%08x want 0x%08x", gotCRC, wantCRC)
	}
	if err := snap.Validate(); err != nil {
		return nil, err
	}
	return snap, nil
}
