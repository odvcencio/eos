package museglimmer

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
)

type TensorInfo struct {
	Name, Shard, DType  string
	Shape               []int
	DataOffset, ByteLen int64
}

type SafetensorsStore struct {
	dir     string
	tensors map[string]TensorInfo
	files   map[string]*os.File
}

func OpenSafetensorsDir(dir string) (*SafetensorsStore, error) {
	s := &SafetensorsStore{dir: dir, tensors: map[string]TensorInfo{}, files: map[string]*os.File{}}
	shards := []string{}
	indexPath := filepath.Join(dir, "model.safetensors.index.json")
	if b, err := os.ReadFile(indexPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err = json.Unmarshal(b, &idx); err != nil {
			return nil, err
		}
		set := map[string]bool{}
		for _, n := range idx.WeightMap {
			set[n] = true
		}
		for n := range set {
			shards = append(shards, n)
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
			s.Close()
			return nil, err
		}
		s.files[shard] = f
		var lenbuf [8]byte
		if _, err = f.ReadAt(lenbuf[:], 0); err != nil {
			s.Close()
			return nil, fmt.Errorf("read safetensors header length: %w", err)
		}
		hlen := binary.LittleEndian.Uint64(lenbuf[:])
		if hlen > uint64(math.MaxInt) {
			s.Close()
			return nil, fmt.Errorf("safetensors header too large")
		}
		h := make([]byte, int(hlen))
		if _, err = f.ReadAt(h, 8); err != nil {
			s.Close()
			return nil, fmt.Errorf("read safetensors header: %w", err)
		}
		var meta map[string]struct {
			DType   string  `json:"dtype"`
			Shape   []int   `json:"shape"`
			Offsets []int64 `json:"data_offsets"`
		}
		if err = json.Unmarshal(h, &meta); err != nil {
			s.Close()
			return nil, err
		}
		for name, t := range meta {
			if name == "__metadata__" {
				continue
			}
			if len(t.Offsets) != 2 || t.Offsets[0] < 0 || t.Offsets[1] < t.Offsets[0] {
				s.Close()
				return nil, fmt.Errorf("invalid offsets for tensor %s", name)
			}
			s.tensors[name] = TensorInfo{Name: name, Shard: shard, DType: t.DType, Shape: t.Shape, DataOffset: int64(8+hlen) + t.Offsets[0], ByteLen: t.Offsets[1] - t.Offsets[0]}
		}
	}
	return s, nil
}
func (s *SafetensorsStore) Close() error {
	var first error
	for n, f := range s.files {
		if e := f.Close(); e != nil && first == nil {
			first = e
		}
		delete(s.files, n)
	}
	return first
}
func (s *SafetensorsStore) Has(name string) bool { _, ok := s.tensors[name]; return ok }
func (s *SafetensorsStore) Info(name string) (TensorInfo, bool) {
	t, ok := s.tensors[name]
	return t, ok
}
func (s *SafetensorsStore) TensorNames() []string {
	n := make([]string, 0, len(s.tensors))
	for k := range s.tensors {
		n = append(n, k)
	}
	sort.Strings(n)
	return n
}
func (s *SafetensorsStore) ReadRaw(name string) ([]byte, TensorInfo, error) {
	t, ok := s.tensors[name]
	if !ok {
		return nil, t, fmt.Errorf("tensor %q not found", name)
	}
	if t.ByteLen > int64(math.MaxInt) {
		return nil, t, fmt.Errorf("tensor too large")
	}
	b := make([]byte, int(t.ByteLen))
	f := s.files[t.Shard]
	if f == nil {
		return nil, t, fmt.Errorf("shard %q is closed", t.Shard)
	}
	if _, e := f.ReadAt(b, t.DataOffset); e != nil {
		return nil, t, e
	}
	return b, t, nil
}
func (s *SafetensorsStore) ReadFloat32(name string) ([]float32, []int, error) {
	b, t, e := s.ReadRaw(name)
	if e != nil {
		return nil, nil, e
	}
	n := 1
	for _, d := range t.Shape {
		if d < 0 || (d != 0 && n > math.MaxInt/d) {
			return nil, nil, fmt.Errorf("invalid tensor shape")
		}
		n *= d
	}
	out := make([]float32, n)
	switch t.DType {
	case "F32":
		if len(b) != n*4 {
			return nil, nil, fmt.Errorf("invalid F32 byte length")
		}
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
	case "BF16":
		if len(b) != n*2 {
			return nil, nil, fmt.Errorf("invalid BF16 byte length")
		}
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[i*2:])) << 16)
		}
	case "F16":
		if len(b) != n*2 {
			return nil, nil, fmt.Errorf("invalid F16 byte length")
		}
		for i := range out {
			out[i] = halfToFloat32(binary.LittleEndian.Uint16(b[i*2:]))
		}
	default:
		return nil, nil, fmt.Errorf("unsupported dtype %q", t.DType)
	}
	return out, t.Shape, nil
}
func halfToFloat32(h uint16) float32 {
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
func (s *SafetensorsStore) ReadNVFP4(prefix string) (codes, scales []byte, scale2 float32, rows, cols int, err error) {
	var wt TensorInfo
	codes, wt, err = s.ReadRaw(prefix + ".weight")
	if err != nil {
		return
	}
	if len(wt.Shape) != 2 {
		err = fmt.Errorf("NVFP4 weight must be rank two")
		return
	}
	rows, cols = wt.Shape[0], wt.Shape[1]
	scales, _, err = s.ReadRaw(prefix + ".weight_scale")
	if err != nil {
		return
	}
	values, shape, e := s.ReadFloat32(prefix + ".weight_scale_2")
	if e != nil {
		err = e
		return
	}
	if len(values) != 1 {
		err = fmt.Errorf("weight_scale_2 must be scalar")
		return
	}
	_ = shape
	scale2 = values[0]
	return
}
