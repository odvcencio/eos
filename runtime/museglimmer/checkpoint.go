package museglimmer

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

type CheckpointSummary struct {
	Config           Config
	ShardCount       int
	TotalBytes       int64
	TextNVFP4Tensors int
	TextW4A16Tensors int
	TextOtherTensors int
	VisionTensors    int
}

func LoadConfigFile(path string) (Config, error) {
	var c Config
	b, e := os.ReadFile(path)
	if e != nil {
		return c, e
	}
	e = json.Unmarshal(b, &c)
	return c, e
}
func InspectCheckpointDir(dir string) (*CheckpointSummary, error) {
	c, e := LoadConfigFile(filepath.Join(dir, "config.json"))
	if e != nil {
		return nil, e
	}
	b, e := os.ReadFile(filepath.Join(dir, "model.safetensors.index.json"))
	if e != nil {
		return nil, e
	}
	var idx struct {
		Metadata struct {
			TotalSize int64 `json:"total_size"`
		} `json:"metadata"`
		WeightMap map[string]string `json:"weight_map"`
	}
	if e = json.Unmarshal(b, &idx); e != nil {
		return nil, e
	}
	s := &CheckpointSummary{Config: c, TotalBytes: idx.Metadata.TotalSize}
	shards := map[string]bool{}
	for name, shard := range idx.WeightMap {
		shards[shard] = true
		n := strings.ToLower(name)
		if strings.Contains(n, "vision") || strings.Contains(n, "visual") {
			s.VisionTensors++
		} else if strings.Contains(n, "nvfp4") || strings.Contains(n, "weight_scale") {
			s.TextNVFP4Tensors++
		} else if strings.Contains(n, "w4a16") {
			s.TextW4A16Tensors++
		} else {
			s.TextOtherTensors++
		}
	}
	s.ShardCount = len(shards)
	return s, nil
}
func DecodeUE4M3(b byte) float32 {
	if b == 0x7f {
		return 0
	}
	sign := float32(1)
	if b&0x80 != 0 {
		sign = -1
	}
	e := int((b >> 3) & 15)
	m := int(b & 7)
	if e == 0 {
		return sign * float32(m) * pow2(-9)
	}
	return sign * (1 + float32(m)/8) * pow2(e-7)
}
func float32Pow2(n int) float32 {
	if n < -126 {
		return 0
	}
	return float32(uint32(1)<<uint(n+127-127)) * pow2(n)
}
func pow2(n int) float32 {
	if n < 0 {
		return 1 / float32(uint32(1)<<uint(-n))
	}
	return float32(uint32(1) << uint(n))
}
func DecodeFP4E2M1(n byte) float32 {
	n &= 15
	v := []float32{0, .5, 1, 1.5, 2, 3, 4, 6}[n&7]
	if n&8 != 0 {
		return -v
	}
	return v
}
func DequantNVFP4(codes, scales []byte, scale2 float32, rows, cols int) ([]float32, error) {
	if rows < 0 || cols < 0 || cols%16 != 0 || len(codes) != (rows*cols+1)/2 || len(scales) != rows*cols/16 {
		return nil, fmt.Errorf("invalid NVFP4 dimensions or buffer lengths")
	}
	out := make([]float32, rows*cols)
	for i := range out {
		v := codes[i/2]
		if i%2 == 0 {
			v &= 15
		} else {
			v >>= 4
		}
		out[i] = DecodeFP4E2M1(v) * DecodeUE4M3(scales[i/16]) * scale2
	}
	return out, nil
}
func DecodeFP8E4M3(b byte) float32 {
	if b == 0x7f || b == 0xff {
		return 0
	}
	sign := float32(1)
	if b&0x80 != 0 {
		sign = -1
	}
	e := int((b >> 3) & 15)
	m := int(b & 7)
	if e == 0 {
		return sign * float32(m) / 512
	}
	return sign * float32(8+m) * pow2(e-10)
}
func DequantFP8E4M3(codes []byte, scaleInv float32, n int) ([]float32, error) {
	if n < 0 || len(codes) != n {
		return nil, fmt.Errorf("invalid FP8 buffer length")
	}
	out := make([]float32, n)
	for i, b := range codes {
		out[i] = DecodeFP8E4M3(b) * scaleInv
	}
	return out, nil
}

var _ = binary.LittleEndian
