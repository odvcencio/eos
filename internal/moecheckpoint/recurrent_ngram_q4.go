package moecheckpoint

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
)

const (
	// NGramFormatBF16 stores PLE n-gram embedding shards verbatim as raw BF16 rows (256 B/row).
	NGramFormatBF16 = "bf16"
	// NGramFormatQ4 stores PLE n-gram embedding shards as asymmetric group-64 4-bit rows
	// (36 B per 64-element group -> 72 B/row for 128-wide RecurrentMoE PLE shards, 3.56x smaller than BF16).
	NGramFormatQ4 = "q4"

	q4NGramGroupSize        = 64
	q4NGramGroupHeaderBytes = 4 // BF16 min + BF16 scale
	q4NGramGroupDataBytes   = q4NGramGroupSize / 2
	q4NGramGroupBytes       = q4NGramGroupHeaderBytes + q4NGramGroupDataBytes
)

// ParseNGramFormat validates an on-disk PLE n-gram table format name.
// Empty defaults to NGramFormatBF16 for Go API backwards compatibility.
func ParseNGramFormat(name string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", NGramFormatBF16:
		return NGramFormatBF16, nil
	case NGramFormatQ4:
		return NGramFormatQ4, nil
	default:
		return "", fmt.Errorf("unknown RecurrentMoE n-gram format %q (expected bf16 or q4)", name)
	}
}

func isNGramTensor(name string) bool {
	return strings.Contains(name, ".ngram_embedding.")
}

func canQ4NGramSpan(t recurrentTensorSpan) bool {
	return isNGramTensor(t.name) &&
		t.dtype == "BF16" &&
		len(t.shape) == 2 &&
		t.shape[0] > 0 &&
		t.shape[1] > 0 &&
		t.shape[1]%q4NGramGroupSize == 0 &&
		t.size == t.shape[0]*t.shape[1]*2
}

func q4RowBytes(cols int64) int64 {
	return (cols / q4NGramGroupSize) * q4NGramGroupBytes
}

func q4ShardBytes(t recurrentTensorSpan) int64 {
	return t.shape[0] * q4RowBytes(t.shape[1])
}

func tensorQ4PathInDir(dir, name string) string {
	return filepath.Join(dir, fmt.Sprintf("tensor-%x.q4row", sha256.Sum256([]byte(name))))
}

func (s *RecurrentSource) tensorQ4Path(name string) string {
	return tensorQ4PathInDir(s.Dir, name)
}

func bf16ToFloat32(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

func float32ToBF16(v float32) uint16 {
	bits := math.Float32bits(v)
	if bits&0x7f800000 == 0x7f800000 {
		if bits&0x007fffff != 0 {
			return uint16((bits >> 16) | 0x0040)
		}
		return uint16(bits >> 16)
	}
	round := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + round) >> 16)
}

// packBF16RowToQ4 quantizes a single BF16 embedding row (len(src) == 2*cols, cols%64 == 0)
// into asymmetric group-64 4-bit layout (len(dst) == q4RowBytes(cols)).
func packBF16RowToQ4(dst, src []byte) {
	groups := len(src) / (2 * q4NGramGroupSize)
	var vals [q4NGramGroupSize]float32
	for g := range groups {
		gSrc := src[g*(2*q4NGramGroupSize) : (g+1)*(2*q4NGramGroupSize)]
		gDst := dst[g*q4NGramGroupBytes : (g+1)*q4NGramGroupBytes]
		minVal := float32(math.Inf(1))
		maxVal := float32(math.Inf(-1))
		for i := range q4NGramGroupSize {
			v := bf16ToFloat32(binary.LittleEndian.Uint16(gSrc[i*2:]))
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				v = 0
			}
			vals[i] = v
			if v < minVal {
				minVal = v
			}
			if v > maxVal {
				maxVal = v
			}
		}
		minU16 := float32ToBF16(minVal)
		minR := bf16ToFloat32(minU16)
		scale := (maxVal - minR) / 15.0
		if scale < 0 {
			scale = 0
		}
		scaleU16 := float32ToBF16(scale)
		scaleR := bf16ToFloat32(scaleU16)
		binary.LittleEndian.PutUint16(gDst[0:2], minU16)
		binary.LittleEndian.PutUint16(gDst[2:4], scaleU16)
		nibbles := gDst[q4NGramGroupHeaderBytes:q4NGramGroupBytes]
		if scaleR == 0 {
			clear(nibbles)
			continue
		}
		invScale := 1.0 / scaleR
		for i := range q4NGramGroupDataBytes {
			f0 := (vals[i*2] - minR) * invScale
			var q0 uint8
			if f0 >= 15 {
				q0 = 15
			} else if f0 > 0 {
				q0 = uint8(f0 + 0.5)
			}
			f1 := (vals[i*2+1] - minR) * invScale
			var q1 uint8
			if f1 >= 15 {
				q1 = 15
			} else if f1 > 0 {
				q1 = uint8(f1 + 0.5)
			}
			nibbles[i] = q0 | (q1 << 4)
		}
	}
}

// unpackQ4RowToBF16 dequantizes a single q4row into raw little-endian BF16 bytes
// using a stack-allocated 16-entry BF16 lookup table per 64-element group.
func unpackQ4RowToBF16(dst, src []byte) {
	groups := len(dst) / (2 * q4NGramGroupSize)
	var lut [16]uint16
	for g := range groups {
		gSrc := src[g*q4NGramGroupBytes : (g+1)*q4NGramGroupBytes]
		gDst := dst[g*(2*q4NGramGroupSize) : (g+1)*(2*q4NGramGroupSize)]
		minF := bf16ToFloat32(binary.LittleEndian.Uint16(gSrc[0:2]))
		scaleF := bf16ToFloat32(binary.LittleEndian.Uint16(gSrc[2:4]))
		for q := range 16 {
			lut[q] = float32ToBF16(minF + float32(q)*scaleF)
		}
		nibbles := gSrc[q4NGramGroupHeaderBytes:q4NGramGroupBytes]
		for i := range q4NGramGroupDataBytes {
			b := nibbles[i]
			binary.LittleEndian.PutUint16(gDst[i*4:], lut[b&0x0f])
			binary.LittleEndian.PutUint16(gDst[i*4+2:], lut[b>>4])
		}
	}
}

func packBF16ReaderToQ4(ctx context.Context, dstPath string, in io.Reader, rows, cols int64) error {
	if rows <= 0 || cols <= 0 || cols%q4NGramGroupSize != 0 {
		return fmt.Errorf("invalid Q4 n-gram dimensions [%d, %d]", rows, cols)
	}
	inRowBytes := int(cols * 2)
	outRowBytes := int(q4RowBytes(cols))
	const chunkRows = 16384
	rawBuf := make([]byte, chunkRows*inRowBytes)
	outBuf := make([]byte, chunkRows*outRowBytes)
	workers := min(runtime.GOMAXPROCS(0), 16)
	if workers < 1 {
		workers = 1
	}
	return recurrentWriteAtomic(dstPath, func(out *os.File) error {
		remaining := rows
		for remaining > 0 {
			if err := ctx.Err(); err != nil {
				return err
			}
			nRows := int(min(remaining, int64(chunkRows)))
			rawSlice := rawBuf[:nRows*inRowBytes]
			if _, err := io.ReadFull(in, rawSlice); err != nil {
				return err
			}
			outSlice := outBuf[:nRows*outRowBytes]
			if nRows < 512 || workers == 1 {
				for r := range nRows {
					packBF16RowToQ4(outSlice[r*outRowBytes:(r+1)*outRowBytes], rawSlice[r*inRowBytes:(r+1)*inRowBytes])
				}
			} else {
				wCount := min(workers, nRows)
				perWorker := (nRows + wCount - 1) / wCount
				var wg sync.WaitGroup
				for w := range wCount {
					start := w * perWorker
					if start >= nRows {
						break
					}
					end := min(start+perWorker, nRows)
					wg.Go(func() {
						for r := start; r < end; r++ {
							packBF16RowToQ4(outSlice[r*outRowBytes:(r+1)*outRowBytes], rawSlice[r*inRowBytes:(r+1)*inRowBytes])
						}
					})
				}
				wg.Wait()
			}
			if _, err := out.Write(outSlice); err != nil {
				return err
			}
			remaining -= int64(nRows)
		}
		return nil
	})
}

// NGramStorageMode describes how PLE n-gram tables are backed in this cache:
// "bf16", "q4", "mixed", or "remote".
func (s *RecurrentSource) NGramStorageMode() string {
	var bf16Count, q4Count, total int
	for name := range s.index.WeightMap {
		if !isNGramTensor(name) {
			continue
		}
		total++
		entry, err := s.openIndexedTensor(name, true)
		if err != nil || entry == nil {
			return "remote"
		}
		if entry.q4RowBytes > 0 {
			q4Count++
		} else {
			bf16Count++
		}
	}
	if total == 0 {
		return "remote"
	}
	switch {
	case q4Count == total:
		return NGramFormatQ4
	case bf16Count == total:
		return NGramFormatBF16
	default:
		return "mixed"
	}
}

// CompactNGramReport summarizes a local BF16 -> Q4 PLE n-gram compaction pass.
type CompactNGramReport struct {
	Shards      int   `json:"shards"`
	Compacted   int   `json:"compacted"`
	Skipped     int   `json:"skipped"`
	BeforeBytes int64 `json:"before_bytes"`
	AfterBytes  int64 `json:"after_bytes"`
	RemovedBF16 bool  `json:"removed_bf16"`
}

// CompactNGramQ4 converts locally cached BF16 PLE n-gram shards into compact
// asymmetric group-64 .q4row files (72 B/row vs 256 B/row = 3.56x smaller).
// When outDir is non-empty, .q4row files are written there and the source
// cache directory is left untouched. When outDir is empty and removeBF16 is
// true, each source .bin shard is deleted only after its .q4row file commits.
func (s *RecurrentSource) CompactNGramQ4(outDir string, removeBF16 bool, progress func(string)) (CompactNGramReport, error) {
	targetDir := s.Dir
	if outDir != "" {
		targetDir = outDir
		if err := os.MkdirAll(targetDir, 0o755); err != nil {
			return CompactNGramReport{}, err
		}
		removeBF16 = false
	}
	var names []string
	for name := range s.index.WeightMap {
		if isNGramTensor(name) {
			names = append(names, name)
		}
	}
	slices.Sort(names)
	if len(names) == 0 {
		return CompactNGramReport{}, fmt.Errorf("checkpoint has no PLE n-gram embedding shards")
	}
	report := CompactNGramReport{Shards: len(names), RemovedBF16: removeBF16}
	for i, name := range names {
		if err := s.ctx.Err(); err != nil {
			return report, err
		}
		t, err := s.readSpan(name, true)
		if err != nil {
			return report, fmt.Errorf("read local header for %s: %w", name, err)
		}
		if !canQ4NGramSpan(t) {
			return report, fmt.Errorf("shard %s (%s %v) is not compatible with Q4 n-gram packing", name, t.dtype, t.shape)
		}
		q4Bytes := q4ShardBytes(t)
		dstPath := tensorQ4PathInDir(targetDir, name)
		srcPath := s.tensorPath(name)
		report.BeforeBytes += t.size
		report.AfterBytes += q4Bytes
		if recurrentSameSize(dstPath, q4Bytes) {
			report.Skipped++
			if removeBF16 && recurrentSameSize(srcPath, t.size) {
				if err := os.Remove(srcPath); err != nil && !os.IsNotExist(err) {
					return report, err
				}
			}
			continue
		}
		if !recurrentSameSize(srcPath, t.size) {
			return report, fmt.Errorf("missing local BF16 shard %s (%s); run eos recurrentMoE prepare --ngram-on-disk --ngram-format q4 first", name, srcPath)
		}
		if progress != nil && (i == 0 || (i+1)%16 == 0 || i+1 == len(names)) {
			progress(fmt.Sprintf("compacting PLE n-gram shard %d/%d (%s -> %.1f MiB)", i+1, len(names), filepath.Base(dstPath), float64(q4Bytes)/(1<<20)))
		}
		srcFile, err := os.Open(srcPath)
		if err != nil {
			return report, err
		}
		packErr := packBF16ReaderToQ4(s.ctx, dstPath, srcFile, t.shape[0], t.shape[1])
		fadviseDontNeed(srcFile)
		_ = srcFile.Close()
		if packErr != nil {
			return report, fmt.Errorf("compact %s: %w", name, packErr)
		}
		report.Compacted++
		if removeBF16 {
			if cached, ok := s.indexedFiles.LoadAndDelete(name); ok {
				_ = cached.(*indexedTensorFile).file.Close()
			}
			if err := os.Remove(srcPath); err != nil && !os.IsNotExist(err) {
				return report, err
			}
		}
	}
	return report, nil
}
