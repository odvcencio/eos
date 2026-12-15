package omni

import (
	"archive/zip"
	"bytes"
	"compress/flate"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"time"
)

// MaxBudgetBytes caps archive size.
const MaxBudgetBytes = 563301

// EditableModel holds editable tables.
type EditableModel struct {
	TokensJSON []byte
	Codes      [8192][64]byte
	Scales     [8192]uint16
	IDFBins    [8192]uint8
	Pool       [9]float32
	Net        [221]float64
	Cues       []byte
}

// ExtractEditable decodes archive.
func ExtractEditable(archive []byte) (*EditableModel, error) {
	model, err := Decode(archive)
	if err != nil {
		return nil, err
	}
	parts, err := readMembers(archive)
	if err != nil {
		return nil, err
	}
	var meta metadata
	if err := json.Unmarshal(parts["meta.json"], &meta); err != nil {
		return nil, err
	}
	if meta.Schema != prefixSchema || parts["rows.u16"] == nil || parts["scales.f16"] != nil || parts["pool.bin"] == nil {
		return nil, fmt.Errorf("not a focus omni archive")
	}
	if meta.Vocab != 8192 || meta.Width != 512 || meta.Bits != 1 || model.VocabSize() != 8192 || model.Dim() != 512 || model.Bits() != 1 {
		return nil, fmt.Errorf("unsupported omni shape")
	}
	codes := parts["codes.bin"]
	rows := parts["rows.u16"]
	pool := parts["pool.bin"]
	if len(codes) != 8192*64 || len(rows) != 8192*2 || len(pool) < 478 {
		return nil, fmt.Errorf("invalid omni member lengths")
	}
	if len(pool) > 478 && (len(pool) < 486 || (len(pool)-478)%4 != 0) {
		return nil, fmt.Errorf("invalid omni rotation length")
	}
	e := &EditableModel{TokensJSON: slices.Clone(parts["tokens.json"])}
	for id := range e.Codes {
		copy(e.Codes[id][:], codes[id*64:])
	}
	for id := range e.Scales {
		raw := binary.LittleEndian.Uint16(rows[2*id:])
		e.Scales[id] = raw >> 3
		e.IDFBins[id] = uint8(raw & 7)
	}
	if e.Scales[0] != 0 || e.IDFBins[0] != 0 {
		return nil, fmt.Errorf("invalid omni padding token")
	}
	for i := range e.Pool {
		e.Pool[i] = math.Float32frombits(binary.LittleEndian.Uint32(pool[4*i:]))
	}
	for i := range e.Net {
		h := binary.LittleEndian.Uint16(pool[36+2*i:])
		v := halfMagnitude(h & 0x7fff)
		e.Net[i] = v
		if h&0x8000 != 0 {
			e.Net[i] = -v
		}
	}
	if len(pool) > 478 {
		e.Cues = slices.Clone(pool[478:])
	}
	return e, nil
}

// Sign reports sign.
func (e *EditableModel) Sign(id, dim int) float64 {
	if (e.Codes[id][dim>>3] >> (dim & 7) & 1) != 0 {
		return 1
	}
	return -1
}

// SetSign sets sign.
func (e *EditableModel) SetSign(id, dim int, pos bool) {
	if pos {
		e.Codes[id][dim>>3] |= byte(1 << (dim & 7))
		return
	}
	e.Codes[id][dim>>3] &^= byte(1 << (dim & 7))
}

// Scale reports scale.
func (e *EditableModel) Scale(id int) float64 {
	return float64(e.Scales[id]) / 8192
}

// SetScale sets scale.
func (e *EditableModel) SetScale(id int, s float64) {
	if id == 0 {
		return
	}
	if math.IsNaN(s) {
		e.Scales[id] = 0
		return
	}
	q := math.Round(s * 8192)
	switch {
	case q <= 0:
		e.Scales[id] = 0
	case q >= 2047:
		e.Scales[id] = 2047
	default:
		e.Scales[id] = uint16(q)
	}
}

// Float64ToHalfBits converts float.
func Float64ToHalfBits(f float64) uint16 {
	bits := math.Float64bits(f)
	sign := uint16(bits>>48) & 0x8000
	exp := int((bits >> 52) & 0x7ff)
	frac := bits & ((uint64(1) << 52) - 1)
	if exp == 0x7ff {
		if frac != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	if exp == 0 {
		return sign
	}
	e := exp - 1023
	m := (uint64(1) << 52) | frac
	if e > 15 {
		return sign | 0x7bff
	}
	if e >= -14 {
		kept := m >> 42
		rem := m & ((uint64(1) << 42) - 1)
		halfway := uint64(1) << 41
		if rem > halfway || (rem == halfway && kept&1 != 0) {
			kept++
		}
		field := e + 15
		if kept == 2048 {
			kept = 1024
			field++
		}
		if field >= 31 {
			return sign | 0x7bff
		}
		return sign | uint16(field<<10) | uint16(kept&1023)
	}
	if e < -25 {
		return sign
	}
	shift := uint(28 - e)
	kept := m >> shift
	rem := m & ((uint64(1) << shift) - 1)
	halfway := uint64(1) << (shift - 1)
	if rem > halfway || (rem == halfway && kept&1 != 0) {
		kept++
	}
	return sign | uint16(kept)
}

// PackOmni packs model.
func (e *EditableModel) PackOmni() ([]byte, error) {
	if e == nil {
		return nil, fmt.Errorf("nil omni model")
	}
	if len(e.TokensJSON) == 0 {
		return nil, fmt.Errorf("missing omni tokens")
	}
	if e.Scales[0] != 0 || e.IDFBins[0] != 0 {
		return nil, fmt.Errorf("invalid omni padding token")
	}
	for id := range e.Scales {
		if e.Scales[id] > 2047 {
			return nil, fmt.Errorf("omni scale out of range at token %d", id)
		}
		if e.IDFBins[id] > 7 {
			return nil, fmt.Errorf("omni idf bin out of range at token %d", id)
		}
	}
	for i, v := range e.Pool {
		lo, hi := 0., 1.
		if i == 2 || i == 3 {
			lo, hi = 1, 4096
		}
		fv := float64(v)
		if !(fv >= lo && fv <= hi) {
			return nil, fmt.Errorf("invalid omni pooling coefficient %d", i)
		}
	}
	if e.Pool[8] == 0 {
		return nil, fmt.Errorf("invalid omni pooling coefficient 8")
	}
	if len(e.Cues) != 0 && (len(e.Cues) < 8 || len(e.Cues) > 260 || len(e.Cues)%4 != 0) {
		return nil, fmt.Errorf("invalid omni rotation length")
	}
	codes := make([]byte, 8192*64)
	for id := range e.Codes {
		copy(codes[id*64:], e.Codes[id][:])
	}
	rows := make([]byte, 8192*2)
	for id := range e.Scales {
		binary.LittleEndian.PutUint16(rows[2*id:], e.Scales[id]<<3|uint16(e.IDFBins[id]))
	}
	pool := make([]byte, 478+len(e.Cues))
	for i, v := range e.Pool {
		binary.LittleEndian.PutUint32(pool[4*i:], math.Float32bits(v))
	}
	for i, v := range e.Net {
		binary.LittleEndian.PutUint16(pool[36+2*i:], Float64ToHalfBits(v))
	}
	copy(pool[478:], e.Cues)
	entries := []struct {
		name string
		data []byte
	}{
		{"tokens.json", e.TokensJSON},
		{"codes.bin", codes},
		{"rows.u16", rows},
		{"pool.bin", pool},
	}
	hashes := make(map[string]string, len(entries))
	for _, entry := range entries {
		sum := sha256.Sum256(entry.data)
		hashes[entry.name] = hex.EncodeToString(sum[:])
	}
	meta := struct {
		Bits   int               `json:"bits"`
		Schema string            `json:"schema"`
		SHA256 map[string]string `json:"sha256"`
		Vocab  int               `json:"vocab"`
		Width  int               `json:"width"`
	}{
		Bits:   1,
		Schema: prefixSchema,
		SHA256: hashes,
		Vocab:  8192,
		Width:  512,
	}
	metaJSON, err := json.Marshal(meta)
	if err != nil {
		return nil, err
	}
	entries = append(entries, struct {
		name string
		data []byte
	}{"meta.json", metaJSON})
	var buf bytes.Buffer
	zw := zip.NewWriter(&buf)
	zw.RegisterCompressor(zip.Deflate, func(w io.Writer) (io.WriteCloser, error) {
		return flate.NewWriter(w, flate.BestCompression)
	})
	for _, entry := range entries {
		fh := &zip.FileHeader{Name: entry.name, Method: zip.Deflate}
		fh.Modified = time.Date(1980, time.January, 1, 0, 0, 0, 0, time.UTC)
		fh.SetMode(0o644)
		w, err := zw.CreateHeader(fh)
		if err != nil {
			return nil, err
		}
		if _, err := w.Write(entry.data); err != nil {
			return nil, err
		}
	}
	if err := zw.Close(); err != nil {
		return nil, err
	}
	out := buf.Bytes()
	if len(out) > MaxBudgetBytes {
		return nil, fmt.Errorf("omni archive exceeds %d bytes", MaxBudgetBytes)
	}
	if _, err := Decode(out); err != nil {
		return nil, err
	}
	return out, nil
}
