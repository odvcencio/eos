package nemotronh

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

func TestQ4AndTQ3HadamardRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(123))
	rows, cols := 32, 128
	w := randSlice(rng, rows*cols, 0.5)
	// Inject a strong outlier channel to test Hadamard spreading.
	for r := 0; r < rows; r++ {
		w[r*cols+3] *= 10.0
	}
	x := randSlice(rng, cols, 0.5)
	refOut := make([]float32, rows)
	LinearF32(x, w, nil, 1, cols, rows, refOut)

	q4, err := PackQ4_0(w, rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	q4Out := make([]float32, rows)
	if err := Q4_0GEMV(q4, x, q4Out); err != nil {
		t.Fatal(err)
	}
	q4Row := make([]float32, cols)
	if err := UnpackQ4_0Row(q4, 0, q4Row); err != nil {
		t.Fatal(err)
	}
	q4Cos := CosineSimilarity(refOut, q4Out)
	if q4Cos < 0.99 {
		t.Fatalf("Q4_0 GEMV cosine too low: %.6f", q4Cos)
	}

	tq3Plain, err := PackTQ3(w, rows, cols, false)
	if err != nil {
		t.Fatal(err)
	}
	tq3PlainOut := make([]float32, rows)
	if err := TQ3GEMV(tq3Plain, x, tq3PlainOut); err != nil {
		t.Fatal(err)
	}

	tq3Had, err := PackTQ3(w, rows, cols, true)
	if err != nil {
		t.Fatal(err)
	}
	tq3HadOut := make([]float32, rows)
	if err := TQ3GEMV(tq3Had, x, tq3HadOut); err != nil {
		t.Fatal(err)
	}
	hadRow := make([]float32, cols)
	if err := UnpackTQ3Row(tq3Had, 0, hadRow); err != nil {
		t.Fatal(err)
	}
	t.Logf("Quant GEMV cosine vs FP32 (with 10x outlier): Q4_0=%.6f TQ3_plain=%.6f TQ3_hadamard=%.6f",
		q4Cos, CosineSimilarity(refOut, tq3PlainOut), CosineSimilarity(refOut, tq3HadOut))
	if CosineSimilarity(refOut, tq3HadOut) < 0.95 {
		t.Fatalf("TQ3 Hadamard cosine too low: %.6f", CosineSimilarity(refOut, tq3HadOut))
	}
	if CosineSimilarity(w[:cols], hadRow) < 0.90 {
		t.Fatalf("TQ3 Hadamard unpack row cosine too low: %.6f", CosineSimilarity(w[:cols], hadRow))
	}
}

func TestEOSKV2RoundTripAndCRC(t *testing.T) {
	cfg := DefaultCascade3Config()
	// Verify full Cascade-3 wire size at seqLen=64 without allocating huge arrays in test? No, 48MB is fine!
	cache, err := NewHybridStateCache(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(77))
	// Populate deterministic non-zero data across all 23 Mamba + 6 Attn layers.
	for _, li := range cache.MambaOrder {
		st := cache.MambaStates[li]
		st.ConvState[0] = float32(li) + 0.25
		st.ConvState[len(st.ConvState)-1] = -float32(li) * 0.1
		st.SSMState[0] = float32(li)*0.5 + 1.0
		st.SSMState[len(st.SSMState)-1] = -0.75
	}
	seqLen := 16
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	for _, li := range cache.AttnOrder {
		kv := cache.AttnCaches[li]
		for tok := 0; tok < seqLen; tok++ {
			k := randSlice(rng, kvDim, 0.5)
			v := randSlice(rng, kvDim, 0.5)
			if err := kv.AppendToken(k, v); err != nil {
				t.Fatal(err)
			}
		}
	}

	// Test FP16 Mamba state + Q4 KV (23M + 6*, compact wire payload).
	snap, err := cache.ExportEOSKV2(42, true)
	if err != nil {
		t.Fatal(err)
	}
	wantSize, err := snap.WireSize()
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := EncodeHybridState(&buf, snap); err != nil {
		t.Fatal(err)
	}
	if int64(buf.Len()) != wantSize {
		t.Fatalf("wire size mismatch: got %d want %d", buf.Len(), wantSize)
	}
	if !bytes.Equal(buf.Bytes()[:8], []byte("EOSKV2\x00\x00")) {
		t.Fatalf("bad magic: %q", buf.Bytes()[:8])
	}
	decoded, err := DecodeHybridState(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if len(decoded.MambaLayers) != 23 || len(decoded.AttnLayers) != 6 {
		t.Fatalf("unexpected layer counts: %dM %dA", len(decoded.MambaLayers), len(decoded.AttnLayers))
	}
	if decoded.FirstToken != 42 || decoded.SeqLen != seqLen {
		t.Fatalf("unexpected metadata: firstTok=%d seqLen=%d", decoded.FirstToken, decoded.SeqLen)
	}
	dst, err := NewHybridStateCache(cfg, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := dst.ImportEOSKV2(decoded); err != nil {
		t.Fatal(err)
	}
	for _, li := range cache.MambaOrder {
		if dst.MambaStates[li].ConvState[0] != cache.MambaStates[li].ConvState[0] {
			t.Fatalf("mamba layer %d conv mismatch", li)
		}
		if dst.MambaStates[li].SSMState[0] != cache.MambaStates[li].SSMState[0] {
			t.Fatalf("mamba layer %d ssm mismatch", li)
		}
	}
	for _, li := range cache.AttnOrder {
		if !bytes.Equal(dst.AttnCaches[li].KCodes, cache.AttnCaches[li].KCodes) {
			t.Fatalf("attn layer %d KCodes mismatch", li)
		}
		if !bytes.Equal(dst.AttnCaches[li].VCodes, cache.AttnCaches[li].VCodes) {
			t.Fatalf("attn layer %d VCodes mismatch", li)
		}
	}

	// Corrupt one byte and verify CRC32 rejection.
	corrupt := append([]byte(nil), buf.Bytes()...)
	corrupt[len(corrupt)-1] ^= 0x01
	if _, err := DecodeHybridState(bytes.NewReader(corrupt)); err == nil {
		t.Fatal("expected CRC32 failure on corrupted EOSKV2 stream")
	}

	t.Logf("EOSKV2 Cascade-3 (23M FP16 + 6* Q4, seq=%d): wire=%d bytes (%.2f MiB)",
		seqLen, buf.Len(), float64(buf.Len())/(1<<20))
}

func TestSafetensorsStreamingReader(t *testing.T) {
	dir := t.TempDir()
	// Build a tiny valid safetensors file with backbone.layers.0.mixer.A_log (F32, [4]).
	data := make([]byte, 16)
	vals := []float32{1.0, 2.0, -3.5, 4.25}
	for i, v := range vals {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(v))
	}
	hdr := `{"backbone.layers.0.mixer.A_log":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"backbone.layers.1.mixer.D":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}`
	var raw bytes.Buffer
	var lbuf [8]byte
	binary.LittleEndian.PutUint64(lbuf[:], uint64(len(hdr)))
	raw.Write(lbuf[:])
	raw.WriteString(hdr)
	raw.Write(data)
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), raw.Bytes(), 0644); err != nil {
		t.Fatal(err)
	}
	sr, err := OpenSafetensors(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer sr.Close()

	l0 := sr.LayerTensorNames(0)
	if len(l0) != 1 || l0[0] != "backbone.layers.0.mixer.A_log" {
		t.Fatalf("unexpected layer 0 tensors: %v", l0)
	}
	got, shape, err := sr.ReadFloat32("backbone.layers.0.mixer.A_log")
	if err != nil {
		t.Fatal(err)
	}
	if len(shape) != 1 || shape[0] != 4 || maxAbsDiff(got, vals) != 0 {
		t.Fatalf("unexpected tensor values: got=%v shape=%v", got, shape)
	}
	var streamed []byte
	if err := sr.StreamTensor("backbone.layers.0.mixer.A_log", 6, func(chunk []byte, off int64) error {
		streamed = append(streamed, chunk...)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(streamed, data) {
		t.Fatalf("streamed bytes mismatch")
	}
}
