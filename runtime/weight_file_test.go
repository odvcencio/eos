package eosruntime

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
	mll "m31labs.dev/mll"
)

func TestDefaultWeightFilePath(t *testing.T) {
	got := DefaultWeightFilePath("/tmp/tiny_embed_pooled.mll")
	if want := "/tmp/tiny_embed_pooled.weights.mll"; got != want {
		t.Fatalf("weight path = %q, want %q", got, want)
	}
}

func TestWeightFileRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.weights.mll")
	want := NewWeightFile(map[string]*backend.Tensor{
		"token_embedding": backend.NewTensorQ8([]int{3, 2}, []float32{
			1, 0,
			0, 1,
			1, 1,
		}),
		"projection": backend.NewTensorQ8([]int{2, 2}, []float32{
			1, 0,
			0, 1,
		}),
	})
	if err := want.WriteFile(path); err != nil {
		t.Fatalf("write weight file: %v", err)
	}
	got, err := ReadWeightFile(path)
	if err != nil {
		t.Fatalf("read weight file: %v", err)
	}
	if got.Version != want.Version {
		t.Fatalf("version = %q, want %q", got.Version, want.Version)
	}
	if len(got.Weights) != 2 {
		t.Fatalf("weight count = %d, want 2", len(got.Weights))
	}
	assertTensorClose(t, got.Weights["token_embedding"], []int{3, 2}, []float32{
		1, 0,
		0, 1,
		1, 1,
	})
	assertTensorClose(t, got.Weights["projection"], []int{2, 2}, []float32{
		1, 0,
		0, 1,
	})
}

func TestWeightFilePackedQ8AndQ4RoundTripAndSizeShrink(t *testing.T) {
	const rows, cols = 512, 256
	n := rows * cols
	values := make([]float32, n)
	for i := range values {
		// Deterministic spread across [-1.5, 1.5]
		values[i] = float32(((i*37+13)%2003)-1001) / 667.0
	}
	bias := make([]float32, cols)
	for i := range bias {
		bias[i] = float32(i-32) * 0.01
	}

	dir := t.TempDir()
	f32Path := filepath.Join(dir, "f32.weights.mll")
	q8UnpackedPath := filepath.Join(dir, "q8_unpacked.weights.mll")
	q8PackedPath := filepath.Join(dir, "q8_packed.weights.mll")
	q4PackedPath := filepath.Join(dir, "q4_packed.weights.mll")

	f32WF := NewWeightFile(map[string]*backend.Tensor{
		"weight": backend.NewTensorF32([]int{rows, cols}, values),
		"bias":   backend.NewTensorF32([]int{cols}, bias),
	})
	if err := f32WF.WriteFile(f32Path); err != nil {
		t.Fatalf("write f32 weight file: %v", err)
	}

	q8WF := NewWeightFile(map[string]*backend.Tensor{
		"weight": backend.NewTensorQ8([]int{rows, cols}, values),
		"bias":   backend.NewTensorF32([]int{cols}, bias),
	})
	if err := q8WF.WriteFile(q8UnpackedPath); err != nil {
		t.Fatalf("write unpacked q8 weight file: %v", err)
	}
	if err := q8WF.WriteFileWithOptions(q8PackedPath, WeightFileWriteOptions{PackQuantizedWeights: true}); err != nil {
		t.Fatalf("write packed q8 weight file: %v", err)
	}

	q4WF := NewWeightFile(map[string]*backend.Tensor{
		"weight": backend.NewTensorQ4([]int{rows, cols}, values),
		"bias":   backend.NewTensorF32([]int{cols}, bias),
	})
	if err := q4WF.WriteFileWithOptions(q4PackedPath, WeightFileWriteOptions{PackQuantizedWeights: true}); err != nil {
		t.Fatalf("write packed q4 weight file: %v", err)
	}

	// Verify backward-compatible WriteFile matches PackQuantizedWeights: false.
	q8ExplicitUnpackedPath := filepath.Join(dir, "q8_explicit_unpacked.weights.mll")
	if err := q8WF.WriteFileWithOptions(q8ExplicitUnpackedPath, WeightFileWriteOptions{PackQuantizedWeights: false}); err != nil {
		t.Fatalf("write explicit unpacked q8 weight file: %v", err)
	}
	b1, err := os.ReadFile(q8UnpackedPath)
	if err != nil {
		t.Fatalf("read unpacked q8: %v", err)
	}
	b2, err := os.ReadFile(q8ExplicitUnpackedPath)
	if err != nil {
		t.Fatalf("read explicit unpacked q8: %v", err)
	}
	if !bytes.Equal(b1, b2) {
		t.Fatal("WriteFile bytes differ from WriteFileWithOptions(PackQuantizedWeights: false)")
	}

	f32Bytes, _ := os.ReadFile(f32Path)
	q8Bytes, _ := os.ReadFile(q8PackedPath)
	q4Bytes, _ := os.ReadFile(q4PackedPath)

	// f32 tensor is 32,768 B; packed q8 is ~8,192 B (~3.8-4.0x smaller); packed q4 is ~4,096 B (~7-8x smaller).
	q8Ratio := float64(len(f32Bytes)) / float64(len(q8Bytes))
	q4Ratio := float64(len(f32Bytes)) / float64(len(q4Bytes))
	if q8Ratio < 3.5 || q8Ratio > 4.2 {
		t.Fatalf("q8 compression ratio = %.2fx (f32=%d, q8=%d), want ~4x", q8Ratio, len(f32Bytes), len(q8Bytes))
	}
	if q4Ratio < 6.5 || q4Ratio > 8.5 {
		t.Fatalf("q4 compression ratio = %.2fx (f32=%d, q4=%d), want ~8x", q4Ratio, len(f32Bytes), len(q4Bytes))
	}

	// Verify MLL TNSR section storage dtypes and byte lengths directly.
	assertPackedTNSR := func(raw []byte, wantDType mll.DType, wantBytes int) {
		t.Helper()
		reader, err := mll.ReadBytes(raw, mll.WithDigestVerification())
		if err != nil {
			t.Fatalf("mll.ReadBytes: %v", err)
		}
		strgBody, _ := reader.Section(mll.TagSTRG)
		strg, err := mll.ReadStringTable(strgBody)
		if err != nil {
			t.Fatalf("ReadStringTable: %v", err)
		}
		tnsrBody, _ := reader.Section(mll.TagTNSR)
		tnsr, err := mll.ReadTnsrSection(tnsrBody)
		if err != nil {
			t.Fatalf("ReadTnsrSection: %v", err)
		}
		for _, entry := range tnsr.Tensors {
			if strg.At(entry.NameIdx) == "weight" {
				if entry.DType != wantDType {
					t.Fatalf("storage dtype = %v, want %v", entry.DType, wantDType)
				}
				if len(entry.Data) != wantBytes {
					t.Fatalf("packed data len = %d, want %d", len(entry.Data), wantBytes)
				}
				return
			}
		}
		t.Fatal("missing weight tensor in TNSR")
	}
	assertPackedTNSR(q8Bytes, mll.DTypeQ8, n)
	assertPackedTNSR(q4Bytes, mll.DTypeQ4, (n+1)/2)

	// Verify round-trip dequantized values match fake-quant grid.
	gotQ8, err := ReadWeightFile(q8PackedPath)
	if err != nil {
		t.Fatalf("read packed q8: %v", err)
	}
	if gotQ8.Weights["weight"].DType != "q8" || gotQ8.Weights["bias"].DType != "f32" {
		t.Fatalf("q8 round-trip dtypes: weight=%q bias=%q", gotQ8.Weights["weight"].DType, gotQ8.Weights["bias"].DType)
	}
	wantQ8 := append([]float32(nil), values...)
	fakeQuantizeDataInPlace(wantQ8, 8)
	for i := range wantQ8 {
		if diff := math.Abs(float64(gotQ8.Weights["weight"].F32[i] - wantQ8[i])); diff > 1e-6 {
			t.Fatalf("q8[%d] = %v, want %v (diff=%v)", i, gotQ8.Weights["weight"].F32[i], wantQ8[i], diff)
		}
	}

	gotQ4, err := ReadWeightFile(q4PackedPath)
	if err != nil {
		t.Fatalf("read packed q4: %v", err)
	}
	if gotQ4.Weights["weight"].DType != "q4" || gotQ4.Weights["bias"].DType != "f32" {
		t.Fatalf("q4 round-trip dtypes: weight=%q bias=%q", gotQ4.Weights["weight"].DType, gotQ4.Weights["bias"].DType)
	}
	wantQ4 := append([]float32(nil), values...)
	fakeQuantizeDataInPlace(wantQ4, 4)
	for i := range wantQ4 {
		if diff := math.Abs(float64(gotQ4.Weights["weight"].F32[i] - wantQ4[i])); diff > 1e-6 {
			t.Fatalf("q4[%d] = %v, want %v (diff=%v)", i, gotQ4.Weights["weight"].F32[i], wantQ4[i], diff)
		}
	}
}

func TestWeightFilePerRowScalesQ8AndQ4WithOutlierAndZeroRows(t *testing.T) {
	// Use odd column count (5) to exercise odd-width q4 nibble alignment across rows.
	const rows, cols = 4, 5
	values := []float32{
		// Row 0: small dynamic range [-0.1, 0.1]
		0.05, -0.08, 0.03, -0.02, 0.10,
		// Row 1: 100x outlier row [-100, 100]
		100.0, -80.0, 50.0, -25.0, 10.0,
		// Row 2: all-zero row (scale = 0, q8=0 / q4=offset-8)
		0, 0, 0, 0, 0,
		// Row 3: moderate dynamic range [-1.0, 1.0]
		-0.75, 0.50, -0.25, 1.0, -0.10,
	}

	dir := t.TempDir()
	for _, tc := range []struct {
		dtype      string
		makeTensor func([]int, []float32) *backend.Tensor
		wantMLL    mll.DType
		wantBytes  int
		maxRow0Err float64
	}{
		{
			dtype:      "q8",
			makeTensor: backend.NewTensorQ8,
			wantMLL:    mll.DTypeQ8,
			wantBytes:  rows * cols,
			maxRow0Err: 0.002,
		},
		{
			dtype:      "q4",
			makeTensor: backend.NewTensorQ4,
			wantMLL:    mll.DTypeQ4,
			wantBytes:  (rows*cols + 1) / 2,
			maxRow0Err: 0.02,
		},
	} {
		t.Run(tc.dtype, func(t *testing.T) {
			wf := NewWeightFile(map[string]*backend.Tensor{
				"w": tc.makeTensor([]int{rows, cols}, values),
			})
			perTensorPath := filepath.Join(dir, tc.dtype+"_pertensor.weights.mll")
			perRowPath := filepath.Join(dir, tc.dtype+"_perrow.weights.mll")
			if err := wf.WriteFileWithOptions(perTensorPath, WeightFileWriteOptions{PackQuantizedWeights: true}); err != nil {
				t.Fatalf("write per-tensor %s: %v", tc.dtype, err)
			}
			if err := wf.WriteFileWithOptions(perRowPath, WeightFileWriteOptions{PackQuantizedWeights: true, PerRowScales: true}); err != nil {
				t.Fatalf("write per-row %s: %v", tc.dtype, err)
			}

			perRowRaw, err := os.ReadFile(perRowPath)
			if err != nil {
				t.Fatalf("read per-row raw: %v", err)
			}
			reader, err := mll.ReadBytes(perRowRaw, mll.WithDigestVerification())
			if err != nil {
				t.Fatalf("mll.ReadBytes: %v", err)
			}
			tnsrBody, _ := reader.Section(mll.TagTNSR)
			tnsr, err := mll.ReadTnsrSection(tnsrBody)
			if err != nil {
				t.Fatalf("ReadTnsrSection: %v", err)
			}
			if len(tnsr.Tensors) != 1 || tnsr.Tensors[0].DType != tc.wantMLL || len(tnsr.Tensors[0].Data) != tc.wantBytes {
				t.Fatalf("TNSR entry = %+v, want dtype=%v bytes=%d", tnsr.Tensors[0], tc.wantMLL, tc.wantBytes)
			}
			xwgtBody, ok := reader.Section(tagXWGT)
			if !ok {
				t.Fatal("missing XWGT section")
			}
			var meta weightFileMLLMetadata
			if err := json.Unmarshal(xwgtBody, &meta); err != nil {
				t.Fatalf("unmarshal XWGT: %v", err)
			}
			if len(meta.TensorRowScales["w"]) != rows || meta.TensorRowScales["w"][2] != 0 {
				t.Fatalf("tensor_row_scales = %+v, want len %d with zero row 2", meta.TensorRowScales["w"], rows)
			}

			perTensorWF, err := ReadWeightFile(perTensorPath)
			if err != nil {
				t.Fatalf("read per-tensor: %v", err)
			}
			perRowWF, err := ReadWeightFile(perRowPath)
			if err != nil {
				t.Fatalf("read per-row: %v", err)
			}
			ptVals := perTensorWF.Weights["w"].F32
			prVals := perRowWF.Weights["w"].F32

			maxAbsErr := func(got, want []float32) float64 {
				best := 0.0
				for i := range want {
					if d := math.Abs(float64(got[i] - want[i])); d > best {
						best = d
					}
				}
				return best
			}
			ptRow0Err := maxAbsErr(ptVals[:cols], values[:cols])
			prRow0Err := maxAbsErr(prVals[:cols], values[:cols])
			if prRow0Err > tc.maxRow0Err || prRow0Err >= ptRow0Err/10.0 {
				t.Fatalf("%s row 0 error did not drop dramatically: per_row=%g per_tensor=%g", tc.dtype, prRow0Err, ptRow0Err)
			}
			for c := 0; c < cols; c++ {
				if prVals[2*cols+c] != 0 {
					t.Fatalf("%s zero row[%d] = %v, want 0", tc.dtype, c, prVals[2*cols+c])
				}
			}

			// Corrupting a zero-scale row's code must be rejected instead of silently zeroed.
			corruptEntry := tnsr.Tensors[0]
			corruptEntry.Data = append([]byte(nil), corruptEntry.Data...)
			zeroRowElem := 2 * cols
			if tc.dtype == "q8" {
				corruptEntry.Data[zeroRowElem] = 1
			} else {
				// Flip low/high nibble at zeroRowElem away from offset-8.
				if zeroRowElem%2 == 0 {
					corruptEntry.Data[zeroRowElem/2] = (corruptEntry.Data[zeroRowElem/2] & 0xf0) | 0x09
				} else {
					corruptEntry.Data[zeroRowElem/2] = (corruptEntry.Data[zeroRowElem/2] & 0x0f) | (0x09 << 4)
				}
			}
			if _, err := decodeTensorEntry(corruptEntry, tc.dtype, 0, meta.TensorRowScales["w"]); err == nil || !strings.Contains(err.Error(), "non-zero codes") {
				t.Fatalf("corrupt zero row decode err = %v, want non-zero codes rejection", err)
			}
		})
	}
}
