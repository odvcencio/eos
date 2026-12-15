package moecheckpoint

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	eos "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func TestDecodeF8E4M3FNAndRoundBF16(t *testing.T) {
	cases := []struct {
		b    byte
		want float32
		nan  bool
	}{
		{0x00, 0, false},
		{0x38, 1, false},
		{0x3C, 1.5, false},
		{0xBC, -1.5, false},
		{0x01, 0.001953125, false},
		{0x07, 0.013671875, false},
		{0x7E, 448, false},
		{0xFE, -448, false},
		{0x7F, 0, true},
		{0xFF, 0, true},
	}
	for _, tc := range cases {
		got := DecodeF8E4M3FN(tc.b)
		if tc.nan {
			if !math.IsNaN(float64(got)) {
				t.Errorf("DecodeF8E4M3FN(%#02x) = %v, want NaN", tc.b, got)
			}
			continue
		}
		if got != tc.want {
			t.Errorf("DecodeF8E4M3FN(%#02x) = %v, want %v", tc.b, got, tc.want)
		}
	}
	if got := DecodeF8E4M3FN(0x80); got != 0 || !math.Signbit(float64(got)) {
		t.Errorf("DecodeF8E4M3FN(0x80) = %v (signbit=%v), want negative zero", got, math.Signbit(float64(got)))
	}
	roundCases := []struct{ in, want float32 }{
		{1, 1},
		{1.00390625, 1},
		{1.01171875, 1.015625},
		{-1.00390625, -1},
		{-1.01171875, -1.015625},
		{0.001953125, 0.001953125},
	}
	for _, tc := range roundCases {
		if got := RoundBF16(tc.in); got != tc.want {
			t.Errorf("RoundBF16(%v) = %v, want %v", tc.in, got, tc.want)
		}
	}
	if got := RoundBF16(float32(math.Copysign(0, -1))); got != 0 || !math.Signbit(float64(got)) {
		t.Errorf("RoundBF16(-0) lost sign: %v", got)
	}
}

func TestDequantizeNVFP4Matrix(t *testing.T) {
	codes := make([]byte, 16)
	codes[0] = 0x21
	codes[1] = 0xF8
	codes[8] = 0x11
	scales := []byte{0x40, 0x38}
	got, err := DequantizeNVFP4Matrix(codes, scales, 10, 5, 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, 32)
	want[0] = 2
	want[1] = 4
	want[3] = -24
	want[16] = 1
	want[17] = 1
	if !slices.Equal(got, want) {
		t.Fatalf("NVFP4 dequant = %v, want %v", got, want)
	}
	if !math.Signbit(float64(got[2])) {
		t.Fatalf("NVFP4 negative zero at index 2 lost sign: %v", got[2])
	}
	if _, err := DequantizeNVFP4Matrix(codes, scales, 1, 0, 1, 32); err == nil {
		t.Fatal("expected zero denom error")
	}
	if _, err := DequantizeNVFP4Matrix(codes[:1], scales, 1, 1, 1, 32); err == nil {
		t.Fatal("expected short codes error")
	}
	if _, err := DequantizeNVFP4Matrix(codes, scales[:1], 1, 1, 1, 32); err == nil {
		t.Fatal("expected short scales error")
	}
}

func TestDequantizeMXFP8Matrix(t *testing.T) {
	weights := make([]byte, 64)
	for i := range 32 {
		weights[i] = 0x38
	}
	for i := 32; i < 64; i++ {
		weights[i] = 0x3C
	}
	weights[32] = 0x01
	scales := []byte{127, 129}
	got, err := DequantizeMXFP8Matrix(weights, scales, 2, 32)
	if err != nil {
		t.Fatal(err)
	}
	want := make([]float32, 64)
	for i := range 32 {
		want[i] = 1
	}
	want[32] = 0.0078125
	for i := 33; i < 64; i++ {
		want[i] = 6
	}
	if !slices.Equal(got, want) {
		t.Fatalf("MXFP8 dequant = %v, want %v", got, want)
	}
	if _, err := DequantizeMXFP8Matrix(weights[:1], scales, 2, 32); err == nil {
		t.Fatal("expected short weights error")
	}
	if _, err := DequantizeMXFP8Matrix(weights, scales[:1], 2, 32); err == nil {
		t.Fatal("expected short scales error")
	}
}

func TestDeinterleaveGateUpRows(t *testing.T) {
	src := []float32{0, 0, 1, 1, 2, 2, 3, 3}
	got, err := DeinterleaveGateUpRows(src, 4, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{0, 0, 2, 2, 1, 1, 3, 3}
	if !slices.Equal(got, want) {
		t.Fatalf("deinterleave = %v, want %v", got, want)
	}
	if _, err := DeinterleaveGateUpRows(src, 3, 2); err == nil {
		t.Fatal("expected odd rows error")
	}
	if _, err := DeinterleaveGateUpRows(src, 4, 3); err == nil {
		t.Fatal("expected length error")
	}
}

func encodeBF16Values(values []float32) []byte {
	out := make([]byte, len(values)*2)
	for i, v := range values {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(math.Float32bits(RoundBF16(v))>>16))
	}
	return out
}

func encodeF32Values(values []float32) []byte {
	out := make([]byte, len(values)*4)
	for i, v := range values {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func packExpected(t *testing.T, values []float32, rows, cols int) []byte {
	t.Helper()
	raw := encodeF32Values(values)
	data := eos.SafeTensorData{Name: "expected", DType: "F32", Shape: []int64{int64(rows), int64(cols)}, ByteLength: int64(len(raw)), Bytes: raw}
	packed, err := eos.PackRoutedExpertWeights(data, rows, cols, backend.ExpertTQ3)
	if err != nil {
		t.Fatal(err)
	}
	return packed
}

func concatBytes(parts [][]byte) []byte {
	var out []byte
	for _, part := range parts {
		out = append(out, part...)
	}
	return out
}

func makeBF16ExpertData(experts, rows, cols int, value func(e, row, col int) float32) ([]byte, [][]float32) {
	rawParts := make([][]byte, experts)
	expected := make([][]float32, experts)
	for e := range experts {
		values := make([]float32, rows*cols)
		for row := range rows {
			for col := range cols {
				values[row*cols+col] = RoundBF16(value(e, row, col))
			}
		}
		rawParts[e] = encodeBF16Values(values)
		expected[e] = values
	}
	return concatBytes(rawParts), expected
}

func makeMXExpertData(t *testing.T, experts, rows, cols int, code func(e, row, col int) byte, scaleForExpert func(e int) byte) ([]byte, []byte, [][]float32) {
	t.Helper()
	weightParts := make([][]byte, experts)
	scaleParts := make([][]byte, experts)
	expected := make([][]float32, experts)
	scalesPerRow := cols / 32
	for e := range experts {
		weights := make([]byte, rows*cols)
		for row := range rows {
			for col := range cols {
				weights[row*cols+col] = code(e, row, col)
			}
		}
		scales := make([]byte, rows*scalesPerRow)
		for i := range scales {
			scales[i] = scaleForExpert(e)
		}
		values, err := DequantizeMXFP8Matrix(weights, scales, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		weightParts[e] = weights
		scaleParts[e] = scales
		expected[e] = values
	}
	return concatBytes(weightParts), concatBytes(scaleParts), expected
}

func makeNVFP4ExpertData(t *testing.T, experts, rows, packedCols int, code func(e, row, byteCol int) byte, scaleForExpert func(e int) byte) ([]byte, []byte, [][]float32) {
	t.Helper()
	cols := packedCols * 2
	codeParts := make([][]byte, experts)
	scaleParts := make([][]byte, experts)
	expected := make([][]float32, experts)
	for e := range experts {
		codes := make([]byte, rows*packedCols)
		for row := range rows {
			for byteCol := range packedCols {
				codes[row*packedCols+byteCol] = code(e, row, byteCol)
			}
		}
		scales := make([]byte, rows*(cols/16))
		for i := range scales {
			scales[i] = scaleForExpert(e)
		}
		values, err := DequantizeNVFP4Matrix(codes, scales, 448, 448, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		codeParts[e] = codes
		scaleParts[e] = scales
		expected[e] = values
	}
	return concatBytes(codeParts), concatBytes(scaleParts), expected
}

type testTensor struct {
	dtype string
	shape []int64
	data  []byte
}

func buildTestSafetensors(t *testing.T, tensors map[string]testTensor) []byte {
	t.Helper()
	type headerEntry struct {
		DType       string  `json:"dtype"`
		Shape       []int64 `json:"shape"`
		DataOffsets [2]int64 `json:"data_offsets"`
	}
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	header := make(map[string]headerEntry, len(tensors))
	var payload bytes.Buffer
	var offset int64
	for _, name := range names {
		tensor := tensors[name]
		shape := tensor.shape
		if shape == nil {
			shape = []int64{}
		}
		header[name] = headerEntry{DType: tensor.dtype, Shape: shape, DataOffsets: [2]int64{offset, offset + int64(len(tensor.data))}}
		payload.Write(tensor.data)
		offset += int64(len(tensor.data))
	}
	headerBytes, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	var file bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerBytes)))
	file.Write(lenBuf[:])
	file.Write(headerBytes)
	file.Write(payload.Bytes())
	return file.Bytes()
}

func writeTestSafetensors(t *testing.T, dir string, tensors map[string]testTensor) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "model-00001-of-00001.safetensors"), buildTestSafetensors(t, tensors), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestOpenLocalPrepareExpertBanksRead(t *testing.T) {
	const experts = 2
	const hidden = 128
	const width = 128
	const layers = 3
	dir := t.TempDir()
	tensors := map[string]testTensor{}
	expectedGate := make([][][]byte, layers)
	expectedDown := make([][][]byte, layers)

	denseValues := make([]float32, 4*hidden)
	for i := range denseValues {
		denseValues[i] = float32(i) * 0.5
	}
	denseData := encodeBF16Values(denseValues)
	const denseName = "model.llm.embed_tokens.weight"
	tensors[denseName] = testTensor{dtype: "BF16", shape: []int64{4, hidden}, data: denseData}
	const visualName = "model.visual.patch.weight"
	tensors[visualName] = testTensor{dtype: "BF16", shape: []int64{2, 2}, data: encodeBF16Values([]float32{1, 2, 3, 4})}

	expertName := func(layer int, kind string) string {
		return fmt.Sprintf("model.llm.layers.%d.mlp.experts.%s_weight", layer, kind)
	}
	addExpected := func(layer int, gateValues, downValues [][]float32) {
		expectedGate[layer] = make([][]byte, experts)
		for e := range experts {
			gate, err := DeinterleaveGateUpRows(gateValues[e], 2*width, hidden)
			if err != nil {
				t.Fatal(err)
			}
			expectedGate[layer][e] = packExpected(t, gate, 2*width, hidden)
		}
		expectedDown[layer] = make([][]byte, experts)
		for e := range experts {
			expectedDown[layer][e] = packExpected(t, downValues[e], hidden, width)
		}
	}

	// Layer 0: BF16 fallback.
	{
		w13Data, w13Values := makeBF16ExpertData(experts, 2*width, hidden, func(e, row, col int) float32 {
			return float32(row)*0.25 + float32(e)*0.5 + float32(col%4)*0.125
		})
		w2Data, w2Values := makeBF16ExpertData(experts, hidden, width, func(e, row, col int) float32 {
			return float32(row)*0.25 - float32(e) + float32(col%2)*0.5
		})
		tensors[expertName(0, "w13")] = testTensor{dtype: "BF16", shape: []int64{experts, 2 * width, hidden}, data: w13Data}
		tensors[expertName(0, "w2")] = testTensor{dtype: "BF16", shape: []int64{experts, hidden, width}, data: w2Data}
		addExpected(0, w13Values, w2Values)
	}

	// Layer 1: MXFP8.
	{
		fp8Codes := []byte{0x38, 0x3C, 0xB8, 0x00, 0x40}
		scaleFor := func(e int) byte { return byte(127 + e) }
		w13Data, w13Scales, w13Values := makeMXExpertData(t, experts, 2*width, hidden, func(e, row, col int) byte {
			return fp8Codes[(row+col+e)%len(fp8Codes)]
		}, scaleFor)
		w2Data, w2Scales, w2Values := makeMXExpertData(t, experts, hidden, width, func(e, row, col int) byte {
			return fp8Codes[(row+2*col+e)%len(fp8Codes)]
		}, scaleFor)
		tensors[expertName(1, "w13")] = testTensor{dtype: "F8_E4M3", shape: []int64{experts, 2 * width, hidden}, data: w13Data}
		tensors[expertName(1, "w13")+"_scale"] = testTensor{dtype: "U8", shape: []int64{experts, 2 * width, hidden / 32}, data: w13Scales}
		tensors[expertName(1, "w2")] = testTensor{dtype: "U8", shape: []int64{experts, hidden, width}, data: w2Data}
		tensors[expertName(1, "w2")+"_scale"] = testTensor{dtype: "U8", shape: []int64{experts, hidden, width / 32}, data: w2Scales}
		addExpected(1, w13Values, w2Values)
	}

	// Layer 2: NVFP4 with amax=448 and denom=448.
	{
		codeBytes := []byte{0x11, 0x21, 0x87, 0x3C}
		scaleFor := func(e int) byte {
			if e == 0 {
				return 0x38
			}
			return 0x40
		}
		w13Data, w13Scales, w13Values := makeNVFP4ExpertData(t, experts, 2*width, hidden/2, func(e, row, byteCol int) byte {
			return codeBytes[(row+byteCol+e)%len(codeBytes)]
		}, scaleFor)
		w2Data, w2Scales, w2Values := makeNVFP4ExpertData(t, experts, hidden, width/2, func(e, row, byteCol int) byte {
			return codeBytes[(row+2*byteCol+e)%len(codeBytes)]
		}, scaleFor)
		amaxData := encodeF32Values([]float32{448})
		tensors[expertName(2, "w13")] = testTensor{dtype: "U8", shape: []int64{experts, 2 * width, hidden / 2}, data: w13Data}
		tensors[expertName(2, "w13")+"_scale"] = testTensor{dtype: "F8_E4M3", shape: []int64{experts, 2 * width, hidden / 16}, data: w13Scales}
		tensors[expertName(2, "w13")+"_amax"] = testTensor{dtype: "F32", shape: []int64{}, data: amaxData}
		tensors[expertName(2, "w2")] = testTensor{dtype: "U8", shape: []int64{experts, hidden, width / 2}, data: w2Data}
		tensors[expertName(2, "w2")+"_scale"] = testTensor{dtype: "F8_E4M3", shape: []int64{experts, hidden, width / 16}, data: w2Scales}
		tensors[expertName(2, "w2")+"_amax"] = testTensor{dtype: "F32", shape: []int64{}, data: amaxData}
		addExpected(2, w13Values, w2Values)
	}

	writeTestSafetensors(t, dir, tensors)
	config := `{"model_type":"looped_moe_text","vocab_size":256,"hidden_size":128,"num_hidden_layers":3,"num_experts":2,"expert_intermediate_size":128,"intermediate_size":128}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}

	src, err := OpenLocal(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := src.PlanPrepare(PrepareOptions{ExpertPacking: backend.ExpertTQ3})
	if err != nil {
		t.Fatal(err)
	}
	if plan.DownloadBytes != 0 || plan.RetainedBytes <= 0 || plan.PeakStagingBytes <= 0 || plan.EstimatedVRAMBytes <= 0 || plan.RemainingRanges <= 0 {
		t.Fatalf("unexpected local plan %+v", plan)
	}
	if err := src.Prepare(PrepareOptions{ExpertFormats: []backend.ExpertPacking{backend.ExpertTQ3}}); err != nil {
		t.Fatal(err)
	}

	reader, total, err := src.ExpertBanks(backend.ExpertTQ3)
	if err != nil {
		t.Fatal(err)
	}
	gateBytes := backend.ExpertTQ3.MatrixBytes(2*width, hidden)
	downBytes := backend.ExpertTQ3.MatrixBytes(hidden, width)
	wantTotal := int64(layers * experts * (gateBytes + downBytes))
	if total != wantTotal {
		t.Fatalf("bank total = %d, want %d", total, wantTotal)
	}
	for layer := range layers {
		gate, err := reader(layer, false)
		if err != nil {
			t.Fatal(err)
		}
		if want := concatBytes(expectedGate[layer]); !bytes.Equal(gate, want) {
			t.Fatalf("layer %d gate bank mismatch: got %d bytes, want %d", layer, len(gate), len(want))
		}
		down, err := reader(layer, true)
		if err != nil {
			t.Fatal(err)
		}
		if want := concatBytes(expectedDown[layer]); !bytes.Equal(down, want) {
			t.Fatalf("layer %d down bank mismatch: got %d bytes, want %d", layer, len(down), len(want))
		}
	}

	pages, _, err := src.ExpertPages(backend.ExpertTQ3, false)
	if err != nil {
		t.Fatal(err)
	}
	page, err := pages(1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(page.GateUp, expectedGate[1][1]) || !bytes.Equal(page.Down, expectedDown[1][1]) {
		t.Fatal("ExpertPages page mismatch")
	}

	data, err := src.Read(denseName, nil)
	if err != nil {
		t.Fatal(err)
	}
	if data.DType != "BF16" || !slices.Equal(data.Shape, []int64{4, hidden}) || !bytes.Equal(data.Bytes, denseData) {
		t.Fatalf("dense read mismatch: dtype=%s shape=%v bytes=%d", data.DType, data.Shape, len(data.Bytes))
	}
	rowIndex := int64(2)
	row, err := src.Read(denseName, &rowIndex)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(row.Shape, []int64{hidden}) || !bytes.Equal(row.Bytes, denseData[2*hidden*2:3*hidden*2]) {
		t.Fatalf("dense row read mismatch: shape=%v bytes=%d", row.Shape, len(row.Bytes))
	}
	if _, err := os.Stat(src.tensorPath(visualName)); !os.IsNotExist(err) {
		t.Fatalf("visual tensor was prepared, stat err=%v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), "tmp-") || strings.Contains(entry.Name(), ".part-") {
			t.Fatalf("leftover temporary file %s", entry.Name())
		}
	}
	if err := src.Prepare(PrepareOptions{ExpertPacking: backend.ExpertTQ3}); err != nil {
		t.Fatalf("second prepare failed: %v", err)
	}
}

func TestRemotePrepareStreamsRangesAndCleansTemps(t *testing.T) {
	const experts = 2
	const hidden = 128
	const width = 128
	const denseName = "model.llm.embed_tokens.weight"
	const w13Name = "model.llm.layers.0.mlp.experts.w13_weight"
	const w2Name = "model.llm.layers.0.mlp.experts.w2_weight"
	const shard = "weights.safetensors"

	denseData := encodeBF16Values(make([]float32, 2*hidden))
	w13Data, w13Values := makeBF16ExpertData(experts, 2*width, hidden, func(e, row, col int) float32 {
		return float32(row)*0.25 + float32(e)
	})
	w2Data, w2Values := makeBF16ExpertData(experts, hidden, width, func(e, row, col int) float32 {
		return float32(row)*0.25 - float32(e)
	})
	tensors := map[string]testTensor{
		denseName: {dtype: "BF16", shape: []int64{2, hidden}, data: denseData},
		w13Name:   {dtype: "BF16", shape: []int64{experts, 2 * width, hidden}, data: w13Data},
		w2Name:    {dtype: "BF16", shape: []int64{experts, hidden, width}, data: w2Data},
	}
	shardBytes := buildTestSafetensors(t, tensors)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/"+shard {
			http.NotFound(w, r)
			return
		}
		http.ServeContent(w, r, shard, time.Unix(0, 0), bytes.NewReader(shardBytes))
	}))
	defer server.Close()

	src := &Source{
		Dir: t.TempDir(),
		Config: eos.LoopedMoEConfig{
			HiddenSize: hidden, ExpertWidth: width, NumLayers: 1, NumExperts: experts,
		},
		ctx: context.Background(), baseURL: server.URL + "/", client: server.Client(),
		headers: make(map[string]shardHeader),
		index: eos.SafeTensorsIndex{WeightMap: map[string]string{
			denseName: shard, w13Name: shard, w2Name: shard,
		}},
	}

	// A ranged slice read before prepare exercises the remote slice path.
	rowIndex := int64(1)
	sliced, err := src.Read(w13Name, &rowIndex)
	if err != nil {
		t.Fatal(err)
	}
	perExpert := 2 * width * hidden * 2
	if !slices.Equal(sliced.Shape, []int64{2 * width, hidden}) || !bytes.Equal(sliced.Bytes, w13Data[perExpert:2*perExpert]) {
		t.Fatalf("remote slice read mismatch: shape=%v bytes=%d", sliced.Shape, len(sliced.Bytes))
	}

	plan, err := src.PlanPrepare(PrepareOptions{ExpertPacking: backend.ExpertTQ3})
	if err != nil {
		t.Fatal(err)
	}
	if plan.DownloadBytes <= 0 || plan.RetainedBytes <= 0 || plan.PeakStagingBytes <= 0 {
		t.Fatalf("unexpected remote plan %+v", plan)
	}
	if err := src.Prepare(PrepareOptions{ExpertPacking: backend.ExpertTQ3}); err != nil {
		t.Fatal(err)
	}
	if src.DownloadedBytes() <= 0 {
		t.Fatal("expected downloaded byte accounting")
	}
	entries, err := os.ReadDir(src.Dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), "tmp-") || strings.Contains(entry.Name(), ".part-") {
			t.Fatalf("leftover temporary file %s", entry.Name())
		}
	}
	reader, _, err := src.ExpertBanks(backend.ExpertTQ3)
	if err != nil {
		t.Fatal(err)
	}
	gate, err := reader(0, false)
	if err != nil {
		t.Fatal(err)
	}
	wantGate := make([][]byte, experts)
	for e := range experts {
		deinterleaved, err := DeinterleaveGateUpRows(w13Values[e], 2*width, hidden)
		if err != nil {
			t.Fatal(err)
		}
		wantGate[e] = packExpected(t, deinterleaved, 2*width, hidden)
	}
	if !bytes.Equal(gate, concatBytes(wantGate)) {
		t.Fatal("remote gate bank mismatch")
	}
	down, err := reader(0, true)
	if err != nil {
		t.Fatal(err)
	}
	wantDown := make([][]byte, experts)
	for e := range experts {
		wantDown[e] = packExpected(t, w2Values[e], hidden, width)
	}
	if !bytes.Equal(down, concatBytes(wantDown)) {
		t.Fatal("remote down bank mismatch")
	}
	data, err := src.Read(denseName, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(data.Bytes, denseData) {
		t.Fatal("remote dense read mismatch")
	}
}

type rewriteTransport struct {
	target *url.URL
	base   http.RoundTripper
}

func (t rewriteTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	clone := req.Clone(req.Context())
	clone.URL.Scheme = t.target.Scheme
	clone.URL.Host = t.target.Host
	clone.RequestURI = ""
	return t.base.RoundTrip(clone)
}

func TestOpenFallsBackToSingleShard(t *testing.T) {
	const shardName = "model-00001-of-00001.safetensors"
	const experts = 2
	const hidden = 128
	const width = 128
	const denseName = "model.llm.embed_tokens.weight"
	const w13Name = "model.llm.layers.0.mlp.experts.w13_weight"
	const w2Name = "model.llm.layers.0.mlp.experts.w2_weight"
	w13Data, w13Values := makeBF16ExpertData(experts, 2*width, hidden, func(e, row, col int) float32 {
		return float32(row)*0.25 + float32(e)
	})
	w2Data, w2Values := makeBF16ExpertData(experts, hidden, width, func(e, row, col int) float32 {
		return float32(row)*0.25 - float32(e)
	})
	shardBytes := buildTestSafetensors(t, map[string]testTensor{
		denseName: {dtype: "BF16", shape: []int64{1, hidden}, data: encodeBF16Values(make([]float32, hidden))},
		w13Name:   {dtype: "BF16", shape: []int64{experts, 2 * width, hidden}, data: w13Data},
		w2Name:    {dtype: "BF16", shape: []int64{experts, hidden, width}, data: w2Data},
	})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/config.json"):
			_, _ = w.Write([]byte(`{"model_type":"looped_moe_text","vocab_size":256,"hidden_size":128,"num_hidden_layers":1,"num_experts":2,"expert_intermediate_size":128}`))
		case strings.HasSuffix(r.URL.Path, "/tokenizer.json"):
			_, _ = w.Write([]byte(`{}`))
		case strings.HasSuffix(r.URL.Path, "/model.safetensors.index.json"):
			http.NotFound(w, r)
		case strings.HasSuffix(r.URL.Path, "/"+shardName):
			http.ServeContent(w, r, shardName, time.Unix(0, 0), bytes.NewReader(shardBytes))
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()
	serverURL, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	oldTransport := http.DefaultTransport
	http.DefaultTransport = rewriteTransport{target: serverURL, base: oldTransport}
	defer func() { http.DefaultTransport = oldTransport }()

	root := t.TempDir()
	src, err := Open(context.Background(), OpenOptions{Model: "test/repo@rev1", Dir: root})
	if err != nil {
		t.Fatal(err)
	}
	if src.Dir != root {
		t.Fatalf("unexpected source dir %q", src.Dir)
	}
	if src.Config.HiddenSize != hidden || src.Config.ExpertWidth != width || src.Config.NumLayers != 1 || src.Config.NumExperts != experts {
		t.Fatalf("unexpected config %+v", src.Config)
	}
	if src.index.WeightMap[w13Name] != shardName {
		t.Fatalf("fallback index missing w13 mapping: %v", src.index.WeightMap)
	}
	if _, err := os.Stat(filepath.Join(src.Dir, "tokenizer.json")); err != nil {
		t.Fatalf("tokenizer was not fetched: %v", err)
	}
	if err := src.Prepare(PrepareOptions{ExpertPacking: backend.ExpertTQ3}); err != nil {
		t.Fatal(err)
	}
	reader, _, err := src.ExpertBanks(backend.ExpertTQ3)
	if err != nil {
		t.Fatal(err)
	}
	gate, err := reader(0, false)
	if err != nil {
		t.Fatal(err)
	}
	wantGate := make([][]byte, experts)
	for e := range experts {
		deinterleaved, err := DeinterleaveGateUpRows(w13Values[e], 2*width, hidden)
		if err != nil {
			t.Fatal(err)
		}
		wantGate[e] = packExpected(t, deinterleaved, 2*width, hidden)
	}
	if !bytes.Equal(gate, concatBytes(wantGate)) {
		t.Fatal("open fallback gate bank mismatch")
	}
	_ = w2Values
}

func TestPrepareNVFP4OuterScaleDenominator(t *testing.T) {
	const experts = 2
	const hidden = 128
	const width = 128
	const amax = 2688.0
	const denom = 2688.0
	dir := t.TempDir()
	codeBytes := []byte{0x11, 0x21, 0x87, 0x3C}
	scaleFor := func(e int) byte {
		if e == 0 {
			return 0x38
		}
		return 0x40
	}
	w13Codes, w13Scales, _ := makeNVFP4ExpertData(t, experts, 2*width, hidden/2, func(e, row, byteCol int) byte {
		return codeBytes[(row+byteCol+e)%len(codeBytes)]
	}, scaleFor)
	w2Codes, w2Scales, _ := makeNVFP4ExpertData(t, experts, hidden, width/2, func(e, row, byteCol int) byte {
		return codeBytes[(row+2*byteCol+e)%len(codeBytes)]
	}, scaleFor)
	amaxData := encodeF32Values([]float32{amax})
	denomData := encodeF32Values([]float32{denom})
	// denom is 2688, not fallback 448
	tensors := map[string]testTensor{
		"model.llm.embed_tokens.weight":                                {dtype: "BF16", shape: []int64{2, hidden}, data: encodeBF16Values(make([]float32, 2*hidden))},
		"model.llm.layers.0.mlp.experts.w13_weight":                     {dtype: "U8", shape: []int64{experts, 2 * width, hidden / 2}, data: w13Codes},
		"model.llm.layers.0.mlp.experts.w13_weight_scale":               {dtype: "F8_E4M3", shape: []int64{experts, 2 * width, hidden / 16}, data: w13Scales},
		"model.llm.layers.0.mlp.experts.w13_weight_amax":                {dtype: "F32", shape: []int64{}, data: amaxData},
		"model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": {dtype: "F32", shape: []int64{1}, data: denomData},
		"model.llm.layers.0.mlp.experts.w2_weight":                      {dtype: "U8", shape: []int64{experts, hidden, width / 2}, data: w2Codes},
		"model.llm.layers.0.mlp.experts.w2_weight_scale":                {dtype: "F8_E4M3", shape: []int64{experts, hidden, width / 16}, data: w2Scales},
		"model.llm.layers.0.mlp.experts.w2_weight_amax":                 {dtype: "F32", shape: []int64{}, data: amaxData},
		"model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator":  {dtype: "F32", shape: []int64{1}, data: denomData},
	}
	writeTestSafetensors(t, dir, tensors)
	config := `{"model_type":"looped_moe_text","vocab_size":256,"hidden_size":128,"num_hidden_layers":1,"num_experts":2,"expert_intermediate_size":128,"intermediate_size":128}`
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}
	src, err := OpenLocal(context.Background(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := src.Prepare(PrepareOptions{ExpertFormats: []backend.ExpertPacking{backend.ExpertQ4, backend.ExpertTQ3}}); err != nil {
		t.Fatal(err)
	}
	packMatrix := func(values []float32, rows, cols int, format backend.ExpertPacking) []byte {
		raw := encodeF32Values(values)
		data := eos.SafeTensorData{Name: "expected", DType: "F32", Shape: []int64{int64(rows), int64(cols)}, ByteLength: int64(len(raw)), Bytes: raw}
		packed, err := eos.PackRoutedExpertWeights(data, rows, cols, format)
		if err != nil {
			t.Fatal(err)
		}
		return packed
	}
	for _, format := range []backend.ExpertPacking{backend.ExpertQ4, backend.ExpertTQ3} {
		reader, _, err := src.ExpertBanks(format)
		if err != nil {
			t.Fatal(err)
		}
		gate, err := reader(0, false)
		if err != nil {
			t.Fatal(err)
		}
		downBank, err := reader(0, true)
		if err != nil {
			t.Fatal(err)
		}
		gateBytes := format.MatrixBytes(2*width, hidden)
		downBytes := format.MatrixBytes(hidden, width)
		checkMatrix := func(name string, codes, scales []byte, rows, cols int, isDown bool, got []byte) {
			want, err := DequantizeNVFP4Matrix(codes, scales, amax, denom, rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			fallback, err := DequantizeNVFP4Matrix(codes, scales, amax, 448, rows, cols)
			if err != nil {
				t.Fatal(err)
			}
			if !isDown {
				want, err = DeinterleaveGateUpRows(want, rows, cols)
				if err != nil {
					t.Fatal(err)
				}
				fallback, err = DeinterleaveGateUpRows(fallback, rows, cols)
				if err != nil {
					t.Fatal(err)
				}
			}
			var dotWant, dotFallback float64
			for i := range want {
				probe := float64((i%5)-2) * 0.25
				dotWant += float64(want[i]) * probe
				dotFallback += float64(fallback[i]) * probe
			}
			if dotWant == 0 {
				t.Fatalf("%s %s: probe dot product is zero", format, name)
			}
			// want dot follows amax/denom scaling
			wantDot := dotFallback * (448.0 / denom)
			if math.Abs(dotWant-wantDot) > 1e-6*math.Max(1, math.Abs(wantDot)) {
				t.Fatalf("%s %s: dot product %g, want %g from amax/%g scaling (448 dot %g)", format, name, dotWant, wantDot, denom, dotFallback)
			}
			packedWant := packMatrix(want, rows, cols, format)
			packedFallback := packMatrix(fallback, rows, cols, format)
			if bytes.Equal(packedWant, packedFallback) {
				t.Fatalf("%s %s: packed 2688 and 448 banks are identical", format, name)
			}
			if bytes.Equal(got, packedFallback) {
				t.Fatalf("%s %s: packed bank used 448 denominator, dot %g want %g", format, name, dotFallback, dotWant)
			}
			if !bytes.Equal(got, packedWant) {
				t.Fatalf("%s %s: packed bank mismatch, dot2688=%g dot448=%g got %d bytes want %d", format, name, dotWant, dotFallback, len(got), len(packedWant))
			}
		}
		w13CodesPer := 2 * width * (hidden / 2)
		w13ScalesPer := 2 * width * (hidden / 16)
		w2CodesPer := hidden * (width / 2)
		w2ScalesPer := hidden * (width / 16)
		for e := range experts {
			checkMatrix(fmt.Sprintf("gate expert %d", e), w13Codes[e*w13CodesPer:(e+1)*w13CodesPer], w13Scales[e*w13ScalesPer:(e+1)*w13ScalesPer], 2*width, hidden, false, gate[e*gateBytes:(e+1)*gateBytes])
			checkMatrix(fmt.Sprintf("down expert %d", e), w2Codes[e*w2CodesPer:(e+1)*w2CodesPer], w2Scales[e*w2ScalesPer:(e+1)*w2ScalesPer], hidden, width, true, downBank[e*downBytes:(e+1)*downBytes])
		}
	}
}
