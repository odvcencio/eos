package museglimmer

import (
	"math"
	"testing"
)

func TestPlanTPShardsAndReplication(t *testing.T) {
	cfg := Config{
		TextConfig: TextConfig{
			HiddenSize:        2048,
			IntermediateSize:  6144,
			NumAttentionHeads: 16,
			NumKeyValueHeads:  4,
			HeadDim:           128,
			NumHiddenLayers:   52,
		},
	}

	// Even KV split: 4 KV heads / 2 ranks = 2 each.
	plans, err := PlanTPShards(cfg, 2)
	if err != nil {
		t.Fatalf("PlanTPShards(2) failed: %v", err)
	}
	if len(plans) != 2 {
		t.Fatalf("len=%d, want 2", len(plans))
	}
	for r, p := range plans {
		if p.KVReplicated {
			t.Fatalf("rank %d: expected KV split, got replicated", r)
		}
		if p.QHeadStart != r*8 || p.QHeadCount != 8 {
			t.Fatalf("rank %d: bad Q heads start=%d count=%d", r, p.QHeadStart, p.QHeadCount)
		}
		if p.KVHeadStart != r*2 || p.KVHeadCount != 2 {
			t.Fatalf("rank %d: bad KV heads start=%d count=%d", r, p.KVHeadStart, p.KVHeadCount)
		}
		if p.InterStart != r*3072 || p.InterCount != 3072 {
			t.Fatalf("rank %d: bad inter start=%d count=%d", r, p.InterStart, p.InterCount)
		}
		if p.QRows != 1024 || p.QCols != 2048 || p.ORows != 2048 || p.OCols != 1024 {
			t.Fatalf("rank %d: bad Q/O shapes", r)
		}
		if p.KRows != 256 || p.VRows != 256 || p.GateRows != 1024 {
			t.Fatalf("rank %d: bad K/V/Gate shapes", r)
		}
		if p.MLPGateRows != 3072 || p.MLPUpRows != 3072 || p.MLPDownCols != 3072 || p.MLPDownRows != 2048 {
			t.Fatalf("rank %d: bad MLP shapes", r)
		}
	}

	// Non-divisible KV heads: worldSize=8 with nKV=4 => replicate KV cleanly.
	plans8, err := PlanTPShards(cfg, 8)
	if err != nil {
		t.Fatalf("PlanTPShards(8) failed: %v", err)
	}
	for r, p := range plans8 {
		if !p.KVReplicated || p.KVHeadStart != 0 || p.KVHeadCount != 4 {
			t.Fatalf("rank %d: expected replicated KV (0,4), got rep=%v (%d,%d)", r, p.KVReplicated, p.KVHeadStart, p.KVHeadCount)
		}
		if p.QHeadStart != r*2 || p.QHeadCount != 2 {
			t.Fatalf("rank %d: bad Q heads (%d,%d)", r, p.QHeadStart, p.QHeadCount)
		}
	}

	// Validation errors.
	if _, err := PlanTPShards(cfg, 0); err == nil {
		t.Fatal("expected error for worldSize=0")
	}
	if _, err := PlanTPShards(cfg, 3); err == nil {
		t.Fatal("expected error for indivisible nQ=16 worldSize=3")
	}
	badHidden := cfg
	badHidden.TextConfig.HiddenSize = 100
	if _, err := PlanTPShards(badHidden, 2); err == nil {
		t.Fatal("expected error for hidden%16 != 0")
	}
	badInter := cfg
	badInter.TextConfig.IntermediateSize = 200
	if _, err := PlanTPShards(badInter, 2); err == nil {
		t.Fatal("expected error for inter shard%16 != 0")
	}
}

func TestPlanPPStages(t *testing.T) {
	stages, err := PlanPPStages(52, 3)
	if err != nil {
		t.Fatalf("PlanPPStages(52,3) failed: %v", err)
	}
	want := []struct{ start, end, n int }{
		{0, 18, 18},
		{18, 35, 17},
		{35, 52, 17},
	}
	for i, w := range want {
		got := stages[i]
		if got.Stage != i || got.WorldSize != 3 || got.StartLayer != w.start || got.EndLayer != w.end || got.NumLayers != w.n {
			t.Fatalf("stage %d: got %+v, want %+v", i, got, w)
		}
	}
	if _, err := PlanPPStages(4, 5); err == nil {
		t.Fatal("expected error when worldSize > numLayers")
	}
	if _, err := PlanPPStages(0, 1); err == nil {
		t.Fatal("expected error when numLayers == 0")
	}
}

func TestShardNVFP4RowsAndColsExact(t *testing.T) {
	const rows, cols = 12, 64
	raw := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			raw[r*cols+c] = float32(((r*7+c*13)%29)-14) * 0.25
		}
	}
	codes, scales, s2, err := QuantizeNVFP4CPU(raw, rows, cols)
	if err != nil {
		t.Fatalf("QuantizeNVFP4CPU: %v", err)
	}
	src := NVFP4Tensor{Codes: codes, Scales: scales, Scale2: s2, Rows: rows, Cols: cols}
	full, err := DequantNVFP4CPU(src)
	if err != nil {
		t.Fatalf("DequantNVFP4CPU full: %v", err)
	}

	// Row sharding (2 shards of 6 rows).
	for shard := 0; shard < 2; shard++ {
		rs := shard * 6
		part, err := ShardNVFP4Rows(src, rs, 6)
		if err != nil {
			t.Fatalf("ShardNVFP4Rows(%d): %v", shard, err)
		}
		if part.Scale2 != src.Scale2 {
			t.Fatalf("row shard %d changed scale2: %v != %v", shard, part.Scale2, src.Scale2)
		}
		dec, err := DequantNVFP4CPU(part)
		if err != nil {
			t.Fatalf("dequant row shard %d: %v", shard, err)
		}
		for r := 0; r < 6; r++ {
			for c := 0; c < cols; c++ {
				if dec[r*cols+c] != full[(rs+r)*cols+c] {
					t.Fatalf("row shard %d mismatch at (%d,%d): %v != %v", shard, r, c, dec[r*cols+c], full[(rs+r)*cols+c])
				}
			}
		}
	}

	// Column sharding (4 shards of 16 cols).
	for shard := 0; shard < 4; shard++ {
		cs := shard * 16
		part, err := ShardNVFP4Cols(src, cs, 16)
		if err != nil {
			t.Fatalf("ShardNVFP4Cols(%d): %v", shard, err)
		}
		if part.Scale2 != src.Scale2 {
			t.Fatalf("col shard %d changed scale2: %v != %v", shard, part.Scale2, src.Scale2)
		}
		dec, err := DequantNVFP4CPU(part)
		if err != nil {
			t.Fatalf("dequant col shard %d: %v", shard, err)
		}
		for r := 0; r < rows; r++ {
			for c := 0; c < 16; c++ {
				if dec[r*16+c] != full[r*cols+cs+c] {
					t.Fatalf("col shard %d mismatch at (%d,%d): %v != %v", shard, r, c, dec[r*16+c], full[r*cols+cs+c])
				}
			}
		}
	}

	// Mutating shard must not mutate src.
	p0, err := ShardNVFP4Cols(src, 0, 16)
	if err != nil {
		t.Fatal(err)
	}
	orig := src.Codes[0]
	p0.Codes[0] ^= 0xff
	if src.Codes[0] != orig {
		t.Fatal("ShardNVFP4Cols aliased source Codes slice")
	}

	// Misaligned column shard rejected.
	if _, err := ShardNVFP4Cols(src, 8, 16); err == nil {
		t.Fatal("expected error for colStart=8")
	}
	if _, err := ShardNVFP4Cols(src, 0, 24); err == nil {
		t.Fatal("expected error for colCount=24")
	}

	// Verify matmul linearity across col-split shards.
	x := make([]float32, cols)
	for c := range x {
		x[c] = float32(math.Sin(float64(c) * 0.37))
	}
	ref := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float32
		for c := 0; c < cols; c++ {
			sum += full[r*cols+c] * x[c]
		}
		ref[r] = sum
	}
	got := make([]float32, rows)
	for shard := 0; shard < 2; shard++ {
		part, err := ShardNVFP4Cols(src, shard*32, 32)
		if err != nil {
			t.Fatal(err)
		}
		dec, err := DequantNVFP4CPU(part)
		if err != nil {
			t.Fatal(err)
		}
		for r := 0; r < rows; r++ {
			var sum float32
			for c := 0; c < 32; c++ {
				sum += dec[r*32+c] * x[shard*32+c]
			}
			got[r] += sum
		}
	}
	var maxAbs float64
	for r := range ref {
		if d := math.Abs(float64(got[r] - ref[r])); d > maxAbs {
			maxAbs = d
		}
	}
	if maxAbs > 1e-5 {
		t.Fatalf("col-split matmul max_abs=%g > 1e-5", maxAbs)
	}
}
