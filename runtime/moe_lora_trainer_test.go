package eosruntime

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func moeTestDecoder(t *testing.T, synth *synthFixture) *LoopedMoEDecoder {
	t.Helper()
	dec, err := NewLoopedMoEDecoder(synth.cfg, synth.reader(), synth.fp32Experts(), LoopedMoEOptions{})
	if err != nil {
		t.Fatalf("new decoder: %v", err)
	}
	return dec
}

func moeTestTokenizer(t *testing.T) *HFBPETokenizer {
	t.Helper()
	vocab := map[string]int32{}
	for c := 'a'; c <= 'z'; c++ {
		vocab[string(c)] = int32(c - 'a')
	}
	raw := map[string]any{
		"version":      "1.0",
		"added_tokens": []any{},
		"model": map[string]any{
			"type":   "BPE",
			"vocab":  vocab,
			"merges": []any{},
		},
	}
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatalf("marshal tokenizer: %v", err)
	}
	tok, err := LoadHFBPETokenizerFromBytes(data)
	if err != nil {
		t.Fatalf("load tokenizer: %v", err)
	}
	return tok
}

func moeBestGradEntry(grads []float32) (int, float64) {
	bestIdx := -1
	bestVal := 0.0
	for i, g := range grads {
		if a := math.Abs(float64(g)); a > bestVal {
			bestVal = a
			bestIdx = i
		}
	}
	return bestIdx, bestVal
}

func TestLoopedMoELoRAGradientCheck(t *testing.T) {
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := moeTestTokenizer(t)
	cfg := MoELoRATrainConfig{
		Rank: 4, Alpha: 4, Seed: 42,
		Targets: []backend.MoENeedleTarget{
			backend.MoETargetAttnOut, backend.MoETargetMLPParallel, backend.MoETargetAttnQ,
			backend.MoETargetAttnGate, backend.MoETargetRouter, backend.MoETargetRouterBias,
			backend.MoETargetCtrlAttn, backend.MoETargetVocabHead,
		},
	}
	tr, err := newMoELoRATrainer(dec, tok, cfg, newMoeRNG(4242))
	if err != nil {
		t.Fatalf("trainer: %v", err)
	}
	brng := newMoeRNG(777)
	for _, p := range tr.params {
		scale := 0.08
		if p.proj.Target == backend.MoETargetRouter || p.proj.Target == backend.MoETargetRouterBias {
			scale = 0.35
		}
		for i := range p.proj.BF32 {
			p.proj.BF32[i] = float32(brng.norm() * scale)
		}
	}
	sample := MoELoRATrainSample{PromptIDs: []int{3}, TargetIDs: []int{7}, LossMask: []uint8{1, 0}}
	checks := []struct {
		tgt   backend.MoENeedleTarget
		layer int
	}{
		{backend.MoETargetAttnOut, 5},
		{backend.MoETargetMLPParallel, 5},
		{backend.MoETargetAttnQ, 5},
		{backend.MoETargetAttnGate, 5},
		{backend.MoETargetRouter, 5},
		{backend.MoETargetRouterBias, 5},
		{backend.MoETargetCtrlAttn, 2},
		{backend.MoETargetVocabHead, -1},
	}
	const fdEps = float32(1e-2)
	for _, lambda := range []float32{0, 0.5} {
		tr.cfg.LambdaKL = lambda
		tr.baseCache = map[string][][]float32{}
		var base [][]float32
		if lambda > 0 {
			base, err = tr.baseLogitsFor(0, sample)
			if err != nil {
				t.Fatalf("base logits lambda=%v: %v", lambda, err)
			}
		}
		tr.zeroGrads()
		if err := tr.attachNeedle(); err != nil {
			t.Fatalf("attach lambda=%v: %v", lambda, err)
		}
		ce, kl, _, err := tr.sampleLossGrad(sample, base, true)
		if err != nil {
			t.Fatalf("analytic loss lambda=%v: %v", lambda, err)
		}
		analyticLoss := ce + float64(lambda)*kl
		lossFn := func() float64 {
			if err := tr.attachNeedle(); err != nil {
				t.Fatalf("attach in lossFn: %v", err)
			}
			ce2, kl2, _, err := tr.sampleLossGrad(sample, base, false)
			if err != nil {
				t.Fatalf("lossFn: %v", err)
			}
			return ce2 + float64(lambda)*kl2
		}
		if got := lossFn(); math.Abs(got-analyticLoss) > 1e-6 {
			t.Fatalf("lambda=%v loss mismatch analytic %v pure %v", lambda, analyticLoss, got)
		}
		for _, chk := range checks {
			p := tr.paramFor(chk.layer, chk.tgt)
			if p == nil {
				t.Fatalf("lambda=%v missing param %s layer %d", lambda, chk.tgt, chk.layer)
			}
			type entry struct {
				name  string
				slice []float32
				grads []float32
			}
			entries := []entry{}
			if idx, mag := moeBestGradEntry(p.dA); idx >= 0 && mag > 1e-7 {
				entries = append(entries, entry{"A", p.proj.AF32, p.dA})
				_ = idx
			}
			if idx, mag := moeBestGradEntry(p.dB); idx >= 0 && mag > 1e-7 {
				entries = append(entries, entry{"B", p.proj.BF32, p.dB})
				_ = idx
			}
			if idx, mag := moeBestGradEntry(p.dBias); idx >= 0 && mag > 1e-7 {
				t.Logf("lambda=%.2f %s layer %d BiasDelta[%d] analytic_dBias=%.8g", lambda, chk.tgt, chk.layer, idx, p.dBias[idx])
				continue
			}
			if len(entries) == 0 {
				t.Fatalf("lambda=%v target %s layer %d has no non-trivial gradients", lambda, chk.tgt, chk.layer)
			}
			for _, e := range entries {
				idx, mag := moeBestGradEntry(e.grads)
				analytic := float64(e.grads[idx])
				orig := e.slice[idx]
				e.slice[idx] = orig + fdEps
				lp := lossFn()
				e.slice[idx] = orig - fdEps
				lm := lossFn()
				e.slice[idx] = orig
				fd := (lp - lm) / (2 * float64(fdEps))
				denom := math.Max(math.Abs(fd), math.Abs(analytic))
				absErr := math.Abs(fd - analytic)
				rel := absErr / denom
				t.Logf("lambda=%.2f %s layer %d %s[%d] analytic=%.8g fd=%.8g rel=%.3g", lambda, chk.tgt, chk.layer, e.name, idx, analytic, fd, rel)
				if rel >= 1e-3 && absErr >= 5e-5 {
					t.Fatalf("gradient mismatch lambda=%v target=%s layer=%d %s[%d] analytic=%v fd=%v rel=%v (mag=%v)", lambda, chk.tgt, chk.layer, e.name, idx, analytic, fd, rel, mag)
				}
			}
		}
	}
}

func moeExactGradientCheck(t *testing.T, targets []backend.MoENeedleTarget, checks []struct {
	tgt   backend.MoENeedleTarget
	layer int
}) {
	t.Helper()
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := moeTestTokenizer(t)
	cfg := MoELoRATrainConfig{Rank: 4, Alpha: 4, Seed: 42, Targets: targets}
	tr, err := newMoELoRATrainer(dec, tok, cfg, newMoeRNG(4242))
	if err != nil {
		t.Fatalf("trainer: %v", err)
	}
	brng := newMoeRNG(777)
	for _, p := range tr.params {
		scale := 0.08
		if p.proj.Target == backend.MoETargetRouter || p.proj.Target == backend.MoETargetRouterBias {
			scale = 0.35
		}
		for i := range p.proj.BF32 {
			p.proj.BF32[i] = float32(brng.norm() * scale)
		}
	}
	sample := MoELoRATrainSample{PromptIDs: []int{3}, TargetIDs: []int{7}, LossMask: []uint8{1, 0}}
	tr.zeroGrads()
	if err := tr.attachNeedle(); err != nil {
		t.Fatalf("attach: %v", err)
	}
	ce, _, _, err := tr.sampleLossGrad(sample, nil, true)
	if err != nil {
		t.Fatalf("analytic loss: %v", err)
	}
	lossFn := func() float64 {
		if err := tr.attachNeedle(); err != nil {
			t.Fatalf("attach in lossFn: %v", err)
		}
		ce2, _, _, err := tr.sampleLossGrad(sample, nil, false)
		if err != nil {
			t.Fatalf("lossFn: %v", err)
		}
		return ce2
	}
	if got := lossFn(); math.Abs(got-ce) > 1e-6 {
		t.Fatalf("loss mismatch analytic %v pure %v", ce, got)
	}
	const fdEps = float32(1e-2)
	for _, chk := range checks {
		p := tr.paramFor(chk.layer, chk.tgt)
		if p == nil {
			t.Fatalf("missing param %s layer %d", chk.tgt, chk.layer)
		}
		type entry struct {
			name  string
			slice []float32
			grads []float32
		}
		entries := []entry{}
		if idx, mag := moeBestGradEntry(p.dA); idx >= 0 && mag > 1e-7 {
			entries = append(entries, entry{"A", p.proj.AF32, p.dA})
			_ = idx
		}
		if idx, mag := moeBestGradEntry(p.dB); idx >= 0 && mag > 1e-7 {
			entries = append(entries, entry{"B", p.proj.BF32, p.dB})
			_ = idx
		}
		if len(entries) == 0 {
			t.Fatalf("target %s layer %d has no non-trivial gradients", chk.tgt, chk.layer)
		}
		for _, e := range entries {
			idx, mag := moeBestGradEntry(e.grads)
			analytic := float64(e.grads[idx])
			orig := e.slice[idx]
			e.slice[idx] = orig + fdEps
			lp := lossFn()
			e.slice[idx] = orig - fdEps
			lm := lossFn()
			e.slice[idx] = orig
			fd := (lp - lm) / (2 * float64(fdEps))
			denom := math.Max(math.Abs(fd), math.Abs(analytic))
			absErr := math.Abs(fd - analytic)
			rel := absErr / denom
			t.Logf("%s layer %d %s[%d] analytic=%.8g fd=%.8g rel=%.3g", chk.tgt, chk.layer, e.name, idx, analytic, fd, rel)
			if rel >= 1e-3 && absErr >= 5e-5 {
				t.Fatalf("gradient mismatch target=%s layer=%d %s[%d] analytic=%v fd=%v rel=%v (mag=%v)", chk.tgt, chk.layer, e.name, idx, analytic, fd, rel, mag)
			}
		}
	}
}

func TestLoopedMoELoRAMinLayerPruningExact(t *testing.T) {
	moeExactGradientCheck(t, []backend.MoENeedleTarget{
		backend.MoETargetAttnOut, backend.MoETargetMLPParallel, backend.MoETargetRouter, backend.MoETargetVocabHead,
	}, []struct {
		tgt   backend.MoENeedleTarget
		layer int
	}{
		{backend.MoETargetAttnOut, 4},
		{backend.MoETargetMLPParallel, 4},
		{backend.MoETargetRouter, 4},
		{backend.MoETargetAttnOut, 5},
		{backend.MoETargetMLPParallel, 5},
		{backend.MoETargetRouter, 5},
		{backend.MoETargetVocabHead, -1},
	})
}

func TestLoopedMoELoRAVocabHeadOnlyExact(t *testing.T) {
	moeExactGradientCheck(t, []backend.MoENeedleTarget{
		backend.MoETargetVocabHead,
	}, []struct {
		tgt   backend.MoENeedleTarget
		layer int
	}{
		{backend.MoETargetVocabHead, -1},
	})
}

func TestLoopedMoELoRAQ4Transpose(t *testing.T) {
	const rows, cols = 3, 7
	data := []float32{
		-2, 0, 3, 4, -5, 6, -7,
		0, -1, 0, 2, 0, -3, 0,
		1, 2, 3, -4, -5, -6, 7,
	}
	dy := []float32{0.375, -2.5, 0.25}
	// Exercise a group boundary inside a byte, odd row padding and
	// the single-scale-per-row fast path.
	for _, group := range []int{3, 64} {
		q4, err := QuantizeLinearWeight(rows, cols, data, WeightFormatQ4, group)
		if err != nil {
			t.Fatal(err)
		}
		dense := make([]float32, rows*cols)
		for r := range rows {
			if err := q4.LookupRow(r, dense[r*cols:(r+1)*cols]); err != nil {
				t.Fatal(err)
			}
		}
		f32, err := NewLinearWeightF32(rows, cols, dense)
		if err != nil {
			t.Fatal(err)
		}
		got := moeLinearTranspose(q4, dy, cols)
		want := moeLinearTranspose(f32, dy, cols)
		if !slices.Equal(got, want) {
			t.Fatalf("group %d: Q4 transpose %v, dequantized transpose %v", group, got, want)
		}
	}
}

// Count projection requests while leaving the numerical work on the CPU.
type moeProjectionCounter struct {
	backend.LoopedMoEDeviceExecutor
	backend.LoopedMoEDeviceTraceExecutor
	layer int
	calls []string
}

func (c *moeProjectionCounter) BackwardLoopedProjGPU(layer int, proj string, dy, dx []float32) (bool, error) {
	if layer == c.layer {
		c.calls = append(c.calls, proj)
	}
	return false, nil
}

func TestLoopedMoELoRAFrozenPrefixGradients(t *testing.T) {
	synth := buildSyntheticFixture(t)
	for _, tc := range []struct {
		name   string
		layers []int
	}{
		{"sliding", []int{4, 5}},
		{"full", []int{5}},
		{"recurrent", []int{2, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dec := moeTestDecoder(t, synth)
			cfg := MoELoRATrainConfig{
				Rank: 4, Alpha: 8, TrainLayers: tc.layers,
				Targets: []backend.MoENeedleTarget{
					backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV,
					backend.MoETargetAttnOut, backend.MoETargetMLPParallel,
					backend.MoETargetAttnGate, backend.MoETargetCtrlAttn,
				},
			}
			tr, err := newMoELoRATrainer(dec, moeTestTokenizer(t), cfg, newMoeRNG(42))
			if err != nil {
				t.Fatal(err)
			}
			for _, p := range tr.params {
				for i := range p.proj.BF32 {
					p.proj.BF32[i] = float32(tr.rng.norm() * 0.08)
				}
			}
			if err := tr.attachNeedle(); err != nil {
				t.Fatal(err)
			}
			state := dec.NewState()
			if err := dec.prefillPromptPrefix(state, []int{1, 2, 3}); err != nil {
				t.Fatal(err)
			}
			logits, trace, pre, err := dec.ForwardLoopedTokenTrainRange(state, 4, 0, 0, true)
			if err != nil {
				t.Fatal(err)
			}
			dy, _, _, err := tr.moeCEKLBackward(logits, nil, 5, 0, nil)
			if err != nil {
				t.Fatal(err)
			}
			counter := &moeProjectionCounter{layer: tc.layers[0]}
			dec.deviceExec, dec.gpuActive = counter, true
			backward := func() []float32 {
				t.Helper()
				counter.calls = nil
				tr.zeroGrads()
				if err := moeBackwardToken(tr, state, trace, dy, pre); err != nil {
					t.Fatal(err)
				}
				var grads []float32
				for _, p := range tr.params {
					grads = append(grads, p.dA...)
					grads = append(grads, p.dB...)
				}
				return grads
			}
			got := backward()
			prunedCalls := counter.calls
			// A zero-rank marker moves the boundary to layer 0 without
			// changing the forward trace or the trainable projections.
			tr.byKey[moeParamKey(0, backend.MoETargetMLPParallel)] = &loraParam{
				proj: backend.MoELoRAProjection{Layer: 0, Target: backend.MoETargetMLPParallel},
			}
			want := backward()
			if !slices.Equal(got, want) {
				t.Fatal("adapter gradients changed when pruning the frozen prefix")
			}
			if len(prunedCalls) != len(counter.calls)-5 || len(prunedCalls) == 0 || prunedCalls[len(prunedCalls)-1] != "wo" {
				t.Fatalf("projection calls in layer %d: pruned %v, full %v", counter.layer, prunedCalls, counter.calls)
			}
		})
	}
}

func TestLoopedMoELoRALossScratch(t *testing.T) {
	var trainer moeTrainer
	for _, n := range []int{11, 11, 3, 21, 11} {
		logits := make([]float32, n)
		var first *float32
		for _, label := range []int{0, n - 1} {
			grad, _, _, err := trainer.moeCEKLBackward(logits, nil, label, 0, nil)
			if err != nil || len(grad) != n {
				t.Fatalf("loss length %d, error %v", len(grad), err)
			}
			if first != nil && first != &grad[0] {
				t.Fatal("loss reallocated the same-sized gradient")
			}
			first = &grad[0]
			for i, g := range grad {
				want := 1 / float64(n)
				if i == label {
					want--
				}
				if g != float32(want) {
					t.Fatalf("incorrect gradient for label %d at %d", label, i)
				}
				grad[i] = float32(math.NaN())
			}
		}
	}
}

func moeTestCorpusPath(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "corpus.jsonl")
	lines := []string{
		`{"prompt":"a","completion":"x"}`,
		`{"prompt":"b","completion":"y"}`,
		`{"prompt":"c","completion":"z"}`,
		`{"prompt":"d","completion":"w"}`,
		`{"prompt":"a","completion":"x"}`,
		`{"prompt":"b","completion":"y"}`,
		`{"prompt":"c","completion":"z"}`,
		`{"prompt":"d","completion":"w"}`,
	}
	joined := ""
	for _, l := range lines {
		joined += l + "\n"
	}
	if err := os.WriteFile(path, []byte(joined), 0o644); err != nil {
		t.Fatalf("write corpus: %v", err)
	}
	return path
}

func moeTestTrainConfig(corpus string, steps int, ckpt, out, resume string, seed int64) MoELoRATrainConfig {
	return MoELoRATrainConfig{
		Rank: 4, Steps: steps, BatchSize: 4, GradAccum: 1, SeqLen: 16,
		Alpha: 8, LR: 0.05, MinLR: 0.05, WeightDecay: 0, GradClip: 5,
		Seed:           seed,
		CorpusPath:     corpus,
		CheckpointPath: ckpt,
		ResumePath:     resume,
		OutPath:        out,
		SaveEvery:      5,
		Targets: []backend.MoENeedleTarget{
			backend.MoETargetAttnQ, backend.MoETargetAttnK, backend.MoETargetAttnV,
			backend.MoETargetAttnGate, backend.MoETargetAttnOut, backend.MoETargetMLPParallel,
			backend.MoETargetRouter, backend.MoETargetVocabHead,
			backend.MoETargetCtrlAttn, backend.MoETargetCtrlK, backend.MoETargetCtrlV,
			backend.MoETargetCtrlMLP,
		},
	}
}

func TestLoopedMoELoRAEpochOrder(t *testing.T) {
	cfg := MoELoRATrainConfig{ShuffleEpochs: true, Seed: 42}
	s, err := newMoEEpochSampler(cfg, make([]MoELoRATrainSample, 11), LoopedMoEConfig{})
	if err != nil {
		t.Fatal(err)
	}
	var first []int
	for epoch := range 3 {
		seen := make([]bool, len(s.order))
		for i := range seen {
			idx := s.index(uint64(epoch*len(seen) + i))
			if seen[idx] {
				t.Fatalf("epoch %d repeated row %d", epoch, idx)
			}
			seen[idx] = true
		}
		if slices.Equal(first, s.order) {
			t.Fatalf("epoch %d repeated the first permutation", epoch)
		}
		if epoch == 0 {
			first = slices.Clone(s.order)
		}
	}
}

func TestLoopedMoELoRAEpochResume(t *testing.T) {
	synth := buildSyntheticFixture(t)
	tok := moeTestTokenizer(t)
	dir := t.TempDir()
	read := func(path string) []byte {
		t.Helper()
		b, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	run := func(cfg MoELoRATrainConfig) error {
		_, _, err := TrainMoELoRA(t.Context(), moeTestDecoder(t, synth), tok, cfg)
		return err
	}
	// The fixture has eight rows. Three draws per step cross an epoch
	// boundary inside an update. Keep the learning rate constant.
	cfg := moeTestTrainConfig(moeTestCorpusPath(t), 1, filepath.Join(dir, "parent"), "", "", 41)
	cfg.BatchSize, cfg.GradAccum, cfg.SkipEval = 1, 3, true
	cfg.TrainLayers = []int{5}
	cfg.Targets = []backend.MoENeedleTarget{backend.MoETargetMLPParallel}
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	parent := read(cfg.CheckpointPath)
	if binary.LittleEndian.Uint32(parent[8:]) != 1 {
		t.Fatal("default sampler changed its checkpoint version")
	}
	cfg.ResumePath, cfg.CheckpointPath = cfg.CheckpointPath, filepath.Join(dir, "whole")
	cfg.ShuffleEpochs, cfg.Steps = true, 6
	if err := run(cfg); err == nil || !strings.Contains(err.Error(), "--shuffle-parent-sha256") {
		t.Fatalf("unconfirmed v1 parent: %v", err)
	}
	cfg.ShuffleParentSHA256 = fmt.Sprintf("%x", sha256.Sum256(parent))
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	want := read(cfg.CheckpointPath)
	cfg.CheckpointPath, cfg.Steps = filepath.Join(dir, "split"), 3
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	cfg.ResumePath, cfg.Steps = cfg.CheckpointPath, 6
	if err := run(cfg); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(read(cfg.CheckpointPath), want) {
		t.Fatal("resumed and uninterrupted shuffled checkpoints differ")
	}
	cfg.Steps = 0
	for name, change := range map[string]func(*MoELoRATrainConfig){
		"sampler": func(c *MoELoRATrainConfig) { c.ShuffleEpochs, c.ShuffleParentSHA256 = false, "" },
		"parent":  func(c *MoELoRATrainConfig) { c.ShuffleParentSHA256 = strings.Repeat("0", 64) },
		"seed":    func(c *MoELoRATrainConfig) { c.Seed++ },
		"batch":   func(c *MoELoRATrainConfig) { c.GradAccum++ },
		"corpus": func(c *MoELoRATrainConfig) {
			c.CorpusPath = filepath.Join(dir, "changed")
			if err := os.WriteFile(c.CorpusPath, bytes.Replace(read(cfg.CorpusPath), []byte("x"), []byte("z"), 1), 0o600); err != nil {
				t.Fatal(err)
			}
		},
	} {
		bad := cfg
		change(&bad)
		if err := run(bad); err == nil || !strings.Contains(err.Error(), "shuffled checkpoint") {
			t.Fatalf("changed %s: %v", name, err)
		}
	}
}

func TestLoopedMoELoRATrainingReducesLoss(t *testing.T) {
	synth := buildSyntheticFixture(t)
	tok := moeTestTokenizer(t)
	corpus := moeTestCorpusPath(t)
	samples, err := LoadMoELoRACorpus(corpus, tok, 16)
	if err != nil {
		t.Fatalf("load corpus: %v", err)
	}
	if len(samples) != 8 {
		t.Fatalf("corpus samples %d, want 8 (%v)", len(samples), samples)
	}
	dir := t.TempDir()
	outPath := filepath.Join(dir, "model.eosn")
	ckptPath := filepath.Join(dir, "train.eosckpt")

	dec := moeTestDecoder(t, synth)
	cfg := moeTestTrainConfig(corpus, 80, ckptPath, outPath, "", 7)
	report, needle, err := TrainMoELoRA(context.Background(), dec, tok, cfg)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if needle == nil {
		t.Fatalf("nil trained needle")
	}
	t.Logf("initial=%.6f final=%.6f eval=%.6f steps=%d gradNorm=%g", report.InitialLoss, report.FinalLoss, report.EvalLoss, report.Steps, report.GradNorm)
	if !(report.FinalLoss < 0.5*report.InitialLoss) {
		t.Fatalf("loss did not drop >50%%: initial=%v final=%v", report.InitialLoss, report.FinalLoss)
	}
	if _, err := os.Stat(ckptPath); err != nil {
		t.Fatalf("checkpoint missing: %v", err)
	}
	if _, err := os.Stat(outPath); err != nil {
		t.Fatalf("output needle missing: %v", err)
	}

	// Resume equivalence with a constant LR schedule.
	decU := moeTestDecoder(t, synth)
	cfgU := moeTestTrainConfig(corpus, 12, "", "", "", 11)
	_, needleU, err := TrainMoELoRA(context.Background(), decU, tok, cfgU)
	if err != nil {
		t.Fatalf("unbroken train: %v", err)
	}
	splitCkpt := filepath.Join(dir, "split.eosckpt")
	decS1 := moeTestDecoder(t, synth)
	cfgS1 := moeTestTrainConfig(corpus, 5, splitCkpt, "", "", 11)
	if _, _, err := TrainMoELoRA(context.Background(), decS1, tok, cfgS1); err != nil {
		t.Fatalf("split first train: %v", err)
	}
	decS2 := moeTestDecoder(t, synth)
	cfgS2 := moeTestTrainConfig(corpus, 12, splitCkpt, "", splitCkpt, 11)
	_, needleS, err := TrainMoELoRA(context.Background(), decS2, tok, cfgS2)
	if err != nil {
		t.Fatalf("split resumed train: %v", err)
	}
	maxDiff := 0.0
	byKeyU := map[string]backend.MoELoRAProjection{}
	for _, p := range needleU.Weights.Projections {
		byKeyU[moeParamKey(p.Layer, p.Target)] = p
	}
	if len(byKeyU) != len(needleS.Weights.Projections) {
		t.Fatalf("projection count mismatch unbroken=%d split=%d", len(byKeyU), len(needleS.Weights.Projections))
	}
	for _, p := range needleS.Weights.Projections {
		q, ok := byKeyU[moeParamKey(p.Layer, p.Target)]
		if !ok {
			t.Fatalf("missing unbroken projection %s layer %d", p.Target, p.Layer)
		}
		for i := range p.AF32 {
			if d := math.Abs(float64(p.AF32[i] - q.AF32[i])); d > maxDiff {
				maxDiff = d
			}
		}
		for i := range p.BF32 {
			if d := math.Abs(float64(p.BF32[i] - q.BF32[i])); d > maxDiff {
				maxDiff = d
			}
		}
	}
	t.Logf("resume maxDiff=%g", maxDiff)
	if maxDiff >= 1e-5 {
		t.Fatalf("resume mismatch maxDiff=%v", maxDiff)
	}

	// Export / reload parity.
	tokens := []int{0, 1, 2}
	logitsTrained := runLoopedTokens(t, dec, tokens)
	loaded, err := LoadMoENeedleV3(outPath)
	if err != nil {
		t.Fatalf("load exported needle: %v", err)
	}
	decF := moeTestDecoder(t, synth)
	if err := decF.AttachNeedle(loaded); err != nil {
		t.Fatalf("attach loaded needle: %v", err)
	}
	logitsLoaded := runLoopedTokens(t, decF, tokens)
	diff := loopedMaxAbsDiff(logitsTrained, logitsLoaded)
	t.Logf("export reload maxDiff=%g", diff)
	if diff >= 1e-6 {
		t.Fatalf("export reload logits mismatch diff=%v", diff)
	}
}
