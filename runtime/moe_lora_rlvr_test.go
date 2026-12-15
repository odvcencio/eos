package eosruntime

import (
	"context"
	"math"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func TestMoELoRACorpusParseWeight(t *testing.T) {
	tok := moeTestTokenizer(t)
	cases := []struct {
		name string
		line string
		want float32
		has  bool
	}{
		{"weight", `{"prompt":"a","completion":"x","weight":2.5}`, 2.5, true},
		{"advantage", `{"prompt":"a","completion":"x","advantage":-1.5}`, -1.5, true},
		{"reward", `{"prompt":"a","completion":"x","reward":0.25}`, 0.25, true},
		{"omitted", `{"prompt":"a","completion":"x"}`, 0, false},
		{"explicit zero", `{"prompt":"a","completion":"x","weight":0}`, 0, true},
		{"negative int weight", `{"prompt":"a","completion":"x","weight":-3}`, -3, true},
		{"weight beats advantage", `{"prompt":"a","completion":"x","weight":3,"advantage":-9}`, 3, true},
		{"advantage beats reward", `{"prompt":"a","completion":"x","advantage":-2,"reward":5}`, -2, true},
		{"messages weight", `{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"x"}],"weight":-2}`, -2, true},
		{"input_ids weight", `{"input_ids":[3,7,1],"weight":4}`, 4, true},
		{"text weight", `{"text":"ax","weight":0.5}`, 0.5, true},
	}
	for _, tc := range cases {
		s, ok, err := moeParseCorpusLine(tc.line, tok)
		if err != nil {
			t.Fatalf("%s: parse: %v", tc.name, err)
		}
		if !ok {
			t.Fatalf("%s: not ok", tc.name)
		}
		if s.HasWeight != tc.has {
			t.Fatalf("%s: HasWeight=%v want %v", tc.name, s.HasWeight, tc.has)
		}
		if math.Abs(float64(s.Weight-tc.want)) > 1e-6 {
			t.Fatalf("%s: Weight=%v want %v", tc.name, s.Weight, tc.want)
		}
		wantEff := tc.want
		if !tc.has {
			wantEff = 1
		}
		if math.Abs(float64(s.effectiveWeight()-wantEff)) > 1e-6 {
			t.Fatalf("%s: effectiveWeight=%v want %v", tc.name, s.effectiveWeight(), wantEff)
		}
	}
	if _, _, err := moeParseCorpusLine(`{"prompt":"a","completion":"x","weight":"heavy"}`, tok); err == nil {
		t.Fatalf("non-numeric weight: want error, got nil")
	}
	// Direct effectiveWeight semantics.
	if got := (MoELoRATrainSample{}).effectiveWeight(); got != 1 {
		t.Fatalf("default effectiveWeight=%v want 1", got)
	}
	if got := (MoELoRATrainSample{Weight: 2.5}).effectiveWeight(); got != 2.5 {
		t.Fatalf("programmatic effectiveWeight=%v want 2.5", got)
	}
	if got := (MoELoRATrainSample{Weight: 0, HasWeight: true}).effectiveWeight(); got != 0 {
		t.Fatalf("masked effectiveWeight=%v want 0", got)
	}
	if got := (MoELoRATrainSample{Weight: -1, HasWeight: true}).effectiveWeight(); got != -1 {
		t.Fatalf("negative effectiveWeight=%v want -1", got)
	}
}

func TestMoELoRARLVRWeightScaling(t *testing.T) {
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := moeTestTokenizer(t)
	cfg := MoELoRATrainConfig{
		Rank: 4, Alpha: 4, Seed: 42,
		Targets: []backend.MoENeedleTarget{
			backend.MoETargetAttnOut, backend.MoETargetMLPParallel,
			backend.MoETargetRouter, backend.MoETargetRouterBias,
			backend.MoETargetVocabHead,
		},
	}
	tr, err := newMoELoRATrainer(dec, tok, cfg, newMoeRNG(4242))
	if err != nil {
		t.Fatalf("trainer: %v", err)
	}
	brng := newMoeRNG(777)
	for _, p := range tr.params {
		scale := 0.08
		if p.proj.Target == backend.MoETargetRouter {
			scale = 0.35
		}
		for i := range p.proj.BF32 {
			p.proj.BF32[i] = float32(brng.norm() * scale)
		}
	}
	type gradSnap struct{ dA, dB, dBias []float32 }
	capture := func(weight float32, has bool) ([]gradSnap, float64) {
		t.Helper()
		sample := MoELoRATrainSample{
			PromptIDs: []int{3}, TargetIDs: []int{7}, LossMask: []uint8{1, 0},
			Weight: weight, HasWeight: has,
		}
		tr.zeroGrads()
		if err := tr.attachNeedle(); err != nil {
			t.Fatalf("attach: %v", err)
		}
		ce, _, _, err := tr.sampleLossGrad(sample, nil, true)
		if err != nil {
			t.Fatalf("sampleLossGrad: %v", err)
		}
		snap := make([]gradSnap, len(tr.params))
		for i, p := range tr.params {
			snap[i] = gradSnap{
				dA:    append([]float32(nil), p.dA...),
				dB:    append([]float32(nil), p.dB...),
				dBias: append([]float32(nil), p.dBias...),
			}
		}
		return snap, ce
	}
	base, baseCE := capture(0, false)
	if !(baseCE > 0) || math.IsNaN(baseCE) || math.IsInf(baseCE, 0) {
		t.Fatalf("base CE=%v want positive finite", baseCE)
	}
	nonzero := 0
	for _, g := range base {
		for _, v := range g.dA {
			if v != 0 {
				nonzero++
			}
		}
		for _, v := range g.dB {
			if v != 0 {
				nonzero++
			}
		}
		for _, v := range g.dBias {
			if v != 0 {
				nonzero++
			}
		}
	}
	if nonzero == 0 {
		t.Fatalf("base gradients all zero; cannot test weight scaling")
	}
	check := func(name string, weight float32, has bool, factor float32) {
		t.Helper()
		snap, ce := capture(weight, has)
		if math.Abs(ce-baseCE) > 1e-9 {
			t.Fatalf("%s: CE metric changed with weight: base=%v got=%v (metrics must stay unweighted)", name, baseCE, ce)
		}
		compare := func(label string, got, base []float32) {
			t.Helper()
			if len(got) != len(base) {
				t.Fatalf("%s %s len %d vs %d", name, label, len(got), len(base))
			}
			for i := range got {
				want := factor * base[i]
				diff := math.Abs(float64(got[i] - want))
				tol := 1e-6 + 1e-4*math.Abs(float64(want))
				if diff > tol {
					t.Fatalf("%s %s[%d] got=%v want=%v (factor %v, base %v)", name, label, i, got[i], want, factor, base[i])
				}
			}
		}
		for pi := range snap {
			compare("dA", snap[pi].dA, base[pi].dA)
			compare("dB", snap[pi].dB, base[pi].dB)
			compare("dBias", snap[pi].dBias, base[pi].dBias)
		}
	}
	check("default", 0, false, 1)
	check("2.5x", 2.5, true, 2.5)
	check("negative advantage", -1, true, -1)
	check("zero mask-out", 0, true, 0)
}

func TestMoELoRARouterBiasGradCheck(t *testing.T) {
	synth := buildSyntheticFixture(t)
	dec := moeTestDecoder(t, synth)
	tok := moeTestTokenizer(t)
	cfg := MoELoRATrainConfig{
		Rank: 4, Alpha: 4, Seed: 42,
		Targets: []backend.MoENeedleTarget{
			backend.MoETargetRouter, backend.MoETargetRouterBias,
		},
	}
	tr, err := newMoELoRATrainer(dec, tok, cfg, newMoeRNG(4242))
	if err != nil {
		t.Fatalf("trainer: %v", err)
	}
	const layer = 5
	pBias := tr.paramFor(layer, backend.MoETargetRouterBias)
	if pBias == nil {
		t.Fatalf("missing router_bias param layer %d", layer)
	}
	wantOut := moeRouterOutDim(&dec.layers[layer], dec.cfg)
	if pBias.proj.Rank != 0 {
		t.Fatalf("router_bias Rank=%d want 0 (bias-only)", pBias.proj.Rank)
	}
	if pBias.proj.DType != "bias" {
		t.Fatalf("router_bias DType=%q want bias", pBias.proj.DType)
	}
	if pBias.proj.OutDim != wantOut {
		t.Fatalf("router_bias OutDim=%d want moeRouterOutDim=%d", pBias.proj.OutDim, wantOut)
	}
	if len(pBias.proj.BiasDelta) != wantOut || len(pBias.dBias) != wantOut || len(pBias.mBias) != wantOut || len(pBias.vBias) != wantOut {
		t.Fatalf("router_bias lens BiasDelta=%d dBias=%d mBias=%d vBias=%d want %d",
			len(pBias.proj.BiasDelta), len(pBias.dBias), len(pBias.mBias), len(pBias.vBias), wantOut)
	}
	if len(pBias.proj.AF32) != 0 || len(pBias.proj.BF32) != 0 {
		t.Fatalf("router_bias should have no A/B payload, got %d/%d", len(pBias.proj.AF32), len(pBias.proj.BF32))
	}
	for i, v := range pBias.proj.BiasDelta {
		if v != 0 {
			t.Fatalf("router_bias BiasDelta[%d]=%v want initial 0", i, v)
		}
	}
	// buildNeedle preserves the bias-only form.
	needle := tr.buildNeedle()
	foundBias := false
	for _, proj := range needle.Weights.Projections {
		if proj.Target == backend.MoETargetRouterBias && proj.Layer == layer {
			foundBias = true
			if proj.Rank != 0 || proj.DType != "bias" || len(proj.BiasDelta) != wantOut {
				t.Fatalf("needle router_bias proj rank=%d dtype=%q biasLen=%d", proj.Rank, proj.DType, len(proj.BiasDelta))
			}
		}
	}
	if !foundBias {
		t.Fatalf("needle missing router_bias proj layer %d", layer)
	}

	// Analytic dBias via the straight-through router gradient.
	sample := MoELoRATrainSample{PromptIDs: []int{3}, TargetIDs: []int{7}, LossMask: []uint8{1, 0}}
	tr.zeroGrads()
	if err := tr.attachNeedle(); err != nil {
		t.Fatalf("attach: %v", err)
	}
	ce, _, _, err := tr.sampleLossGrad(sample, nil, true)
	if err != nil {
		t.Fatalf("sampleLossGrad: %v", err)
	}
	j, mag := moeBestGradEntry(pBias.dBias)
	if j < 0 || mag <= 1e-7 {
		t.Fatalf("router_bias dBias never accumulated (best idx=%d mag=%v)", j, mag)
	}
	analytic := float64(pBias.dBias[j])
	t.Logf("router_bias layer %d dBias[%d]=%v ce=%v", layer, j, analytic, ce)

	// Finite-difference check of the straight-through identity
	// dL/dBiasDelta = dL/dRouterLogit. BiasDelta itself enters the
	// decoder only through the discrete top-k selection key, so the
	// trainer defines its gradient as the router-logit gradient;
	// verify that quantity by central differences on the actual
	// decoder loss, using a rank-1 Router probe (row 0 of A set to
	// x/||x||^2 for the layer's router input x, B column 0 = +/-eps
	// at expert j) that adds exactly +/-eps to router logit j.
	pRouter := tr.paramFor(layer, backend.MoETargetRouter)
	if pRouter == nil {
		t.Fatalf("missing router param layer %d", layer)
	}
	minTrace, captureAttn := tr.backwardLogicalPlan()
	state := dec.NewState()
	_, trace, _, err := dec.ForwardLoopedTokenTrainRange(state, sample.PromptIDs[0], 0, minTrace, captureAttn)
	if err != nil {
		t.Fatalf("trace forward: %v", err)
	}
	var x []float32
	for i := range trace.Layers {
		if trace.Layers[i].Layer == layer {
			x = append([]float32(nil), trace.Layers[i].MLPNormed...)
		}
	}
	if len(x) != pRouter.proj.InDim {
		t.Fatalf("router input len=%d want InDim=%d", len(x), pRouter.proj.InDim)
	}
	var normSq float64
	for _, v := range x {
		normSq += float64(v) * float64(v)
	}
	if normSq == 0 {
		t.Fatalf("router input is zero vector")
	}
	origA := append([]float32(nil), pRouter.proj.AF32...)
	origB := append([]float32(nil), pRouter.proj.BF32...)
	origScale := pRouter.proj.Scale
	lossFn := func() float64 {
		t.Helper()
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
	setProbe := func(delta float32) {
		for i := range pRouter.proj.AF32 {
			pRouter.proj.AF32[i] = 0
		}
		for i, v := range x {
			pRouter.proj.AF32[i] = float32(float64(v) / normSq)
		}
		for i := range pRouter.proj.BF32 {
			pRouter.proj.BF32[i] = 0
		}
		pRouter.proj.BF32[j*pRouter.proj.Rank] = delta
		pRouter.proj.Scale = 1
	}
	setProbe(fdEps)
	lp := lossFn()
	setProbe(-fdEps)
	lm := lossFn()
	copy(pRouter.proj.AF32, origA)
	copy(pRouter.proj.BF32, origB)
	pRouter.proj.Scale = origScale
	if err := tr.attachNeedle(); err != nil {
		t.Fatalf("restore attach: %v", err)
	}
	fd := (lp - lm) / (2 * float64(fdEps))
	denom := math.Max(math.Abs(fd), math.Abs(analytic))
	absErr := math.Abs(fd - analytic)
	rel := absErr / denom
	t.Logf("router_bias dBias[%d] analytic=%.8g fd(logit)=%.8g rel=%.3g", j, analytic, fd, rel)
	if rel >= 1e-3 && absErr >= 5e-5 {
		t.Fatalf("router_bias straight-through gradient mismatch analytic=%v fd=%v rel=%v", analytic, fd, rel)
	}

	// Checkpoint round-trip preserves BiasDelta and optimizer state.
	pBias.proj.BiasDelta[j] = 0.321
	if len(pBias.mBias) > 0 {
		pBias.mBias[0] = 0.123
	}
	if len(pBias.vBias) > 0 {
		pBias.vBias[0] = 0.456
	}
	ckptPath := t.TempDir() + "/router_bias.eosckpt"
	if err := saveMoELoRACheckpoint(ckptPath, tr.params, 7, 99); err != nil {
		t.Fatalf("save checkpoint: %v", err)
	}
	dec2 := moeTestDecoder(t, synth)
	tr2, err := newMoELoRATrainer(dec2, tok, cfg, newMoeRNG(1))
	if err != nil {
		t.Fatalf("trainer2: %v", err)
	}
	if _, _, err := loadMoELoRACheckpoint(ckptPath, tr2.params, tr2.byKey); err != nil {
		t.Fatalf("load checkpoint: %v", err)
	}
	p2 := tr2.paramFor(layer, backend.MoETargetRouterBias)
	if p2 == nil {
		t.Fatalf("loaded trainer missing router_bias")
	}
	if len(p2.proj.BiasDelta) != len(pBias.proj.BiasDelta) || len(p2.mBias) != len(pBias.mBias) || len(p2.vBias) != len(pBias.vBias) {
		t.Fatalf("loaded router_bias lens bias=%d m=%d v=%d want %d/%d/%d",
			len(p2.proj.BiasDelta), len(p2.mBias), len(p2.vBias),
			len(pBias.proj.BiasDelta), len(pBias.mBias), len(pBias.vBias))
	}
	for i := range pBias.proj.BiasDelta {
		if p2.proj.BiasDelta[i] != pBias.proj.BiasDelta[i] {
			t.Fatalf("checkpoint BiasDelta[%d]=%v want %v", i, p2.proj.BiasDelta[i], pBias.proj.BiasDelta[i])
		}
		if p2.mBias[i] != pBias.mBias[i] || p2.vBias[i] != pBias.vBias[i] {
			t.Fatalf("checkpoint optimizer state[%d] mismatch m %v/%v v %v/%v", i, p2.mBias[i], pBias.mBias[i], p2.vBias[i], pBias.vBias[i])
		}
	}

	// End-to-end: BiasDelta actually updates after training steps.
	corpus := moeTestCorpusPath(t)
	dec3 := moeTestDecoder(t, synth)
	trainCfg := MoELoRATrainConfig{
		Rank: 4, Alpha: 4, Steps: 3, BatchSize: 2, GradAccum: 1, SeqLen: 16,
		LR: 0.05, MinLR: 0.05, WeightDecay: 0, GradClip: 5, Seed: 7,
		CorpusPath: corpus,
		Targets:    []backend.MoENeedleTarget{backend.MoETargetRouterBias},
	}
	_, trained, err := TrainMoELoRA(context.Background(), dec3, tok, trainCfg)
	if err != nil {
		t.Fatalf("TrainMoELoRA router_bias only: %v", err)
	}
	if trained == nil {
		t.Fatalf("nil trained needle")
	}
	maxBias := 0.0
	sawBias := false
	for _, proj := range trained.Weights.Projections {
		if proj.Target != backend.MoETargetRouterBias {
			continue
		}
		sawBias = true
		if proj.Rank != 0 || proj.DType != "bias" {
			t.Fatalf("trained router_bias rank=%d dtype=%q want 0/bias", proj.Rank, proj.DType)
		}
		for _, v := range proj.BiasDelta {
			if a := math.Abs(float64(v)); a > maxBias {
				maxBias = a
			}
		}
	}
	if !sawBias {
		t.Fatalf("trained needle has no router_bias projections")
	}
	if maxBias <= 1e-7 {
		t.Fatalf("router_bias BiasDelta never updated after training steps (max=%v)", maxBias)
	}
	t.Logf("trained router_bias max|BiasDelta|=%v", maxBias)
}
