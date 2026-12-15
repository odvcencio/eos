package eosruntime

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"m31labs.dev/eos/runtime/backend"
)

func makeRecurrentMoE35BTestConfig() RecurrentMoETextConfig {
	layerTypes := make([]string, 40)
	for i := range 40 {
		if (i+1)%4 == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "linear_attention"
		}
	}
	return RecurrentMoETextConfig{
		ModelType:         "qwen3_5_moe_text",
		HiddenSize:        2048,
		NumLayers:         40,
		NumExperts:        256,
		ExpertsPerToken:   8,
		ExpertWidth:       512,
		SharedExpertWidth: 512,
		ResidualStreams:   4,
		ResidualRank:      256,
		RMSNormEpsilon:    1e-6,
		LayerTypes:        layerTypes,
		LinearKeyHeads:    16,
		LinearValueHeads:  32,
		LinearKeyWidth:    128,
		LinearValueWidth:  128,
		AttentionHeads:    16,
		KVHeads:           2,
		HeadWidth:         256,
		VocabSize:         248320,
		EndToken:          248044,
		MaxPositions:      32768,
	}
}

func TestRecurrentMoENeedleV2ContainerAndTargetResolver(t *testing.T) {
	cfg := makeRecurrentMoE35BTestConfig()
	geom := RecurrentMoEGeometryHash(cfg)

	// 1. Target resolver checks: exact DeltaNet vs IndexedAttention enforcement.
	l, slot, inD, outD, canon, err := ResolveRecurrentMoELoRATarget(cfg, "model.language_model.layers.0.linear_attn.out_proj")
	if err != nil || l != 0 || slot != backend.RecurrentMoELoRATargetAttnOut || inD != 4096 || outD != 2048 || canon != "linear_attn.out_proj" {
		t.Fatalf("resolve DeltaNet out_proj = (%d,%d,%d,%d,%q,%v)", l, slot, inD, outD, canon, err)
	}
	l, slot, inD, outD, canon, err = ResolveRecurrentMoELoRATarget(cfg, "model.language_model.layers.3.self_attn.o_proj")
	if err != nil || l != 3 || slot != backend.RecurrentMoELoRATargetAttnOut || inD != 4096 || outD != 2048 || canon != "self_attn.o_proj" {
		t.Fatalf("resolve IndexedAttn o_proj = (%d,%d,%d,%d,%q,%v)", l, slot, inD, outD, canon, err)
	}
	l, slot, inD, outD, canon, err = ResolveRecurrentMoELoRATarget(cfg, "model.language_model.layers.3.mlp.shared_expert.down_proj")
	if err != nil || l != 3 || slot != backend.RecurrentMoELoRATargetSharedDown || inD != 512 || outD != 2048 || canon != "mlp.shared_expert.down_proj" {
		t.Fatalf("resolve SharedExpert down_proj = (%d,%d,%d,%d,%q,%v)", l, slot, inD, outD, canon, err)
	}
	// Mismatched layer types and unsupported targets MUST fail closed.
	if _, _, _, _, _, err := ResolveRecurrentMoELoRATarget(cfg, "model.language_model.layers.0.self_attn.o_proj"); err == nil {
		t.Fatalf("expected error resolving self_attn.o_proj on DeltaNet layer 0")
	}
	if _, _, _, _, _, err := ResolveRecurrentMoELoRATarget(cfg, "model.language_model.layers.3.linear_attn.out_proj"); err == nil {
		t.Fatalf("expected error resolving linear_attn.out_proj on IndexedAttention layer 3")
	}
	if _, _, _, _, _, err := ResolveRecurrentMoELoRATarget(cfg, "model.language_model.layers.0.self_attn.q_proj"); err == nil {
		t.Fatalf("expected error resolving unsupported q_proj target")
	}

	// 2. Build full 40-layer Path A rank-8 RecurrentMoE Needle (80 projections -> 5.31 MiB BF16 payload).
	const r = 8
	tensors := make([]RecurrentMoENeedleV2Tensor, 0, 80)
	for layer := range 40 {
		attnName := "linear_attn.out_proj"
		if cfg.LayerTypes[layer] != "linear_attention" {
			attnName = "self_attn.o_proj"
		}
		aAttn := make([]uint16, r*4096)
		aAttn[0] = uint16(math.Float32bits(0.125) >> 16)
		bAttn := make([]uint16, 2048*r) // zero-init B
		tensors = append(tensors, RecurrentMoENeedleV2Tensor{
			ModulePath: fmt.Sprintf("model.language_model.layers.%d.%s", layer, attnName),
			Layer:      layer,
			Target:     attnName,
			InDim:      4096,
			OutDim:     2048,
			Rank:       r,
			Alpha:      float32(r),
			Scale:      1.0,
			A:          aAttn,
			B:          bAttn,
		})
		aSh := make([]uint16, r*512)
		aSh[0] = uint16(math.Float32bits(-0.25) >> 16)
		bSh := make([]uint16, 2048*r)
		tensors = append(tensors, RecurrentMoENeedleV2Tensor{
			ModulePath: fmt.Sprintf("model.language_model.layers.%d.mlp.shared_expert.down_proj", layer),
			Layer:      layer,
			Target:     "mlp.shared_expert.down_proj",
			InDim:      512,
			OutDim:     2048,
			Rank:       r,
			Alpha:      float32(r),
			Scale:      1.0,
			A:          aSh,
			B:          bSh,
		})
	}
	spec := RecurrentMoENeedleV2Spec{
		NeedleSpec: NeedleSpec{
			ID:        "recurrentMoE-go-error-wrap",
			Name:      "Go Error Wrapping Specialist",
			Languages: []string{"go"},
			Rank:      r,
			Alpha:     float32(r),
		},
		BaseCheckpointSHA256: "base-sha-123",
		PackedArtifactSHA256: "pack-sha-456",
		TokenizerSHA256:      "tok-sha-789",
		OperatorABI:          RecurrentMoELoRAOperatorABI,
		GeometryHash:         geom,
		ActivationPolicy:     "alora",
		ActivationSuffix:     "\n",
	}
	pkg, err := BuildRecurrentMoENeedleV2FromBF16(spec, tensors)
	if err != nil {
		t.Fatalf("BuildRecurrentMoENeedleV2FromBF16: %v", err)
	}
	tmpPath := filepath.Join(t.TempDir(), "recurrentMoE-go-error-wrap.eosn")
	if err := SaveRecurrentMoENeedleV2(tmpPath, pkg); err != nil {
		t.Fatalf("SaveRecurrentMoENeedleV2: %v", err)
	}
	sizeMiB := float64(pkg.FileBytes) / (1024 * 1024)
	if sizeMiB < 5.25 || sizeMiB > 5.45 {
		t.Fatalf("40L rank-8 RecurrentMoE Needle v2 size = %.2f MiB, want ~5.31-5.34 MiB", sizeMiB)
	}
	loaded, err := LoadRecurrentMoENeedleV2(tmpPath)
	if err != nil {
		t.Fatalf("LoadRecurrentMoENeedleV2: %v", err)
	}
	if len(loaded.Tensors) != 80 || loaded.PayloadSHA256 != pkg.PayloadSHA256 {
		t.Fatalf("loaded mismatch: tensors=%d sha=%q vs %q", len(loaded.Tensors), loaded.PayloadSHA256, pkg.PayloadSHA256)
	}
	if loaded.Tensors[0].A[0] != tensors[0].A[0] {
		t.Fatalf("BF16 payload round-trip mismatch")
	}

	// 3. Valid fingerprint conversion vs strict fingerprint mismatch rejection.
	goodFP := RecurrentMoENeedleFingerprints{
		BaseCheckpointSHA256: "base-sha-123",
		PackedArtifactSHA256: "pack-sha-456",
		TokenizerSHA256:      "tok-sha-789",
	}
	bw, err := loaded.ToBackendWeights(cfg, goodFP)
	if err != nil || len(bw.Projections) != 80 {
		t.Fatalf("ToBackendWeights goodFP: %v (projs=%d)", err, len(bw.Projections))
	}
	badFP := goodFP
	badFP.TokenizerSHA256 = "wrong-tok"
	if _, err := loaded.ToBackendWeights(cfg, badFP); err == nil {
		t.Fatalf("expected error on tokenizer fingerprint mismatch")
	}
	wrongCfg := cfg
	wrongCfg.HiddenSize = 4096
	if _, err := loaded.ToBackendWeights(wrongCfg, goodFP); err == nil {
		t.Fatalf("expected error on geometry hash mismatch")
	}

	// 4. SHA-256 tamper detection.
	raw, err := os.ReadFile(tmpPath)
	if err != nil {
		t.Fatal(err)
	}
	raw[len(raw)-1] ^= 0xff
	tampered := filepath.Join(t.TempDir(), "tampered.eosn")
	if err := os.WriteFile(tampered, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadRecurrentMoENeedleV2(tampered); err == nil {
		t.Fatalf("expected SHA-256 tamper error on corrupted .eosn v2 file")
	}
}

// fakeDelegateLoRAManager extends fakeTTCBatchBackend to implement backend.RecurrentMoELoRAManager
// and drive distinct patch token sequences per Needle in /v1/delegate end-to-end tests.
type fakeDelegateLoRABackend struct {
	*fakeTTCBatchBackend
	mu          sync.Mutex
	adapterSeqs map[string][]int32 // adapterID -> exact output token sequence
	baseSeq     []int32
	loaded      int
	released    int
}

type fakeDelegateHandle struct {
	parent  *fakeDelegateLoRABackend
	id      string
	digest  string
	seq     []int32
	relOnce bool
}

func (h *fakeDelegateHandle) AdapterID() string { return h.id }
func (h *fakeDelegateHandle) Digest() string    { return h.digest }
func (h *fakeDelegateHandle) DeviceBytes() int  { return 1024 }
func (h *fakeDelegateHandle) Release() error {
	h.parent.mu.Lock()
	defer h.parent.mu.Unlock()
	if !h.relOnce {
		h.relOnce = true
		h.parent.released++
	}
	return nil
}

type fakeDelegateSession struct {
	parent  *fakeDelegateLoRABackend
	adapter *fakeDelegateHandle
	ident   backend.RecurrentMoEAdapterIdentity
	step    int
	closed  bool
}

func (b *fakeDelegateLoRABackend) LoadRecurrentMoELoRA(w backend.RecurrentMoELoRAWeights) (backend.RecurrentMoELoRAHandle, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.loaded++
	return &fakeDelegateHandle{
		parent: b,
		id:     w.AdapterID,
		digest: w.Digest,
		seq:    b.adapterSeqs[w.AdapterID],
	}, nil
}

func (b *fakeDelegateLoRABackend) StartDeltaNetDecode(_ []backend.DeltaNetBoundary) (backend.DeltaNetDecodeSession, error) {
	return b.openDelSess(), nil
}
func (b *fakeDelegateLoRABackend) StartZeroDeltaNetDecode(_ []int) (backend.DeltaNetDecodeSession, error) {
	return b.openDelSess(), nil
}
func (b *fakeDelegateLoRABackend) openDelSess() *fakeDelegateSession {
	b.fakeTTCBatchBackend.mu.Lock()
	b.fakeTTCBatchBackend.openSessions++
	b.fakeTTCBatchBackend.mu.Unlock()
	return &fakeDelegateSession{parent: b, ident: backend.RecurrentMoEAdapterIdentity{ActivatedAtPos: -1}}
}

func (b *fakeDelegateLoRABackend) StepResidentBatch(items []backend.RecurrentMoEBatchStepItem) ([]backend.RecurrentMoEBatchStepResult, error) {
	results := make([]backend.RecurrentMoEBatchStepResult, len(items))
	for i, it := range items {
		s, ok := it.Session.(*fakeDelegateSession)
		if !ok || s.closed {
			return nil, fmt.Errorf("invalid delegate session at slot %d", i)
		}
		seq := b.baseSeq
		if s.adapter != nil && len(s.adapter.seq) > 0 {
			seq = s.adapter.seq
		}
		var tok int32 = b.eosToken
		if s.step < len(seq) {
			tok = seq[s.step]
		}
		s.step++
		if it.SkipReadout && !it.NeedLogits && it.TopK == 0 && len(it.SelectedLogits) == 0 {
			continue
		}
		logits := make([]float32, b.vocabSize)
		for j := range logits {
			logits[j] = -10.0
		}
		logits[tok] = 10.0
		results[i].GreedyToken = tok
		if it.NeedLogits {
			results[i].Logits = logits
		}
		if it.TopK > 0 {
			results[i].TopKIDs = []int32{tok}
			results[i].TopKLogits = []float32{10.0}
			results[i].LogitMax = 10.0
			results[i].LogZ = 10.0
			results[i].Entropy = 0.0
		}
	}
	return results, nil
}

func (s *fakeDelegateSession) AdapterIdentity() backend.RecurrentMoEAdapterIdentity { return s.ident }
func (s *fakeDelegateSession) ActivateAdapter(raw backend.RecurrentMoELoRAHandle, atPos int) error {
	if raw == nil {
		return nil
	}
	h, ok := raw.(*fakeDelegateHandle)
	if !ok {
		return fmt.Errorf("wrong handle type")
	}
	s.adapter = h
	s.ident = backend.RecurrentMoEAdapterIdentity{AdapterID: h.id, Digest: h.digest, ActivatedAtPos: atPos, Active: true}
	return nil
}
func (s *fakeDelegateSession) Clone() (backend.DeltaNetDecodeSession, error) {
	s.parent.fakeTTCBatchBackend.mu.Lock()
	s.parent.fakeTTCBatchBackend.openSessions++
	s.parent.fakeTTCBatchBackend.cloneCalls++
	s.parent.fakeTTCBatchBackend.mu.Unlock()
	cp := *s
	return &cp, nil
}
func (s *fakeDelegateSession) CopyFrom(raw backend.DeltaNetDecodeSession) error {
	src := raw.(*fakeDelegateSession)
	s.adapter = src.adapter
	s.ident = src.ident
	s.step = src.step
	return nil
}
func (s *fakeDelegateSession) ForwardDeltaNetToken(_ int, _, _ []float32) error { return nil }
func (s *fakeDelegateSession) Close() error {
	if !s.closed {
		s.closed = true
		s.parent.fakeTTCBatchBackend.mu.Lock()
		s.parent.fakeTTCBatchBackend.openSessions--
		s.parent.fakeTTCBatchBackend.mu.Unlock()
	}
	return nil
}
func (s *fakeDelegateSession) LoadIndexedAttentionContext(_ []backend.IndexedAttentionBoundary, _ int) (bool, error) {
	return true, nil
}
func (s *fakeDelegateSession) ForwardIndexedAttentionToken(_ int, _, _, _ []float32) error {
	return nil
}
func (s *fakeDelegateSession) StartRoutedDecode(_ []backend.RecurrentMoEDecodePLEBoundary, _ bool) (bool, error) {
	return true, nil
}
func (s *fakeDelegateSession) ForwardRoutedDecodeToken(streams, _ []float32, _ [][]float32) error {
	streams[0] = 1
	return nil
}
func (s *fakeDelegateSession) ForwardRoutedDecodeGreedy(streams, _ []float32, _ [][]float32) (int32, error) {
	return s.parent.eosToken, nil
}
func (s *fakeDelegateSession) StartResidentPrefill() (bool, error) { return true, nil }
func (s *fakeDelegateSession) ForwardResidentPrefill(lastStreams, _, _ []float32, _ [][]float32) error {
	s.parent.fakeTTCBatchBackend.mu.Lock()
	s.parent.fakeTTCBatchBackend.prefillCalls++
	s.parent.fakeTTCBatchBackend.mu.Unlock()
	if len(lastStreams) > 0 {
		lastStreams[0] = 1
	}
	return nil
}

func TestRecurrentMoEDelegateEnsembleB8ASTAndAsyncTriStateVerifier(t *testing.T) {
	// Tokenize exact Go return statements as single tokens for a clean, deterministic end-to-end test.
	tokJSON := `{"model":{"type":"BPE","vocab":{" ":0,"\n":1,"return a + b":2,"return a - b":3,"return ???":4,"<|im_end|>":5,"p":6},"merges":[]},"added_tokens":[{"id":2,"content":"return a + b","special":false},{"id":3,"content":"return a - b","special":false},{"id":4,"content":"return ???","special":false},{"id":5,"content":"<|im_end|>","special":true}]}`
	tok, err := LoadHFBPETokenizerFromBytes([]byte(tokJSON))
	if err != nil {
		t.Fatal(err)
	}

	baseFB := &fakeTTCBatchBackend{maxBatch: 8, vocabSize: 7, eosToken: 5}
	delBackend := &fakeDelegateLoRABackend{
		fakeTTCBatchBackend: baseFB,
		baseSeq:             []int32{4, 5}, // base emits invalid Go AST ("return ???")
		adapterSeqs: map[string][]int32{
			"needle-bad-ast":  {4, 5}, // invalid Go AST
			"needle-wrong-op": {3, 5}, // valid Go AST ("return a - b"), fails shell verifier!
			"needle-good-add": {2, 5}, // valid Go AST ("return a + b"), PASSES shell verifier!
		},
	}

	cfg := RecurrentMoETextConfig{
		HiddenSize:        1,
		NumLayers:         1,
		SharedExpertWidth: 1,
		ResidualStreams:   1,
		ResidualRank:      1,
		RMSNormEpsilon:    1e-6,
		LayerTypes:        []string{"linear_attention"},
		LinearKeyHeads:    1,
		LinearValueHeads:  1,
		LinearKeyWidth:    1,
		LinearValueWidth:  1,
		EndToken:          5,
		VocabSize:         7,
		MaxPositions:      256,
	}
	linear := func(rows int, values ...float32) *LinearWeight {
		return &LinearWeight{Rows: rows, Cols: 1, Format: WeightFormatF32, F32: values}
	}
	recurrentMoEModel := &RecurrentMoETextModel{
		cfg:              cfg,
		mixer:            recurrentMoEResidual{norm: []float32{1}, mixDown: linear(1, 0), mixUp: linear(1, 0), streams: 1, eps: 1e-6},
		vocabHead:        &fakeTTCVocabHead{backend: baseFB},
		prefillBlockSize: 32,
		denseDecode:      delBackend,
		routedDecode:     delBackend,
		residentPrefill:  true,
		deviceReadout:    true,
		read: func(_ string, index *int64) (SafeTensorData, error) {
			val := float32(0)
			if index != nil {
				val = float32(*index)
			}
			return SafeTensorData{
				Shape: []int64{1},
				DType: "F32",
				Bytes: binary.LittleEndian.AppendUint32(nil, math.Float32bits(val)),
			}, nil
		},
	}

	// Save 3 real `.eosn` v2 Needle files on disk and register them in a NeedleIndex.
	dir := t.TempDir()
	entries := make([]NeedleIndexEntry, 0, 3)
	for _, id := range []string{"needle-bad-ast", "needle-wrong-op", "needle-good-add"} {
		pkg, err := BuildRecurrentMoENeedleV2FromBF16(RecurrentMoENeedleV2Spec{
			NeedleSpec: NeedleSpec{
				ID:        id,
				Name:      id,
				Languages: []string{"go"},
				Rank:      1,
				Alpha:     1,
			},
			OperatorABI:      RecurrentMoELoRAOperatorABI,
			GeometryHash:     RecurrentMoEGeometryHash(cfg),
			ActivationPolicy: "alora",
			ActivationSuffix: "\n",
		}, []RecurrentMoENeedleV2Tensor{{
			ModulePath: "model.language_model.layers.0.linear_attn.out_proj",
			Layer:      0,
			Target:     "linear_attn.out_proj",
			InDim:      1,
			OutDim:     1,
			Rank:       1,
			Alpha:      1,
			Scale:      1,
			A:          []uint16{0x3f80},
			B:          []uint16{0x3f80},
		}})
		if err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(dir, id+".eosn")
		if err := SaveRecurrentMoENeedleV2(p, pkg); err != nil {
			t.Fatal(err)
		}
		entries = append(entries, NeedleIndexEntry{Spec: pkg.Spec.NeedleSpec, Path: p, FileBytes: pkg.FileBytes})
	}
	reg := &NeedleIndex{Version: int(needleIndexVersion), Entries: entries}
	reg.RebuildLookup()

	eng, err := NewDelegateEngine(DelegateEngineConfig{
		RecurrentMoEModel: recurrentMoEModel,
		Tokenizer:  tok,
		Registry:   reg,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine RecurrentMoE: %v", err)
	}
	defer func() {
		if err := eng.Close(); err != nil {
			t.Fatalf("eng.Close: %v", err)
		}
		if baseFB.openSessions != 0 {
			t.Fatalf("session leak: openSessions=%d", baseFB.openSessions)
		}
		if delBackend.loaded != delBackend.released {
			t.Fatalf("GPU LoRA handle leak: loaded=%d released=%d", delBackend.loaded, delBackend.released)
		}
	}()

	prefix := "package p\nfunc add(a, b int) int {\n\t"
	suffix := "\n}\n"

	// 1. Real Go AST + real shell command verifier picks needle-good-add out of B=8 heterogeneous ensemble!
	resp, err := eng.Delegate(context.Background(), DelegateRequest{
		Task:          "add two integers",
		Language:      "go",
		FilePath:      "add.go",
		Prefix:        prefix,
		Suffix:        suffix,
		NeedleIDs:     []string{"needle-bad-ast", "needle-wrong-op", "needle-good-add"},
		VerifyCommand: `grep -q "return a + b" "$EOS_CANDIDATE_FILE"`,
	})
	if err != nil {
		t.Fatalf("Delegate verified: %v", err)
	}
	if resp.Status != "verified" || !resp.ASTValid || !resp.VerifierPassed || resp.VerifierStatus != "passed" {
		t.Fatalf("unexpected verified response: %+v", resp)
	}
	if resp.WinningAdapterID != "needle-good-add" || !strings.Contains(resp.Patch, "return a + b") {
		t.Fatalf("expected needle-good-add winning patch, got adapter=%q patch=%q", resp.WinningAdapterID, resp.Patch)
	}
	if resp.CandidatesTried != 8 || baseFB.prefillCalls != 1 {
		t.Fatalf("expected B=8 single-prefill ensemble, got candidates=%d prefills=%d", resp.CandidatesTried, baseFB.prefillCalls)
	}

	// 2. Tri-state honesty: no VerifyCommand -> AST passes, VerifierStatus MUST be "not_run" (NOT "passed")!
	resp2, err := eng.Delegate(context.Background(), DelegateRequest{
		Task:      "add two integers",
		Language:  "go",
		FilePath:  "add.go",
		Prefix:    prefix,
		Suffix:    suffix,
		NeedleIDs: []string{"needle-good-add"},
	})
	if err != nil {
		t.Fatalf("Delegate no-cmd: %v", err)
	}
	if resp2.Status != "verified" || !resp2.ASTValid || resp2.VerifierStatus != "not_run" {
		t.Fatalf("expected VerifierStatus=not_run when no shell command configured, got %+v", resp2)
	}

	// 3. Failing shell command across all candidates -> Status="escalate", VerifierPassed=false, VerifierStatus="failed"!
	resp3, err := eng.Delegate(context.Background(), DelegateRequest{
		Task:          "add two integers",
		Language:      "go",
		FilePath:      "add.go",
		Prefix:        prefix,
		Suffix:        suffix,
		NeedleIDs:     []string{"needle-good-add"},
		VerifyCommand: "exit 1",
	})
	if err != nil {
		t.Fatalf("Delegate failing-cmd: %v", err)
	}
	if resp3.Status != "escalate" || resp3.VerifierPassed || resp3.VerifierStatus != "failed" {
		t.Fatalf("expected escalate+failed when shell verifier fails, got %+v", resp3)
	}
}
