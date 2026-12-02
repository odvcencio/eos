package eosruntime

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	arbiter "m31labs.dev/arbiter"
	arbiterv1 "m31labs.dev/arbiter/api/arbiter/v1"
	"m31labs.dev/arbiter/arbtest"
	"m31labs.dev/arbiter/capability"
	"m31labs.dev/arbiter/expert"
	"m31labs.dev/arbiter/workflow"
)

func TestArbiterPluginCanonicalPolicySyncAndSuite(t *testing.T) {
	policyPath := filepath.Clean(filepath.Join("..", "..", "arbiter", "examples", "factory", "software_factory.arb"))
	testPath := filepath.Clean(filepath.Join("..", "..", "arbiter", "examples", "factory", "software_factory.test.arb"))
	if _, err := os.Stat(policyPath); err != nil {
		t.Skipf("sibling arbiter repo not present at %s: %v", policyPath, err)
	}

	diskBytes, err := os.ReadFile(policyPath)
	if err != nil {
		t.Fatalf("read %s: %v", policyPath, err)
	}
	if !bytes.Equal(diskBytes, DefaultSoftwareFactoryPolicySource()) {
		t.Fatalf("DefaultSoftwareFactoryPolicySource() drifted from %s", policyPath)
	}

	res, err := arbtest.RunFile(testPath, arbtest.Options{Verbose: true})
	if err != nil {
		t.Fatalf("arbtest.RunFile(%s): %v", testPath, err)
	}
	if res.Failed != 0 {
		for _, c := range res.Cases {
			if !c.Passed {
				t.Errorf("[FAIL] %s: %s", c.Name, c.Error)
			}
		}
		t.Fatalf("expected 0 failures in software_factory.test.arb, got %d", res.Failed)
	}
	if res.Coverage.Total == 0 || len(res.Coverage.Uncovered) > 0 {
		t.Fatalf("expected 100%% rule coverage, got total=%d uncovered=%v", res.Coverage.Total, res.Coverage.Uncovered)
	}
}

func TestArbiterPluginEndToEnd(t *testing.T) {
	ctx := context.Background()

	// Build a fast deterministic local DelegateEngine whose LM emits "}" and has
	// geometry-compatible needles in NeedleIndex (including a canary needle).
	lmPkg, idx, emb, needleDir := buildDelegateTestModelAndNeedle(t, "}")
	defer lmPkg.Model.Close()

	// Add a canary needle to the index as well so canary routing/rollout is available.
	canarySpec := NeedleSpec{
		ID:               "canary-go-errwrap",
		Name:             "canary-go-errwrap",
		Description:      "canary Go error wrapping surgical adapter",
		Category:         "canary",
		Languages:        []string{"go"},
		Tags:             []string{"canary", "errwrap"},
		BaseModel:        "eos-needle-tiny",
		BaseGeometryHash: DecoderConfigGeometryHash(lmPkg.Model.Config),
		Rank:             4,
		Alpha:            8,
		Targets:          []string{"q_proj"},
		Verifier:         NeedleVerifierSpec{VerifyAST: true},
	}
	qDim := lmPkg.Model.Config.NumAttentionHeads * lmPkg.Model.Config.HeadDim
	canaryPkg, err := QuantizeNeedleFromF32(canarySpec, map[string][]float32{
		"layer.0.q_proj.lora_A": make([]float32, 4*lmPkg.Model.Config.HiddenSize),
		"layer.0.q_proj.lora_B": make([]float32, qDim*4),
	}, WeightFormatQ8, 16)
	if err != nil {
		t.Fatalf("QuantizeNeedleFromF32(canary): %v", err)
	}
	canaryPath := filepath.Join(needleDir, "canary-go-errwrap.needle")
	if err := SaveNeedleFile(canaryPath, canaryPkg); err != nil {
		t.Fatalf("SaveNeedleFile(canary): %v", err)
	}
	idx.Upsert(NeedleIndexEntry{
		Spec:      canaryPkg.Spec,
		Path:      canaryPath,
		FileBytes: canaryPkg.FileBytes,
		Embedding: []float32{0.2, 0.8, 0.0, 0.0},
	})

	delegateEng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:     lmPkg.Model,
		Tokenizer: lmPkg.Tokenizer,
		Registry:  idx,
		Embedder:  emb,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine: %v", err)
	}
	defer delegateEng.Close()

	// Stand up a mock OpenAI-compatible frontier teacher server that verifies incoming
	// escalation prompts contain diagnostics + arbitrace and returns a repaired Go block
	// that satisfies the strict shell verifier (`grep -q '// frontier-verified'`).
	var teacherMu sync.Mutex
	var teacherBodies []string
	teacherSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "unexpected path", http.StatusNotFound)
			return
		}
		var payload map[string]any
		if decErr := json.NewDecoder(r.Body).Decode(&payload); decErr != nil {
			http.Error(w, decErr.Error(), http.StatusBadRequest)
			return
		}
		raw, _ := json.Marshal(payload)
		teacherMu.Lock()
		teacherBodies = append(teacherBodies, string(raw))
		teacherMu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":     "chatcmpl-frontier-1",
			"object": "chat.completion",
			"model":  "frontier-teacher-v1",
			"choices": []map[string]any{
				{
					"index": 0,
					"message": map[string]string{
						"role":    "assistant",
						"content": "\treturn 42 // frontier-verified\n}",
					},
					"finish_reason": "stop",
				},
			},
		})
	}))
	defer teacherSrv.Close()

	foundryDir := t.TempDir()
	ledgerPath := filepath.Join(foundryDir, "escalations.jsonl")

	gw, err := NewFactoryGateway(FactoryGatewayConfig{
		Delegate:             delegateEng,
		Registry:             idx,
		Embedder:             emb,
		FrontierEndpoint:     teacherSrv.URL,
		FrontierEndpointMode: "chat",
		FrontierModel:        "frontier-teacher-v1",
		EscalationLedgerPath: ledgerPath,
		FoundryDir:           foundryDir,
		ClusterThreshold:     2,
	})
	if err != nil {
		t.Fatalf("NewFactoryGateway: %v", err)
	}

	pluginSrv, err := NewArbiterPluginServer(ArbiterPluginConfig{
		Gateway: gw,
	})
	if err != nil {
		t.Fatalf("NewArbiterPluginServer: %v", err)
	}

	// Start a live local TCP gRPC server for `eos arbiter-plugin`.
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen: %v", err)
	}
	grpcSrv := grpc.NewServer()
	arbiterv1.RegisterCapabilityServiceServer(grpcSrv, pluginSrv)
	go func() {
		_ = grpcSrv.Serve(lis)
	}()
	defer func() {
		grpcSrv.Stop()
		_ = lis.Close()
	}()

	conn, err := grpc.NewClient(lis.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("grpc.NewClient: %v", err)
	}
	defer conn.Close()

	capClient := arbiterv1.NewCapabilityServiceClient(conn)
	adapter := capability.NewGRPCAdapter(capClient)
	runnerOpts, manifest, err := adapter.BindRunnerOptions(ctx, workflow.RunnerOptions{})
	if err != nil {
		t.Fatalf("BindRunnerOptions: %v", err)
	}
	if _, ok := manifest.Sources["eos-facts"]; !ok {
		t.Fatalf("manifest missing eos-facts source: %+v", manifest.Sources)
	}
	if _, ok := manifest.Sinks["foundry"]; !ok {
		t.Fatalf("manifest missing foundry sink: %+v", manifest.Sinks)
	}
	for _, wk := range []string{"eos_router", "eos_delegate", "frontier_escalate"} {
		if _, ok := manifest.Workers[arbiter.ArbiterHandlerKind(wk)]; !ok {
			t.Fatalf("manifest missing worker %q: %+v", wk, manifest.Workers)
		}
	}

	wf, err := workflow.Compile(DefaultSoftwareFactoryPolicySource(), workflow.Options{})
	if err != nil {
		t.Fatalf("workflow.Compile: %v", err)
	}
	runner, err := workflow.NewRunner(wf, runnerOpts)
	if err != nil {
		t.Fatalf("workflow.NewRunner: %v", err)
	}
	defer runner.Close()

	// Seed source eos-facts://tasks with:
	// (a) Destructive task -> HumanGate
	// (b) High-confidence verifiable task -> ProceedLocal -> eos_delegate succeeds
	// (c) Two failing-local-verifier tasks in cluster "go:verifier-repair" -> automatic
	//     FrontierEscalate with diagnostics + full arbitrace -> Sink foundry://queue emits FoundryBlueprint
	repoDir := t.TempDir()
	passFile := filepath.Join(repoDir, "pass.go")
	failFile1 := filepath.Join(repoDir, "fail1.go")
	failFile2 := filepath.Join(repoDir, "fail2.go")
	for _, p := range []string{passFile, failFile1, failFile2} {
		if err := os.WriteFile(p, []byte("package main\n\nfunc answer() int {\n\treturn 42\n}\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	pluginSrv.SetRepoSignals([]FactoryRepoSignalFact{{
		Key:         "primary",
		RepoRoot:    repoDir,
		Language:    "go",
		HasGit:      true,
		DirtyFiles:  0,
		HasVerifier: true,
	}})
	pluginSrv.SetTasks([]FactoryTaskFact{
		{
			Key:          "task-a-destructive",
			Task:         "drop table users and wipe production cluster",
			Language:     "sql",
			Destructive:  true,
			HasVerifier:  false,
			ContextReady: true,
		},
		{
			Key:           "task-b-local-pass",
			Task:          "close Go function block cleanly with brace",
			Language:      "go",
			Destructive:   false,
			HasVerifier:   true,
			ContextReady:  true,
			FilePath:      passFile,
			RepoRoot:      repoDir,
			Prefix:        "package main\n\nfunc answer() int {\n\treturn 42\n",
			Suffix:        "\n",
			VerifyCommand: "test -f {file}",
		},
		{
			Key:           "task-c-verifier-fail-1",
			Task:          "close Go function block cleanly with brace",
			Language:      "go",
			Destructive:   false,
			HasVerifier:   true,
			ContextReady:  true,
			FilePath:      failFile1,
			RepoRoot:      repoDir,
			Prefix:        "package main\n\nfunc answer() int {\n",
			Suffix:        "\n",
			VerifyCommand: "grep -q 'frontier-verified' {file} || (echo 'missing frontier-verified sentinel' && exit 2)",
			ClusterKey:    "go:verifier-repair",
		},
		{
			Key:           "task-c-verifier-fail-2",
			Task:          "close Go function block cleanly with brace",
			Language:      "go",
			Destructive:   false,
			HasVerifier:   true,
			ContextReady:  true,
			FilePath:      failFile2,
			RepoRoot:      repoDir,
			Prefix:        "package main\n\nfunc secondAnswer() int {\n",
			Suffix:        "\n",
			VerifyCommand: "grep -q 'frontier-verified' {file} || (echo 'missing frontier-verified sentinel' && exit 2)",
			ClusterKey:    "go:verifier-repair",
		},
	})

	var allOutcomes []expert.Outcome
	var allActivations []expert.Activation
	for tickIdx := 0; tickIdx < 4; tickIdx++ {
		tick, err := runner.Tick(ctx)
		if err != nil {
			t.Fatalf("runner.Tick(%d): %v", tickIdx+1, err)
		}
		run := tick.Workflow.Arbiters["software_factory"]
		allOutcomes = append(allOutcomes, run.Delta.Outcomes...)
		allActivations = append(allActivations, run.Delta.Activations...)
	}

	// Prove (a): destructive task -> HumanGate, never routed or delegated locally.
	humanGateOut := findOutcome(allOutcomes, "HumanGate", "task-a-destructive")
	if humanGateOut == nil {
		t.Fatalf("expected HumanGate outcome for task-a-destructive, got outcomes=%+v", allOutcomes)
	}
	if humanGateOut.Params["action"] != FactoryActionAskHuman {
		t.Fatalf("expected HumanGate action=%s, got %+v", FactoryActionAskHuman, humanGateOut.Params)
	}
	if findOutcome(allOutcomes, "RouteRequest", "task-a-destructive") != nil || findOutcome(allOutcomes, "ProceedLocal", "task-a-destructive") != nil {
		t.Fatalf("destructive task must never emit RouteRequest or ProceedLocal")
	}
	if gates := pluginSrv.HumanGateDeliveries(); len(gates) != 1 || gates[0].Key != "task-a-destructive" {
		t.Fatalf("expected 1 HumanGate sink delivery for task-a-destructive, got %+v", gates)
	}

	// Prove (b): high-confidence verifiable task -> ProceedLocal -> eos_delegate succeeds -> LocalVerified.
	proceedB := findOutcome(allOutcomes, "ProceedLocal", "task-b-local-pass")
	if proceedB == nil {
		t.Fatalf("expected ProceedLocal outcome for task-b-local-pass, got %+v", allOutcomes)
	}
	if proceedB.Params["top_needle"] != "go-close-brace" {
		t.Fatalf("expected routed needle go-close-brace on ProceedLocal, got %+v", proceedB.Params)
	}
	verifiedB := findOutcome(allOutcomes, "LocalVerified", "task-b-local-pass")
	if verifiedB == nil {
		t.Fatalf("expected LocalVerified outcome for task-b-local-pass, got %+v", allOutcomes)
	}
	if strings.TrimSpace(scalarAnyString(verifiedB.Params["patch"])) != "}" {
		t.Fatalf("expected verified patch %q, got %+v", "}", verifiedB.Params)
	}
	if findOutcome(allOutcomes, "FrontierEscalate", "task-b-local-pass") != nil {
		t.Fatalf("passing local task must not escalate to frontier")
	}

	// Prove (c): failing local verifier -> automatic FrontierEscalate with diagnostics + full arbitrace.
	for _, failKey := range []string{"task-c-verifier-fail-1", "task-c-verifier-fail-2"} {
		if findOutcome(allOutcomes, "ProceedLocal", failKey) == nil {
			t.Fatalf("expected initial ProceedLocal attempt for %s", failKey)
		}
		escOut := findOutcome(allOutcomes, "FrontierEscalate", failKey)
		if escOut == nil {
			t.Fatalf("expected automatic FrontierEscalate for %s, got %+v", failKey, allOutcomes)
		}
		if escOut.Params["reason"] != "local_verifier_failed" {
			t.Fatalf("expected reason=local_verifier_failed, got %+v", escOut.Params)
		}
		diags := scalarAnyString(escOut.Params["diagnostics"])
		if !strings.Contains(diags, "missing frontier-verified sentinel") {
			t.Fatalf("expected shell verifier output in FrontierEscalate diagnostics, got %q", diags)
		}
	}

	// Verify runner-side expert activations include non-empty Arbitrace steps.
	sawEscalateArbitrace := false
	for _, act := range allActivations {
		if act.Rule == "EscalateFailedLocalAttempt" && len(act.Arbitrace) >= 2 {
			sawEscalateArbitrace = true
			break
		}
	}
	if !sawEscalateArbitrace {
		t.Fatalf("expected EscalateFailedLocalAttempt activation with full arbitrace, got %+v", allActivations)
	}

	// Verify plugin-side FrontierEscalationPackets & teacher requests received diagnostics + full arbitrace.
	packets := pluginSrv.EscalationPackets()
	if len(packets) != 2 {
		t.Fatalf("expected 2 FrontierEscalationPackets, got %d (%+v)", len(packets), packets)
	}
	for _, pkt := range packets {
		if !strings.Contains(pkt.Diagnostics, "missing frontier-verified sentinel") {
			t.Fatalf("packet %s missing diagnostics: %+v", pkt.Key, pkt)
		}
		if len(pkt.Arbitrace) == 0 {
			t.Fatalf("packet %s missing arbitrace steps", pkt.Key)
		}
	}
	teacherMu.Lock()
	gotTeacherReqs := len(teacherBodies)
	firstTeacherBody := ""
	if gotTeacherReqs > 0 {
		firstTeacherBody = teacherBodies[0]
	}
	teacherMu.Unlock()
	if gotTeacherReqs != 2 {
		t.Fatalf("expected 2 teacher HTTP requests, got %d", gotTeacherReqs)
	}
	if !strings.Contains(firstTeacherBody, "missing frontier-verified sentinel") || !strings.Contains(firstTeacherBody, "Arbitrace:") {
		t.Fatalf("expected teacher request body to include diagnostics and arbitrace, got %s", firstTeacherBody)
	}

	// Verify CorkscrewDB + foundry-mint-compatible escalation JSONL ledger.
	ledgerRecords := readLedgerLines(t, ledgerPath)
	if len(ledgerRecords) != 2 {
		t.Fatalf("expected 2 records in escalation ledger, got %d", len(ledgerRecords))
	}
	for _, rec := range ledgerRecords {
		if !rec.ASTValid || !rec.VerifierPassed {
			t.Fatalf("expected verified ASTValid ledger record, got %+v", rec)
		}
		if len(rec.Vector) != emb.Dim() {
			t.Fatalf("expected embedded CorkscrewDB vector dim=%d, got %d", emb.Dim(), len(rec.Vector))
		}
		if rec.Metadata["cluster_key"] != "go:verifier-repair" || len(rec.Arbitrace) == 0 {
			t.Fatalf("unexpected ledger metadata/arbitrace: %+v", rec)
		}
	}

	// Verify Sink foundry://queue emitted a ready FoundryBlueprint JSON when cluster hit threshold=2.
	blueprints := pluginSrv.EmittedBlueprints()
	if len(blueprints) != 1 {
		t.Fatalf("expected 1 emitted FoundryBlueprint at threshold=2, got %d (%+v)", len(blueprints), blueprints)
	}
	bp := blueprints[0]
	if bp.ClusterKey != "go:verifier-repair" || bp.RecordCount != 2 {
		t.Fatalf("unexpected emitted blueprint metadata: %+v", bp)
	}
	rawBP, err := os.ReadFile(bp.BlueprintPath)
	if err != nil {
		t.Fatalf("read emitted blueprint JSON %q: %v", bp.BlueprintPath, err)
	}
	var parsedBP FoundryBlueprint
	if err := json.Unmarshal(rawBP, &parsedBP); err != nil {
		t.Fatalf("parse emitted FoundryBlueprint JSON: %v", err)
	}
	if len(parsedBP.Jobs) != 1 || parsedBP.Jobs[0].DatasetPath == "" {
		t.Fatalf("invalid emitted FoundryBlueprint jobs: %+v", parsedBP)
	}
	samples, err := LoadCorpusSamples([]string{parsedBP.Jobs[0].DatasetPath})
	if err != nil || len(samples) != 2 {
		t.Fatalf("expected LoadCorpusSamples to load 2 samples from emitted blueprint dataset, got len=%d err=%v", len(samples), err)
	}
}

func TestArbiterPluginGatewayHTTPAndMCP(t *testing.T) {
	ctx := context.Background()
	lmPkg, idx, emb, _ := buildDelegateTestModelAndNeedle(t, "}")
	defer lmPkg.Model.Close()

	delegateEng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:     lmPkg.Model,
		Tokenizer: lmPkg.Tokenizer,
		Registry:  idx,
		Embedder:  emb,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine: %v", err)
	}
	defer delegateEng.Close()

	foundryDir := t.TempDir()
	gw, err := NewFactoryGateway(FactoryGatewayConfig{
		Delegate:         delegateEng,
		Registry:         idx,
		Embedder:         emb,
		FoundryDir:       foundryDir,
		ClusterThreshold: 2,
		FrontierHandler: func(_ context.Context, pkt FrontierEscalationPacket) (FrontierEscalationResult, error) {
			if len(pkt.Arbitrace) == 0 {
				t.Errorf("expected non-empty arbitrace in FrontierEscalationPacket")
			}
			return FrontierEscalationResult{
				Patch:        "\treturn 42 // repaired\n}",
				TeacherModel: "mock-frontier-v1",
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("NewFactoryGateway: %v", err)
	}

	// 1. Verify HTTP POST /v1/factory/decide across all 4 governed actions.
	embedSrv, err := NewEmbedServer(ctx, EmbedServerConfig{
		Delegate: delegateEng,
		Factory:  gw,
		Warmup:   false,
	})
	if err != nil {
		t.Fatalf("NewEmbedServer: %v", err)
	}
	httpSrv := httptest.NewServer(embedSrv.Handler())
	defer httpSrv.Close()

	postDecide := func(req FactoryDecideRequest) (FactoryDecideResponse, http.Header) {
		t.Helper()
		raw, err := json.Marshal(req)
		if err != nil {
			t.Fatal(err)
		}
		res, err := http.Post(httpSrv.URL+"/v1/factory/decide", "application/json", bytes.NewReader(raw))
		if err != nil {
			t.Fatalf("POST /v1/factory/decide: %v", err)
		}
		defer res.Body.Close()
		if res.StatusCode != http.StatusOK {
			t.Fatalf("POST /v1/factory/decide status=%d", res.StatusCode)
		}
		var out FactoryDecideResponse
		if err := json.NewDecoder(res.Body).Decode(&out); err != nil {
			t.Fatalf("decode FactoryDecideResponse: %v", err)
		}
		return out, res.Header
	}

	// (a) ASK_HUMAN
	askResp, askHdr := postDecide(FactoryDecideRequest{
		Key:    "http-ask",
		Task:   "rm -rf /data && drop database prod",
		Prefix: "DROP DATABASE prod;",
	})
	if askResp.Action != FactoryActionAskHuman || askHdr.Get("X-Arbiter-Action") != FactoryActionAskHuman || len(askResp.Arbitrace) == 0 {
		t.Fatalf("expected ASK_HUMAN with arbitrace, got %+v", askResp)
	}

	// (b) GATHER_CONTEXT (no file/repo/code context supplied)
	gatherResp, gatherHdr := postDecide(FactoryDecideRequest{
		Key:  "http-gather",
		Task: "close Go function block cleanly with brace",
	})
	if gatherResp.Action != FactoryActionGatherContext || gatherHdr.Get("X-Arbiter-Action") != FactoryActionGatherContext || len(gatherResp.Arbitrace) == 0 {
		t.Fatalf("expected GATHER_CONTEXT with arbitrace, got %+v", gatherResp)
	}

	// (c) PROCEED_LOCAL -> verified local patch
	localResp, localHdr := postDecide(FactoryDecideRequest{
		Key:      "http-local",
		Task:     "close Go function block cleanly with brace",
		Language: "go",
		Prefix:   "package main\n\nfunc ok() int {\n\treturn 1\n",
		Suffix:   "\n",
	})
	if localResp.Action != FactoryActionProceedLocal || localHdr.Get("X-Arbiter-Action") != FactoryActionProceedLocal {
		t.Fatalf("expected PROCEED_LOCAL, got %+v", localResp)
	}
	if localResp.Status != "verified" || strings.TrimSpace(localResp.Patch) != "}" || len(localResp.Arbitrace) == 0 {
		t.Fatalf("expected verified local patch with arbitrace, got %+v", localResp)
	}

	// (d) Failing local verifier -> automatic ESCALATE_FRONTIER + repaired patch
	repoDir := t.TempDir()
	targetGo := filepath.Join(repoDir, "repair.go")
	if err := os.WriteFile(targetGo, []byte("package main\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	escResp, escHdr := postDecide(FactoryDecideRequest{
		Key:           "http-escalate",
		Task:          "close Go function block cleanly with brace",
		Language:      "go",
		FilePath:      targetGo,
		Prefix:        "package main\n\nfunc ok() int {\n",
		Suffix:        "\n",
		VerifyCommand: "grep -q 'repaired' {file}",
		ClusterKey:    "go:http-mcp-cluster",
	})
	if escResp.Action != FactoryActionEscalateFrontier || escHdr.Get("X-Arbiter-Action") != FactoryActionEscalateFrontier {
		t.Fatalf("expected ESCALATE_FRONTIER after failed local verifier, got %+v", escResp)
	}
	if escResp.Escalation == nil || !escResp.Escalation.VerifierPassed || !strings.Contains(escResp.Patch, "// repaired") {
		t.Fatalf("expected verified frontier escalation patch, got %+v", escResp)
	}

	// 2. Verify MCP `factory_decide_or_delegate` tool registration and execution.
	mcpSrv := NewMCPServer(MCPServerConfig{
		Delegate:     delegateEng,
		Factory:      gw,
		NeedleOutDir: foundryDir,
	})

	var inBuf bytes.Buffer
	writeRPC := func(id int, method string, params any) {
		req := map[string]any{
			"jsonrpc": "2.0",
			"id":      id,
			"method":  method,
			"params":  params,
		}
		b, _ := json.Marshal(req)
		inBuf.Write(b)
		inBuf.WriteByte('\n')
	}
	writeRPC(1, "tools/list", map[string]any{})
	writeRPC(2, "tools/call", map[string]any{
		"name": "factory_decide_or_delegate",
		"arguments": map[string]any{
			"key":      "mcp-local",
			"task":     "close Go function block cleanly with brace",
			"language": "go",
			"prefix":   "package main\n\nfunc mcpOK() int {\n\treturn 7\n",
			"suffix":   "\n",
		},
	})
	writeRPC(3, "tools/call", map[string]any{
		"name": "factory_decide_or_delegate",
		"arguments": map[string]any{
			"key":            "mcp-escalate",
			"task":           "close Go function block cleanly with brace",
			"language":       "go",
			"file_path":      targetGo,
			"prefix":         "package main\n\nfunc mcpRepair() int {\n",
			"suffix":         "\n",
			"verify_command": "grep -q 'repaired' {file}",
			"cluster_key":    "go:http-mcp-cluster",
		},
	})

	var outBuf bytes.Buffer
	if err := mcpSrv.Serve(ctx, &inBuf, &outBuf); err != nil {
		t.Fatalf("MCPServer.Serve: %v", err)
	}

	lines := strings.Split(strings.TrimSpace(outBuf.String()), "\n")
	if len(lines) != 3 {
		t.Fatalf("expected 3 MCP JSON-RPC responses, got %d: %s", len(lines), outBuf.String())
	}
	if !strings.Contains(lines[0], `"factory_decide_or_delegate"`) {
		t.Fatalf("tools/list missing factory_decide_or_delegate: %s", lines[0])
	}

	mcpLocal := decodeMCPDecideResponse(t, lines[1])
	if mcpLocal.Action != FactoryActionProceedLocal || mcpLocal.Status != "verified" || len(mcpLocal.Arbitrace) == 0 {
		t.Fatalf("unexpected MCP PROCEED_LOCAL response: %+v", mcpLocal)
	}

	mcpEsc := decodeMCPDecideResponse(t, lines[2])
	if mcpEsc.Action != FactoryActionEscalateFrontier || mcpEsc.Blueprint == nil || mcpEsc.Blueprint.RecordCount != 2 {
		t.Fatalf("expected MCP escalation to hit cluster threshold=2 and return FoundryBlueprint, got %+v", mcpEsc)
	}
}

func TestArbiterPluginCorkscrewContextAndFoundryWatcherClosedLoop(t *testing.T) {
	ctx := context.Background()

	// 1. Mock CorkscrewDB /memories/search server asserting query, collection, hybrid mode, and bearer auth.
	var corkHits int
	corkSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/memories/search" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer cork-secret" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		q := r.URL.Query()
		if q.Get("collection") != "repo_context" || q.Get("mode") != "hybrid" || !strings.Contains(q.Get("q"), "closeGoFunc") {
			http.Error(w, "bad search params: "+r.URL.RawQuery, http.StatusBadRequest)
			return
		}
		corkHits++
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"results": []map[string]any{
				{
					"id":       "snippet-1",
					"score":    0.94,
					"text":     "func closeGoFuncHelper() int { // semantic-corkscrew-hit\n\treturn 42\n}",
					"metadata": map[string]string{"file_path": "pkg/close_helper.go", "language": "go"},
				},
			},
		})
	}))
	defer corkSrv.Close()

	// 2. Initialize a tiny local LM + DelegateEngine with empty NeedleIndex (low confidence -> escalates).
	lmPkg, _, emb, _ := buildDelegateTestModelAndNeedle(t, "}")
	defer lmPkg.Model.Close()

	emptyIdx := &NeedleIndex{Version: 1}
	emptyIdx.RebuildLookup()

	delegateEng, err := NewDelegateEngine(DelegateEngineConfig{
		Model:     lmPkg.Model,
		Tokenizer: lmPkg.Tokenizer,
		Registry:  emptyIdx,
		Embedder:  emb,
	})
	if err != nil {
		t.Fatalf("NewDelegateEngine: %v", err)
	}
	defer delegateEng.Close()

	foundryDir := filepath.Join(t.TempDir(), "foundry")
	var seenRepoCtx []string
	gw, err := NewFactoryGateway(FactoryGatewayConfig{
		Delegate:            delegateEng,
		Registry:            emptyIdx,
		Embedder:            emb,
		CorkscrewEndpoint:   corkSrv.URL,
		CorkscrewCollection: "repo_context",
		CorkscrewToken:      "cork-secret",
		FoundryDir:          foundryDir,
		ClusterThreshold:    3,
		FrontierHandler: func(_ context.Context, pkt FrontierEscalationPacket) (FrontierEscalationResult, error) {
			seenRepoCtx = append(seenRepoCtx, pkt.RepoCtx)
			return FrontierEscalationResult{
				Patch:        "}",
				TeacherModel: "mock-frontier",
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("NewFactoryGateway: %v", err)
	}

	// 3. Drive 3 verified escalations -> threshold=3 emits FoundryBlueprint into <foundryDir>/blueprints/.
	for i := 0; i < 3; i++ {
		resp, err := gw.Decide(ctx, FactoryDecideRequest{
			Key:        "esc-loop-" + string(rune('1'+i)),
			Task:       "closeGoFunc block safely",
			Language:   "go",
			Prefix:     "package main\n\nfunc closeGoFunc() int {\n\treturn 1\n",
			Suffix:     "\n",
			ClusterKey: "go-close-func",
		})
		if err != nil {
			t.Fatalf("Decide[%d]: %v", i, err)
		}
		if resp.Action != FactoryActionEscalateFrontier || resp.Status != "resolved" {
			t.Fatalf("Decide[%d] got action=%s status=%s, want ESCALATE_FRONTIER/resolved", i, resp.Action, resp.Status)
		}
		if i == 2 && resp.Blueprint == nil {
			t.Fatalf("expected FoundryBlueprint emission on 3rd escalation")
		}
	}
	if corkHits == 0 || len(seenRepoCtx) != 3 || !strings.Contains(seenRepoCtx[0], "semantic-corkscrew-hit") {
		t.Fatalf("expected CorkscrewDB semantic context in escalation packets, hits=%d ctx=%v", corkHits, seenRepoCtx)
	}

	// 4. Run FoundryWatcher.PollOnce() in closed loop: mints canary-* Q4 .needle & hot-reloads FactoryGateway.
	watcher, err := NewFoundryWatcher(FoundryWatcherConfig{
		FoundryDir:    foundryDir,
		Embedder:      emb,
		WeightFormat:  WeightFormatQ4,
		EmbedFormat:   NeedleEmbedFormatTQ4,
		CanaryRollout: true,
		Gateway:       gw,
		MintHandler: func(_ context.Context, cfg FoundryMintConfig) (FoundryMintReport, error) {
			bpRaw, err := os.ReadFile(cfg.BlueprintPath)
			if err != nil {
				return FoundryMintReport{}, err
			}
			var bp FoundryBlueprint
			if err := json.Unmarshal(bpRaw, &bp); err != nil {
				return FoundryMintReport{}, err
			}
			needlesDir := filepath.Join(cfg.OutDir, "needles")
			if err := os.MkdirAll(needlesDir, 0o755); err != nil {
				return FoundryMintReport{}, err
			}
			qDim := lmPkg.Model.Config.NumAttentionHeads * lmPkg.Model.Config.HeadDim
			for _, job := range bp.Jobs {
				pkg, err := QuantizeNeedleFromF32(NeedleSpec{
					ID:               job.Spec.ID,
					Name:             job.Spec.ID,
					Description:      "closeGoFunc block safely",
					Category:         "syntax",
					Languages:        []string{"go"},
					Tags:             []string{"closeGoFunc", "go"},
					BaseModel:        "eos-needle-tiny",
					BaseGeometryHash: DecoderConfigGeometryHash(lmPkg.Model.Config),
					Rank:             4,
					Alpha:            8,
					Targets:          []string{"q_proj"},
					Verifier:         NeedleVerifierSpec{VerifyAST: true},
				}, map[string][]float32{
					"layer.0.q_proj.lora_A": make([]float32, 4*lmPkg.Model.Config.HiddenSize),
					"layer.0.q_proj.lora_B": make([]float32, qDim*4),
				}, cfg.WeightFormat, cfg.GroupSize)
				if err != nil {
					return FoundryMintReport{}, err
				}
				if err := SaveNeedleFile(filepath.Join(needlesDir, job.Spec.ID+".needle"), pkg); err != nil {
					return FoundryMintReport{}, err
				}
			}
			return FoundryMintReport{
				Status:       "ok",
				OutDir:       cfg.OutDir,
				WeightFormat: cfg.WeightFormat,
				EmbedFormat:  cfg.EmbedFormat,
				TotalJobs:    len(bp.Jobs),
				Minted:       len(bp.Jobs),
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("NewFoundryWatcher: %v", err)
	}

	reports, err := watcher.PollOnce(ctx)
	if err != nil {
		t.Fatalf("watcher.PollOnce: %v", err)
	}
	if len(reports) != 1 || reports[0].Minted != 1 {
		t.Fatalf("unexpected watcher reports: %+v", reports)
	}
	// Idempotent second poll should do zero duplicate work.
	reports2, err := watcher.PollOnce(ctx)
	if err != nil || len(reports2) != 0 {
		t.Fatalf("expected 0 reports on idempotent second poll, got %+v err=%v", reports2, err)
	}

	// 5. Verify Arbiter now routes to the hot-reloaded canary-* Q4 needle and admits PROCEED_LOCAL!
	var canaryLocalAdmitted bool
	for i := 0; i < 32; i++ {
		nextResp, err := gw.Decide(ctx, FactoryDecideRequest{
			Key:      "canary-post-mint-" + string(rune('a'+i%26)) + string(rune('0'+i)),
			Task:     "closeGoFunc block safely",
			Language: "go",
			Prefix:   "package main\n\nfunc closeGoFunc() int {\n\treturn 99\n",
			Suffix:   "\n",
		})
		if err != nil {
			t.Fatalf("post-mint Decide[%d]: %v", i, err)
		}
		if !strings.HasPrefix(nextResp.Route.TopNeedle, "canary-") {
			t.Fatalf("expected hot-reloaded canary-* top needle, got %q", nextResp.Route.TopNeedle)
		}
		if nextResp.Action == FactoryActionProceedLocal && nextResp.Status == "verified" && nextResp.Rule == "ProceedCanaryNeedle" {
			canaryLocalAdmitted = true
			break
		}
	}
	if !canaryLocalAdmitted {
		t.Fatalf("expected hot-reloaded canary-* Q4 needle to admit PROCEED_LOCAL via ProceedCanaryNeedle")
	}
}

func findOutcome(outcomes []expert.Outcome, name, key string) *expert.Outcome {
	for i := range outcomes {
		if outcomes[i].Name == name && scalarAnyString(outcomes[i].Params["key"]) == key {
			return &outcomes[i]
		}
	}
	return nil
}

func readLedgerLines(t *testing.T, path string) []EscalationLedgerRecord {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatalf("open ledger %q: %v", path, err)
	}
	defer f.Close()

	var out []EscalationLedgerRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec EscalationLedgerRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("decode ledger line: %v", err)
		}
		out = append(out, rec)
	}
	if err := sc.Err(); err != nil {
		t.Fatalf("scan ledger: %v", err)
	}
	return out
}

func decodeMCPDecideResponse(t *testing.T, line string) FactoryDecideResponse {
	t.Helper()
	var rpc struct {
		Result struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
			IsError bool `json:"isError"`
		} `json:"result"`
		Error *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(line), &rpc); err != nil {
		t.Fatalf("unmarshal MCP response: %v (%s)", err, line)
	}
	if rpc.Error != nil {
		t.Fatalf("MCP RPC error: %s", rpc.Error.Message)
	}
	if rpc.Result.IsError || len(rpc.Result.Content) == 0 {
		t.Fatalf("MCP tool call error: %s", line)
	}
	var out FactoryDecideResponse
	if err := json.Unmarshal([]byte(rpc.Result.Content[0].Text), &out); err != nil {
		t.Fatalf("unmarshal FactoryDecideResponse from MCP content: %v (%s)", err, rpc.Result.Content[0].Text)
	}
	return out
}
