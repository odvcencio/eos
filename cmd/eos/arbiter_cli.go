package main

import (
	"context"
	"flag"
	"fmt"
	"net"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"google.golang.org/grpc"
	arbiterv1 "m31labs.dev/arbiter/api/arbiter/v1"
	eosruntime "m31labs.dev/eos/runtime"
)

func runArbiterPlugin(args []string) error {
	fs := flag.NewFlagSet("arbiter-plugin", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)

	listenAddr := fs.String("listen", ":9090", "TCP gRPC listen address (empty to disable TCP when --unix is set)")
	unixSock := fs.String("unix", "", "optional Unix domain socket path")
	modelRef := fs.String("model", "", "optional sealed .mll causal LM path or alias for eos_delegate")
	modelsDir := fs.String("models-dir", "", "local models directory override")
	indexPath := fs.String("index", "", "optional .eosi needle index path")
	needleIndexAlias := fs.String("needle-index", "", "alias for --index")
	embedderRef := fs.String("embedder", "", "optional embedder alias or .mll path for eos_router")
	policyPath := fs.String("policy", "", "optional .arb software factory policy override")
	factsPath := fs.String("facts", "", "optional JSONL file backing eos-facts://")
	repoRoot := fs.String("repo-root", "", "optional repository root for RepoSignal and repo context")
	frontierEndpoint := fs.String("frontier-endpoint", "", "optional OpenAI-compatible teacher endpoint URL")
	frontierEndpointMode := fs.String("frontier-endpoint-mode", "auto", "teacher endpoint mode: auto, chat, or completions")
	frontierAPIKey := fs.String("frontier-api-key", "", "optional teacher API key (defaults to EOS_TEACHER_API_KEY / OPENAI_API_KEY)")
	frontierModel := fs.String("frontier-model", "", "optional teacher model identifier")
	foundryDir := fs.String("foundry-dir", ".eos-foundry", "output directory for Foundry cluster datasets and blueprints")
	ledgerPath := fs.String("ledger", "", "escalation JSONL ledger path (defaults to <foundry-dir>/escalations.jsonl)")
	clusterThreshold := fs.Int("cluster-threshold", 3, "verified escalations per cluster required to emit a FoundryBlueprint")
	corkscrewEndpoint := fs.String("corkscrew-endpoint", "", "optional CorkscrewDB HTTP endpoint for semantic <|repo_ctx|> retrieval")
	corkscrewCollection := fs.String("corkscrew-collection", "repo_context", "CorkscrewDB collection name for semantic repo context")
	corkscrewToken := fs.String("corkscrew-token", "", "optional bearer token for CorkscrewDB HTTP retrieval")
	autoMint := fs.Bool("auto-mint", false, "automatically mint canary Q4 needles and hot-reload NeedleIndex when FoundryBlueprints are emitted")
	autoMintInterval := fs.Duration("auto-mint-interval", 2*time.Second, "poll interval for --auto-mint")
	maxCacheNeedles := fs.Int("max-cache-needles", 64, "LRU cache capacity for loaded needles")
	hostOnly := fs.Bool("host-only", false, "force CPU host execution")
	printCaps := fs.Bool("print-capabilities", false, "print CapabilityService manifest as JSON and exit")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: eos arbiter-plugin [--listen :9090] [--unix /tmp/eos-arbiter.sock] [--model <base.mll>] [--index <needle.idx>] [--embedder <embed.mll>] [--policy <software_factory.arb>] [--facts <tasks.jsonl>] [--frontier-endpoint <url>] [--foundry-dir .eos-foundry] [--cluster-threshold 3]")
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	idxFile := strings.TrimSpace(*indexPath)
	if idxFile == "" {
		idxFile = strings.TrimSpace(*needleIndexAlias)
	}
	var idx *eosruntime.NeedleIndex
	if idxFile != "" {
		var err error
		idx, err = eosruntime.LoadNeedleIndex(idxFile)
		if err != nil {
			return fmt.Errorf("load needle index %q: %w", idxFile, err)
		}
	}

	emb, err := openOptionalCLIEmbedder(ctx, *embedderRef, *modelsDir, *hostOnly)
	if err != nil {
		return err
	}
	if emb != nil {
		defer emb.Close()
	}

	var resolvedLM string
	var lmPkg *eosruntime.PretrainedLMPackage
	var delegateEng *eosruntime.DelegateEngine
	if strings.TrimSpace(*modelRef) != "" {
		var lmErr error
		resolvedLM, lmErr = eosruntime.ResolveModelPath(*modelRef, *modelsDir)
		if lmErr != nil {
			return lmErr
		}
		lmPkg, err = eosruntime.LoadPretrainedLMPackage(resolvedLM)
		if err != nil {
			return err
		}
		defer lmPkg.Model.Close()

		delegateEng, err = eosruntime.NewDelegateEngine(eosruntime.DelegateEngineConfig{
			Model:           lmPkg.Model,
			Tokenizer:       lmPkg.Tokenizer,
			Registry:        idx,
			Embedder:        emb,
			BaseModelPath:   resolvedLM,
			MaxCacheNeedles: *maxCacheNeedles,
			UseCUDA:         !*hostOnly,
		})
		if err != nil {
			return err
		}
		defer delegateEng.Close()
	}

	gw, err := eosruntime.NewFactoryGateway(eosruntime.FactoryGatewayConfig{
		PolicyPath:           strings.TrimSpace(*policyPath),
		Delegate:             delegateEng,
		Registry:             idx,
		Embedder:             emb,
		CorkscrewEndpoint:    strings.TrimSpace(*corkscrewEndpoint),
		CorkscrewCollection:  strings.TrimSpace(*corkscrewCollection),
		CorkscrewToken:       strings.TrimSpace(*corkscrewToken),
		FrontierEndpoint:     strings.TrimSpace(*frontierEndpoint),
		FrontierEndpointMode: strings.TrimSpace(*frontierEndpointMode),
		FrontierAPIKey:       strings.TrimSpace(*frontierAPIKey),
		FrontierModel:        strings.TrimSpace(*frontierModel),
		EscalationLedgerPath: strings.TrimSpace(*ledgerPath),
		FoundryDir:           strings.TrimSpace(*foundryDir),
		ClusterThreshold:     *clusterThreshold,
	})
	if err != nil {
		return err
	}

	if *autoMint {
		if resolvedLM == "" {
			return fmt.Errorf("--auto-mint requires --model so newly emitted FoundryBlueprints can be distilled/minted into Q4 needles")
		}
		var seedDirs []string
		if idxFile != "" {
			seedDirs = append(seedDirs, filepath.Dir(idxFile))
		}
		watcher, wErr := eosruntime.NewFoundryWatcher(eosruntime.FoundryWatcherConfig{
			FoundryDir:     strings.TrimSpace(*foundryDir),
			IndexOutPath:   idxFile,
			SeedNeedleDirs: seedDirs,
			BaseModelPath:  resolvedLM,
			Embedder:       emb,
			WeightFormat:   eosruntime.WeightFormatQ4,
			EmbedFormat:    eosruntime.NeedleEmbedFormatTQMRL,
			CanaryRollout:  true,
			PollInterval:   *autoMintInterval,
			Gateway:        gw,
		})
		if wErr != nil {
			return wErr
		}
		go func() {
			_ = watcher.Run(ctx)
		}()
	}

	pluginSrv, err := eosruntime.NewArbiterPluginServer(eosruntime.ArbiterPluginConfig{
		Gateway:   gw,
		FactsPath: strings.TrimSpace(*factsPath),
		RepoRoot:  strings.TrimSpace(*repoRoot),
	})
	if err != nil {
		return err
	}

	if *printCaps {
		caps, err := pluginSrv.GetCapabilities(ctx, &arbiterv1.GetCapabilitiesRequest{})
		if err != nil {
			return err
		}
		return writeJSON(os.Stdout, caps)
	}

	if strings.TrimSpace(*listenAddr) == "" && strings.TrimSpace(*unixSock) == "" {
		return fmt.Errorf("at least one of --listen or --unix must be non-empty")
	}

	grpcSrv := grpc.NewServer()
	arbiterv1.RegisterCapabilityServiceServer(grpcSrv, pluginSrv)

	var listeners []net.Listener
	if addr := strings.TrimSpace(*listenAddr); addr != "" {
		ln, err := net.Listen("tcp", addr)
		if err != nil {
			return fmt.Errorf("listen tcp %s: %w", addr, err)
		}
		listeners = append(listeners, ln)
		fmt.Fprintf(os.Stderr, "eos arbiter-plugin gRPC listening on %s\n", ln.Addr().String())
	}
	if sock := strings.TrimSpace(*unixSock); sock != "" {
		_ = os.Remove(sock)
		ln, err := net.Listen("unix", sock)
		if err != nil {
			for _, l := range listeners {
				_ = l.Close()
			}
			return fmt.Errorf("listen unix %s: %w", sock, err)
		}
		defer os.Remove(sock)
		listeners = append(listeners, ln)
		fmt.Fprintf(os.Stderr, "eos arbiter-plugin unix listening on %s\n", sock)
	}

	errCh := make(chan error, len(listeners))
	for _, ln := range listeners {
		l := ln
		go func() {
			errCh <- grpcSrv.Serve(l)
		}()
	}

	select {
	case <-ctx.Done():
		grpcSrv.GracefulStop()
		return nil
	case serveErr := <-errCh:
		grpcSrv.Stop()
		return serveErr
	}
}
