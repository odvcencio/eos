package cuda

import (
	"context"
	"testing"

	"m31labs.dev/eos/compiler"
	eosruntime "m31labs.dev/eos/runtime"
	"m31labs.dev/eos/runtime/backend"
)

func TestLoadWithCacheKeyReusesCompiledLoad(t *testing.T) {
	bundle, err := compiler.Build(nil, compiler.Options{ModuleName: "tiny_embed", Preset: compiler.PresetTinyEmbed})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	b := New()
	load := func() (*executor, error) {
		exec, err := b.LoadWithCacheKey(context.Background(), bundle.Artifact, map[string]backend.WeightBinding{
			"token_embedding": {Name: "token_embedding", Data: backend.NewTensorF16([]int{3, 2}, []float32{
				1, 0,
				0, 1,
				1, 1,
			})},
			"projection": {Name: "projection", Data: backend.NewTensorF16([]int{2, 2}, []float32{
				1, 0,
				0, 1,
			})},
		}, "tiny-embed-cache")
		if err != nil {
			return nil, err
		}
		out, ok := exec.(*executor)
		if !ok {
			t.Fatalf("executor type = %T, want *executor", exec)
		}
		return out, nil
	}

	first, err := load()
	if err != nil {
		t.Fatalf("first load: %v", err)
	}
	second, err := load()
	if err != nil {
		t.Fatalf("second load: %v", err)
	}

	if len(b.loadCache) != 1 {
		t.Fatalf("load cache size = %d, want 1", len(b.loadCache))
	}
	if b.cacheMisses != 1 {
		t.Fatalf("cache misses = %d, want 1", b.cacheMisses)
	}
	if b.cacheHits != 1 {
		t.Fatalf("cache hits = %d, want 1", b.cacheHits)
	}
	if first.device != second.device {
		t.Fatalf("expected cached device runtime reuse, first=%p second=%p", first.device, second.device)
	}
}

func TestRuntimeLoadUsesPackageManifestCacheKey(t *testing.T) {
	bundle, err := compiler.Build(nil, compiler.Options{ModuleName: "tiny_embed", Preset: compiler.PresetTinyEmbed})
	if err != nil {
		t.Fatalf("build: %v", err)
	}

	manifest := eosruntime.PackageManifest{
		Version:         eosruntime.PackageManifestVersion,
		Kind:            eosruntime.PackageEmbedding,
		ModuleName:      bundle.Artifact.Name,
		ArtifactVersion: bundle.Artifact.Version,
		Files: []eosruntime.PackageManifestFile{
			{Role: "artifact", Path: "tiny_embed.mll", SHA256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", Bytes: 1},
		},
	}

	b := New()
	rt := eosruntime.New(b)
	loadOnce := func() error {
		_, err := rt.Load(
			context.Background(),
			bundle.Artifact,
			eosruntime.WithPackageManifest(manifest),
			eosruntime.WithWeight("token_embedding", backend.NewTensorF16([]int{3, 2}, []float32{
				1, 0,
				0, 1,
				1, 1,
			})),
			eosruntime.WithWeight("projection", backend.NewTensorF16([]int{2, 2}, []float32{
				1, 0,
				0, 1,
			})),
		)
		return err
	}

	if err := loadOnce(); err != nil {
		t.Fatalf("first runtime load: %v", err)
	}
	if err := loadOnce(); err != nil {
		t.Fatalf("second runtime load: %v", err)
	}
	if b.cacheMisses != 1 {
		t.Fatalf("cache misses = %d, want 1", b.cacheMisses)
	}
	if b.cacheHits != 1 {
		t.Fatalf("cache hits = %d, want 1", b.cacheHits)
	}
}

func TestLoadWithCacheKeySeparatesDifferentModules(t *testing.T) {
	firstBundle, err := compiler.Build(nil, compiler.Options{ModuleName: "tiny_embed", Preset: compiler.PresetTinyEmbed})
	if err != nil {
		t.Fatalf("build first: %v", err)
	}
	secondBundle, err := compiler.Build(nil, compiler.Options{ModuleName: "tiny_embed_v2", Preset: compiler.PresetTinyEmbed})
	if err != nil {
		t.Fatalf("build second: %v", err)
	}
	weights := map[string]backend.WeightBinding{
		"token_embedding": {Name: "token_embedding", Data: backend.NewTensorF16([]int{3, 2}, []float32{1, 0, 0, 1, 1, 1})},
		"projection":      {Name: "projection", Data: backend.NewTensorF16([]int{2, 2}, []float32{1, 0, 0, 1})},
	}
	b := New()
	if _, err := b.LoadWithCacheKey(context.Background(), firstBundle.Artifact, weights, "shared-manifest-key"); err != nil {
		t.Fatalf("first load: %v", err)
	}
	if _, err := b.LoadWithCacheKey(context.Background(), secondBundle.Artifact, weights, "shared-manifest-key"); err != nil {
		t.Fatalf("second load: %v", err)
	}
	if len(b.loadCache) != 2 || b.cacheMisses != 2 || b.cacheHits != 0 {
		t.Fatalf("cache state len=%d misses=%d hits=%d, want 2/2/0", len(b.loadCache), b.cacheMisses, b.cacheHits)
	}
}
