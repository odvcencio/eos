package webgpu

import (
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestSelectWGSLTier(t *testing.T) {
	cases := []struct {
		name string
		caps AdapterCapabilities
		want WGSLTier
		str  string
		sub  bool
		f16  bool
		dir  string
	}{
		{
			name: "baseline_none",
			caps: AdapterCapabilities{},
			want: WGSLTierBaseline,
			str:  "baseline",
			sub:  false,
			f16:  false,
			dir:  "",
		},
		{
			name: "f16_only_falls_back_to_baseline_tier",
			caps: AdapterCapabilities{ShaderF16: true},
			want: WGSLTierBaseline,
			str:  "baseline",
			sub:  false,
			f16:  false,
			dir:  "",
		},
		{
			name: "subgroups_only",
			caps: AdapterCapabilities{Subgroups: true},
			want: WGSLTierSubgroups,
			str:  "subgroups",
			sub:  true,
			f16:  false,
			dir:  "enable subgroups;\n",
		},
		{
			name: "f16_and_subgroups",
			caps: AdapterCapabilities{Subgroups: true, ShaderF16: true},
			want: WGSLTierF16Subgroups,
			str:  "f16_subgroups",
			sub:  true,
			f16:  true,
			dir:  "enable f16;\nenable subgroups;\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := SelectWGSLTier(tc.caps)
			if got != tc.want {
				t.Fatalf("SelectWGSLTier(%+v) = %v, want %v", tc.caps, got, tc.want)
			}
			if got.String() != tc.str {
				t.Fatalf("String() = %q, want %q", got.String(), tc.str)
			}
			if got.RequiresSubgroups() != tc.sub {
				t.Fatalf("RequiresSubgroups() = %v, want %v", got.RequiresSubgroups(), tc.sub)
			}
			if got.RequiresF16() != tc.f16 {
				t.Fatalf("RequiresF16() = %v, want %v", got.RequiresF16(), tc.f16)
			}
			if got.EnableDirectives() != tc.dir {
				t.Fatalf("EnableDirectives() = %q, want %q", got.EnableDirectives(), tc.dir)
			}
		})
	}
}

func TestFastWGSLNagaValidationAndParity(t *testing.T) {
	naga := "/home/draco/.cargo/bin/naga"
	if _, err := os.Stat(naga); err != nil {
		if p, lookErr := exec.LookPath("naga"); lookErr == nil {
			naga = p
		} else {
			t.Skip("naga not installed")
		}
	}
	verOut, err := exec.Command(naga, "--version").CombinedOutput()
	if err != nil {
		t.Fatalf("naga --version: %v", err)
	}
	nagaVersion := strings.TrimSpace(string(verOut))
	t.Logf("using naga version %s", nagaVersion)

	tmpDir := t.TempDir()
	validateWGSL := func(t *testing.T, name, src, caps string, stripEnableSubgroups bool) {
		t.Helper()
		checkSrc := src
		if stripEnableSubgroups {
			// naga 29.0.3 validates subgroupAdd/subgroupMax/@builtin(subgroup_*)
			// under --capabilities subgroup, but rejects the literal
			// `enable subgroups;` directive (gfx-rs/wgpu#5555). We assert the
			// raw emitted WGSL includes `enable subgroups;` per W3C WGSL spec.
			if !strings.Contains(src, "enable subgroups;") {
				t.Fatalf("%s missing W3C WGSL directive `enable subgroups;`", name)
			}
			checkSrc = strings.Replace(checkSrc, "enable subgroups;\n", "", 1)
		}
		p := filepath.Join(tmpDir, name+".wgsl")
		if err := os.WriteFile(p, []byte(checkSrc), 0o644); err != nil {
			t.Fatal(err)
		}
		out, err := exec.Command(naga, "--capabilities", caps, "--compact", p).CombinedOutput()
		if err != nil {
			t.Fatalf("naga (%s, caps=%s) failed: %v\n%s", name, caps, err, out)
		}
	}

	// 1. RecurrentMoE: baseline (25) + subgroups (25) + f16_subgroups (25) = 75 shaders.
	rmBase := RecurrentMoEWGSLKernels()
	rmSG := RecurrentMoEFastSubgroupWGSLKernels()
	rmF16 := RecurrentMoEFastF16SubgroupWGSLKernels()
	if len(rmBase) != 25 || len(rmSG) != 25 || len(rmF16) != 25 {
		t.Fatalf("recurrent moe counts base=%d sg=%d f16=%d, want 25 each", len(rmBase), len(rmSG), len(rmF16))
	}
	if len(RecurrentMoEWGSLKernelsForTier(WGSLTierBaseline)) != 25 ||
		len(RecurrentMoEWGSLKernelsForTier(WGSLTierSubgroups)) != 25 ||
		len(RecurrentMoEWGSLKernelsForTier(WGSLTierF16Subgroups)) != 25 {
		t.Fatal("RecurrentMoEWGSLKernelsForTier count mismatch")
	}

	countDynamicBarriers := func(src string) int {
		// Each `for (var ... = 64u; ... > 0u; ... >> 1u)` executes 7 iterations
		// (64, 32, 16, 8, 4, 2, 1), so count 6 extra barriers per loop header.
		loops := strings.Count(src, "= 64u;")
		return strings.Count(src, "workgroupBarrier()") + loops*6
	}

	rmBaseBarriers, rmSGBarriers := 0, 0
	rmBaseDyn, rmSGDyn := 0, 0
	for i := range rmBase {
		b, sg, f16 := rmBase[i], rmSG[i], rmF16[i]
		if b.Stage != sg.Stage || b.Entry != sg.Entry || b.WorkgroupSize != sg.WorkgroupSize || len(b.Bindings) != len(sg.Bindings) {
			t.Fatalf("recurrent moe sg[%d] metadata mismatch vs baseline", i)
		}
		if b.Stage != f16.Stage || b.Entry != f16.Entry || b.WorkgroupSize != f16.WorkgroupSize || len(b.Bindings) != len(f16.Bindings) {
			t.Fatalf("recurrent moe f16[%d] metadata mismatch vs baseline", i)
		}
		for bi := range b.Bindings {
			if b.Bindings[bi] != sg.Bindings[bi] || b.Bindings[bi] != f16.Bindings[bi] {
				t.Fatalf("recurrent moe %s binding[%d] mismatch", b.Stage, bi)
			}
		}
		if !strings.Contains(f16.Source, "enable f16;") {
			t.Fatalf("recurrent moe f16 %s missing `enable f16;`", f16.Stage)
		}
		rmBaseBarriers += strings.Count(b.Source, "workgroupBarrier()")
		rmSGBarriers += strings.Count(sg.Source, "workgroupBarrier()")
		rmBaseDyn += countDynamicBarriers(b.Source)
		rmSGDyn += countDynamicBarriers(sg.Source)

		validateWGSL(t, "rm_base_"+b.Stage, b.Source, "none", false)
		validateWGSL(t, "rm_sg_"+sg.Stage, sg.Source, "subgroup", true)
		validateWGSL(t, "rm_f16_"+f16.Stage, f16.Source, "shader_float16,subgroup", true)
	}
	if rmSGBarriers >= rmBaseBarriers || rmSGDyn >= rmBaseDyn {
		t.Fatalf("expected recurrent moe subgroup tier to reduce barriers: static %d->%d dyn %d->%d", rmBaseBarriers, rmSGBarriers, rmBaseDyn, rmSGDyn)
	}
	t.Logf("RecurrentMoE workgroupBarrier() count: static %d -> %d (-%d), dynamic per-reduction %d -> %d (-%d)", rmBaseBarriers, rmSGBarriers, rmBaseBarriers-rmSGBarriers, rmBaseDyn, rmSGDyn, rmBaseDyn-rmSGDyn)

	// 2. LoopedMoE: baseline (8) + subgroups (8) + f16_subgroups (8) = 24 shaders.
	lmBase := LoopedMoEWGSLShaders()
	lmSG := LoopedMoEFastSubgroupWGSLShaders()
	lmF16 := LoopedMoEFastF16SubgroupWGSLShaders()
	if len(lmBase) != 8 || len(lmSG) != 8 || len(lmF16) != 8 {
		t.Fatalf("looped moe counts base=%d sg=%d f16=%d, want 8 each", len(lmBase), len(lmSG), len(lmF16))
	}
	lmBaseBarriers, lmSGBarriers := 0, 0
	lmBaseDyn, lmSGDyn := 0, 0
	for i := range lmBase {
		b, sg, f16 := lmBase[i], lmSG[i], lmF16[i]
		if b.Stage != sg.Stage || b.Entry != sg.Entry || b.WorkgroupSize != sg.WorkgroupSize || len(b.Bindings) != len(sg.Bindings) {
			t.Fatalf("looped moe sg[%d] metadata mismatch vs baseline", i)
		}
		if b.Stage != f16.Stage || b.Entry != f16.Entry || b.WorkgroupSize != f16.WorkgroupSize || len(b.Bindings) != len(f16.Bindings) {
			t.Fatalf("looped moe f16[%d] metadata mismatch vs baseline", i)
		}
		for bi := range b.Bindings {
			if b.Bindings[bi] != sg.Bindings[bi] || b.Bindings[bi] != f16.Bindings[bi] {
				t.Fatalf("looped moe %s binding[%d] mismatch", b.Stage, bi)
			}
		}
		if !strings.Contains(f16.Source, "enable f16;") {
			t.Fatalf("looped moe f16 %s missing `enable f16;`", f16.Stage)
		}
		lmBaseBarriers += strings.Count(b.Source, "workgroupBarrier()")
		lmSGBarriers += strings.Count(sg.Source, "workgroupBarrier()")
		lmBaseDyn += countDynamicBarriers(b.Source)
		lmSGDyn += countDynamicBarriers(sg.Source)

		validateWGSL(t, "lm_base_"+b.Stage, b.Source, "none", false)
		validateWGSL(t, "lm_sg_"+sg.Stage, sg.Source, "subgroup", true)
		validateWGSL(t, "lm_f16_"+f16.Stage, f16.Source, "shader_float16,subgroup", true)
	}
	if lmSGBarriers >= lmBaseBarriers || lmSGDyn >= lmBaseDyn {
		t.Fatalf("expected looped moe subgroup tier to reduce barriers: static %d->%d dyn %d->%d", lmBaseBarriers, lmSGBarriers, lmBaseDyn, lmSGDyn)
	}
	t.Logf("LoopedMoE workgroupBarrier() count: static %d -> %d (-%d), dynamic per-reduction %d -> %d (-%d)", lmBaseBarriers, lmSGBarriers, lmBaseBarriers-lmSGBarriers, lmBaseDyn, lmSGDyn, lmBaseDyn-lmSGDyn)

	// 3. Fast GEMM + NVFP4 GEMV (4 shaders).
	gemms := FastGEMMWGSLShaders()
	if len(gemms) != 4 {
		t.Fatalf("gemm count = %d, want 4", len(gemms))
	}
	for _, g := range gemms {
		if g.SourceHash() == "" {
			t.Fatalf("%s empty hash", g.Name)
		}
		switch {
		case g.RequiresF16:
			validateWGSL(t, g.Name, g.Source, "shader_float16", false)
		case g.Tier == WGSLTierSubgroups:
			validateWGSL(t, g.Name, g.Source, "subgroup", true)
		default:
			validateWGSL(t, g.Name, g.Source, "none", false)
		}
	}
	// Check selector fallback behavior.
	baseSel := SelectFastGEMMWGSLShaders(AdapterCapabilities{})
	if len(baseSel) != 2 || baseSel[1].Entry != "eos_nvfp4_gemv" {
		t.Fatalf("baseline GEMM selector mismatch: %+v", baseSel)
	}
	fullSel := SelectFastGEMMWGSLShaders(AdapterCapabilities{Subgroups: true, ShaderF16: true})
	if len(fullSel) != 3 || fullSel[1].Entry != "eos_gemm_tiled_32x32_f16" || fullSel[2].Entry != "eos_nvfp4_gemv_sg" {
		t.Fatalf("full GEMM selector mismatch: %+v", fullSel)
	}

	// Verify exact UE4M3 subnormal pow2(-9) constant in WGSL matches Go math.Ldexp.
	wantSubnormal := math.Ldexp(1.0, -9)
	if wantSubnormal != 0.001953125 {
		t.Fatalf("unexpected 2^-9 = %v", wantSubnormal)
	}
	if !strings.Contains(nvfp4DecodeHelpersWGSL, "0.001953125") {
		t.Fatal("NVFP4 WGSL helper missing exact subnormal 2^-9 constant 0.001953125")
	}

	t.Logf("validated total: 35 baseline WGSL (caps=none), 1 f16 GEMM (caps=shader_float16), 34 subgroup WGSL (caps=subgroup, enable stripped per wgpu#5555), 33 f16+subgroup WGSL (caps=shader_float16,subgroup, enable subgroups stripped per wgpu#5555) — naga %s: 0 errors", nagaVersion)
}
