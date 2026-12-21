package webgpu

import (
	"strings"
)

// LoopedMoEWGSLShadersForTier returns all 8 LoopedMoE WGSL compute shaders
// specialized for tier, preserving the exact Stage, Entry, WorkgroupSize, and
// Bindings contract of LoopedMoEWGSLShaders().
func LoopedMoEWGSLShadersForTier(tier WGSLTier) []LoopedMoEWGSLShader {
	switch tier {
	case WGSLTierSubgroups:
		return LoopedMoEFastSubgroupWGSLShaders()
	case WGSLTierF16Subgroups:
		return LoopedMoEFastF16SubgroupWGSLShaders()
	default:
		return LoopedMoEWGSLShaders()
	}
}

// LoopedMoEFastSubgroupWGSLShaders returns subgroup-accelerated LoopedMoE WGSL
// shaders (`enable subgroups;`), replacing 7-barrier workgroup reduction trees
// in rmsnorm and ring_kv_attention with subgroupAdd reductions.
func LoopedMoEFastSubgroupWGSLShaders() []LoopedMoEWGSLShader {
	base := LoopedMoEWGSLShaders()
	out := make([]LoopedMoEWGSLShader, len(base))
	for i, s := range base {
		out[i] = s
		out[i].Source = accelerateLoopedMoEWGSL(s.Stage, s.Source, false)
	}
	return out
}

// LoopedMoEFastF16SubgroupWGSLShaders returns the `enable f16;` +
// `enable subgroups;` fast tier for LoopedMoE matching baseline entries and
// bindings while accumulating reductions in f32.
func LoopedMoEFastF16SubgroupWGSLShaders() []LoopedMoEWGSLShader {
	base := LoopedMoEWGSLShaders()
	out := make([]LoopedMoEWGSLShader, len(base))
	for i, s := range base {
		out[i] = s
		out[i].Source = accelerateLoopedMoEWGSL(s.Stage, s.Source, true)
	}
	return out
}

func accelerateLoopedMoEWGSL(stage, src string, enableF16 bool) string {
	prelude := "enable subgroups;\n"
	if enableF16 {
		prelude = "enable f16;\nenable subgroups;\n"
	}

	s := src
	switch stage {
	case "rmsnorm":
		s = addSubgroupParams(s, "loopedMoE_rmsnorm")
		oldTree := `    red[tid] = sq;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { red[tid] = red[tid] + red[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let eps = bitcast<f32>(u.aux_bits);
        inv_rms = inverseSqrt(red[0] / f32(u.hidden) + eps);
    }
    workgroupBarrier();
    let sc = inv_rms;`
		newTree := `    let total_sq = wg_reduce_sum_sg(sq, tid, sg_lane, sg_size);
    let eps = bitcast<f32>(u.aux_bits);
    let sc = inverseSqrt(total_sq / f32(u.hidden) + eps);`
		s = strings.Replace(s, oldTree, newTree, 1)
		if enableF16 {
			s = strings.Replace(s, "out_buf[row * u.hidden + idx] = (x_buf[row * u.hidden + idx] * sc) * weight[idx];", "let _out_h: f16 = f16((x_buf[row * u.hidden + idx] * sc) * weight[idx]); out_buf[row * u.hidden + idx] = f32(_out_h);", 1)
		}
		return prelude + wgslSubgroupSumHelper + s

	case "ring_kv_attention":
		s = addSubgroupParams(s, "loopedMoE_ring_kv_attention")
		oldTree := `        red[tid] = qval * kval;
        workgroupBarrier();
        for (var step = 64u; step > 0u; step = step >> 1u) {
            if (tid < step) { red[tid] = red[tid] + red[tid + step]; }
            workgroupBarrier();
        }
        if (tid == 0u) { score_sh = apply_softcap(red[0] * scale, cap); }
        workgroupBarrier();
        let score = score_sh;`
		newTree := `        let qk = wg_reduce_sum_sg(qval * kval, tid, sg_lane, sg_size);
        let score = apply_softcap(qk * scale, cap);`
		s = strings.Replace(s, oldTree, newTree, 1)
		if enableF16 {
			s = strings.Replace(s, "attn_out[q_base + tid] = acc / denom;", "let _attn_h: f16 = f16(acc / denom); attn_out[q_base + tid] = f32(_attn_h);", 1)
		}
		return prelude + wgslSubgroupSumHelper + s

	default:
		return prelude + s
	}
}
