package webgpu

import (
	"strings"
)

const wgslSubgroupSumHelper = `
var<workgroup> sh_sg: array<f32, 32>;

fn wg_reduce_sum_sg(val: f32, tid: u32, lane: u32, sg_size: u32) -> f32 {
    let s = subgroupAdd(val);
    let sg_id = tid / sg_size;
    if (lane == 0u) {
        sh_sg[sg_id] = s;
    }
    workgroupBarrier();
    let n_sg = (128u + sg_size - 1u) / sg_size;
    if (tid == 0u) {
        var acc: f32 = 0.0;
        for (var i = 0u; i < n_sg; i = i + 1u) {
            acc = acc + sh_sg[i];
        }
        sh_sg[0] = acc;
    }
    workgroupBarrier();
    return sh_sg[0];
}
`

const wgslSubgroupMaxHelper = `
var<workgroup> sh_sg_max: array<f32, 32>;

fn wg_reduce_max_sg(val: f32, tid: u32, lane: u32, sg_size: u32) -> f32 {
    let m = subgroupMax(val);
    let sg_id = tid / sg_size;
    if (lane == 0u) {
        sh_sg_max[sg_id] = m;
    }
    workgroupBarrier();
    let n_sg = (128u + sg_size - 1u) / sg_size;
    if (tid == 0u) {
        var best = sh_sg_max[0];
        for (var i = 1u; i < n_sg; i = i + 1u) {
            best = max(best, sh_sg_max[i]);
        }
        sh_sg_max[0] = best;
    }
    workgroupBarrier();
    return sh_sg_max[0];
}
`

const wgslReduce32FastFn = `fn reduce32(val: f32, tid: u32) -> f32 {
    _ = tid;
    return subgroupAdd(val);
}`

const wgslReduce32BaselineFn = `fn reduce32(val: f32, tid: u32) -> f32 {
    let base = tid & ~31u;
    let lane = tid & 31u;
    sh_red[tid] = val;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    return sh_red[base];
}`

// RecurrentMoEWGSLKernelsForTier returns all 25 RecurrentMoE WGSL compute
// shaders specialized for tier, preserving the exact Stage, Entry,
// WorkgroupSize, and Bindings contract of RecurrentMoEWGSLKernels().
func RecurrentMoEWGSLKernelsForTier(tier WGSLTier) []RecurrentMoEWGSLKernel {
	switch tier {
	case WGSLTierSubgroups:
		return RecurrentMoEFastSubgroupWGSLKernels()
	case WGSLTierF16Subgroups:
		return RecurrentMoEFastF16SubgroupWGSLKernels()
	default:
		return RecurrentMoEWGSLKernels()
	}
}

// RecurrentMoEFastSubgroupWGSLKernels returns the subgroup-accelerated tier
// (`enable subgroups;`) replacing 7-barrier workgroup reduction trees with
// `subgroupAdd` / `subgroupMax`. Requires subgroup_size == 32 for warp-level
// reduce32 fast paths and supports arbitrary subgroup sizes (4..128) for
// 128-thread workgroup reductions via wg_reduce_sum_sg / wg_reduce_max_sg.
func RecurrentMoEFastSubgroupWGSLKernels() []RecurrentMoEWGSLKernel {
	base := RecurrentMoEWGSLKernels()
	out := make([]RecurrentMoEWGSLKernel, len(base))
	for i, k := range base {
		out[i] = k
		out[i].Source = accelerateRecurrentMoEWGSL(k.Stage, k.Source, false)
	}
	return out
}

// RecurrentMoEFastF16SubgroupWGSLKernels returns the `enable f16;` +
// `enable subgroups;` fast tier matching RecurrentMoEWGSLKernels() entries
// and bindings. Reduction accumulation remains in f32 for numerical stability.
func RecurrentMoEFastF16SubgroupWGSLKernels() []RecurrentMoEWGSLKernel {
	base := RecurrentMoEWGSLKernels()
	out := make([]RecurrentMoEWGSLKernel, len(base))
	for i, k := range base {
		out[i] = k
		out[i].Source = accelerateRecurrentMoEWGSL(k.Stage, k.Source, true)
	}
	return out
}

func accelerateRecurrentMoEWGSL(stage, src string, enableF16 bool) string {
	prelude := "enable subgroups;\n"
	if enableF16 {
		prelude = "enable f16;\nenable subgroups;\n"
	}

	s := src
	switch stage {
	case "q4_matvec", "router_bf16", "shared_gate_up_bf16", "shared_down_bf16":
		s = strings.Replace(s, wgslReduce32BaselineFn, wgslReduce32FastFn, 1)
		if enableF16 {
			s = strings.Replace(s, "fn post_act(v: f32, inv_s: f32) -> f32 {", "fn post_act(v: f32, inv_s: f32) -> f32 {\n    let _vf16: f16 = f16(v); _ = _vf16;", 1)
		}
		return prelude + s

	case "tq3_expert_matvec":
		oldTree := `    let base = tid & ~31u;
    sh_red[tid] = sum;
    workgroupBarrier();
    if (lane < 16u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { sh_red[tid] = sh_red[tid] + sh_red[tid + 2u]; }
    workgroupBarrier();
    if (lane == 0u) { sh_red[tid] = sh_red[tid] + sh_red[tid + 1u]; }
    workgroupBarrier();
    if (active_row && lane == 0u) {
        out_buf[slot * u.a + row] = sh_red[base];
    }`
		newTree := `    let total = subgroupAdd(sum);
    if (active_row && lane == 0u) {
        out_buf[slot * u.a + row] = total;
    }`
		s = strings.Replace(s, oldTree, newTree, 1)
		if enableF16 {
			s = strings.Replace(s, "out_buf[slot * u.a + row] = total;", "let _tf16: f16 = f16(total); out_buf[slot * u.a + row] = f32(_tf16);", 1)
		}
		return prelude + s

	case "residual_add_norm":
		s = addSubgroupParams(s, "recurrentMoE_residual_add_norm")
		oldTree := `    sh_red[tid] = sq;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) {
        if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        sh_inv = inverseSqrt(sh_red[0] / f32(u.a) + bitcast<f32>(u.c));
    }
    workgroupBarrier();
    let sc = sh_inv;`
		newTree := `    let total_sq = wg_reduce_sum_sg(sq, tid, sg_lane, sg_size);
    let sc = inverseSqrt(total_sq / f32(u.a) + bitcast<f32>(u.c));`
		s = strings.Replace(s, oldTree, newTree, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "residual_inj_gate":
		s = addSubgroupParams(s, "recurrentMoE_residual_inj_gate")
		oldTree := `    sh_red[tid] = acc;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) {
        if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        gates_out[tok * u.b + s] = 2.0 * q4_sigmoid(sh_red[0] / f32(u.b));
    }`
		newTree := `    let total_acc = wg_reduce_sum_sg(acc, tid, sg_lane, sg_size);
    if (tid == 0u) {
        gates_out[tok * u.b + s] = 2.0 * q4_sigmoid(total_acc / f32(u.b));
    }`
		s = strings.Replace(s, oldTree, newTree, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "route_select":
		s = addSubgroupParams(s, "recurrentMoE_route_select")
		oldMax := `    if (tid == 0u) {
        var m = neg_inf;
        for (var e = 0u; e < u.a; e = e + 1u) { m = max(m, sh_val[e]); }
        sh_max = m;
    }
    workgroupBarrier();
    let mv = sh_max;`
		newMax := `    var local_max = neg_inf;
    for (var e = tid; e < u.a; e = e + 128u) { local_max = max(local_max, sh_val[e]); }
    let mv = wg_reduce_max_sg(local_max, tid, sg_lane, sg_size);`
		s = strings.Replace(s, oldMax, newMax, 1)
		return prelude + wgslSubgroupMaxHelper + s

	case "delta_conv_qk_gates":
		s = addSubgroupParams(s, "recurrentMoE_delta_conv_qk_gates")
		oldQ := `        sh_red[tid] = q_val * q_val;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { sh_s0 = (1.0 / sqrt(f32(kw))) * inverseSqrt(sh_red[0] + 1e-6); }
        workgroupBarrier();`
		newQ := `        let q_sq = wg_reduce_sum_sg(q_val * q_val, tid, sg_lane, sg_size);
        let q_scale = (1.0 / sqrt(f32(kw))) * inverseSqrt(q_sq + 1e-6);`
		oldK := `        sh_red[tid] = k_val * k_val;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { sh_s1 = inverseSqrt(sh_red[0] + 1e-6); }
        workgroupBarrier();

        q_val = q_val * sh_s0;
        k_val = k_val * sh_s1;`
		newK := `        let k_sq = wg_reduce_sum_sg(k_val * k_val, tid, sg_lane, sg_size);
        let k_scale = inverseSqrt(k_sq + 1e-6);

        q_val = q_val * q_scale;
        k_val = k_val * k_scale;`
		oldDot := `        sh_red[tid] = q_val * k_val;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { dot_out[seq * u.a + gx] = sh_red[0]; }`
		newDot := `        let qk_dot = wg_reduce_sum_sg(q_val * k_val, tid, sg_lane, sg_size);
        if (tid == 0u) { dot_out[seq * u.a + gx] = qk_dot; }`
		s = strings.Replace(s, oldQ, newQ, 1)
		s = strings.Replace(s, oldK, newK, 1)
		s = strings.Replace(s, oldDot, newDot, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "delta_output_gate":
		s = addSubgroupParams(s, "recurrentMoE_delta_output_gate")
		oldTree := `    sh_red[tid] = x * x;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
    if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / 128.0 + bitcast<f32>(u.b)); }
    workgroupBarrier();`
		newTree := `    let total_sq = wg_reduce_sum_sg(x * x, tid, sg_lane, sg_size);
    let inv_s = inverseSqrt(total_sq / 128.0 + bitcast<f32>(u.b));`
		s = strings.Replace(s, oldTree, newTree, 1)
		s = strings.Replace(s, "gated[off + tid] = ((x * sh_inv) * norm_w[tid]) * g;", "gated[off + tid] = ((x * inv_s) * norm_w[tid]) * g;", 1)
		return prelude + wgslSubgroupSumHelper + s

	case "indexed_prep":
		s = addSubgroupParams(s, "recurrentMoE_indexed_prep")
		oldQ := `        sh_red[tid] = x0 * x0 + x1 * x1;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(w) + bitcast<f32>(u.e)); }
        workgroupBarrier();
        sh_a[tid] = (x0 * sh_inv) * qk_norm[tid];
        sh_a[tid + 128u] = (x1 * sh_inv) * qk_norm[tid + 128u];`
		newQ := `        let q_sq = wg_reduce_sum_sg(x0 * x0 + x1 * x1, tid, sg_lane, sg_size);
        let q_inv = inverseSqrt(q_sq / f32(w) + bitcast<f32>(u.e));
        sh_a[tid] = (x0 * q_inv) * qk_norm[tid];
        sh_a[tid + 128u] = (x1 * q_inv) * qk_norm[tid + 128u];`
		oldK := `    sh_red[tid] = k0 * k0 + k1 * k1;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
    if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(w) + bitcast<f32>(u.e)); }
    workgroupBarrier();
    sh_a[tid] = (k0 * sh_inv) * qk_norm[w + tid];
    sh_a[tid + 128u] = (k1 * sh_inv) * qk_norm[w + tid + 128u];`
		newK := `    let k_sq = wg_reduce_sum_sg(k0 * k0 + k1 * k1, tid, sg_lane, sg_size);
    let k_inv = inverseSqrt(k_sq / f32(w) + bitcast<f32>(u.e));
    sh_a[tid] = (k0 * k_inv) * qk_norm[w + tid];
    sh_a[tid + 128u] = (k1 * k_inv) * qk_norm[w + tid + 128u];`
		s = strings.Replace(s, oldQ, newQ, 1)
		s = strings.Replace(s, oldK, newK, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "indexed_attend":
		s = addSubgroupParams(s, "recurrentMoE_indexed_attend")
		oldTree := `        sh_red[tid] = q0 * k0 + q1 * k1;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        let sc = sh_red[0] * scale;`
		newTree := `        let qk = wg_reduce_sum_sg(q0 * k0 + q1 * k1, tid, sg_lane, sg_size);
        let sc = qk * scale;`
		s = strings.Replace(s, oldTree, newTree, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "ple_norm":
		s = addSubgroupParams(s, "recurrentMoE_ple_norm")
		oldTree := `    sh_red[tid] = sq;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) { if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; } workgroupBarrier(); }
    if (tid == 0u) { sh_inv = inverseSqrt(sh_red[0] / f32(u.a) + bitcast<f32>(u.c)); }
    workgroupBarrier();
    let sc = sh_inv;`
		newTree := `    let total_sq = wg_reduce_sum_sg(sq, tid, sg_lane, sg_size);
    let sc = inverseSqrt(total_sq / f32(u.a) + bitcast<f32>(u.c));`
		s = strings.Replace(s, oldTree, newTree, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "ple_update":
		s = addSubgroupParams(s, "recurrentMoE_ple_update")
		oldDot := `    sh_red[tid] = d;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) { if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; } workgroupBarrier(); }
    if (tid == 0u) {
        let score = sh_red[0] * bitcast<f32>(u.e);
        let mag = sqrt(max(1e-6, abs(score)));
        let gate = select(select(-mag, mag, score > 0.0), 0.0, score == 0.0);
        sh_s0 = q4_sigmoid(gate);
    }
    workgroupBarrier();

    let coeff = sh_s0;`
		newDot := `    let total_d = wg_reduce_sum_sg(d, tid, sg_lane, sg_size);
    let score = total_d * bitcast<f32>(u.e);
    let mag = sqrt(max(1e-6, abs(score)));
    let gate = select(select(-mag, mag, score > 0.0), 0.0, score == 0.0);
    let coeff = q4_sigmoid(gate);`
		oldSq := `    sh_red[tid] = sq;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step = step >> 1u) { if (tid < step) { sh_red[tid] = sh_red[tid] + sh_red[tid + step]; } workgroupBarrier(); }
    if (tid == 0u) { sh_s1 = inverseSqrt(sh_red[0] / f32(u.a) + bitcast<f32>(u.f)); }
    workgroupBarrier();

    let sc = sh_s1;`
		newSq := `    let total_sq = wg_reduce_sum_sg(sq, tid, sg_lane, sg_size);
    let sc = inverseSqrt(total_sq / f32(u.a) + bitcast<f32>(u.f));`
		s = strings.Replace(s, oldDot, newDot, 1)
		s = strings.Replace(s, oldSq, newSq, 1)
		return prelude + wgslSubgroupSumHelper + s

	case "lora_down_up_bf16":
		s = addSubgroupParams(s, "recurrent_moe_lora_down_up_bf16")
		oldTree := `        sh_red[tid] = acc;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) { if (tid < s) { sh_red[tid] = sh_red[tid] + sh_red[tid + s]; } workgroupBarrier(); }
        if (active_r && tid == 0u) {
            let gate = select(1.0, tok_gate[u.c], u.d != 0u);
            mid_buf[u.c * 16u + r] = sh_red[0] * (scale * gate);
        }`
		newTree := `        let total_acc = wg_reduce_sum_sg(acc, tid, sg_lane, sg_size);
        if (active_r && tid == 0u) {
            let gate = select(1.0, tok_gate[u.c], u.d != 0u);
            mid_buf[u.c * 16u + r] = total_acc * (scale * gate);
        }`
		s = strings.Replace(s, oldTree, newTree, 1)
		return prelude + wgslSubgroupSumHelper + s

	default:
		if enableF16 {
			return prelude + s
		}
		return prelude + s
	}
}

func addSubgroupParams(src, entry string) string {
	target := "fn " + entry + "(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>)"
	repl := "fn " + entry + "(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wgid: vec3<u32>, @builtin(subgroup_invocation_id) sg_lane: u32, @builtin(subgroup_size) sg_size: u32)"
	return strings.Replace(src, target, repl, 1)
}
