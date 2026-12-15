// Code generated from m31labs.dev/elio/kernelsets.EmitDeformableBundle(); DO NOT EDIT.
// Embedded verbatim so Eos has zero circular Go module dependency on Elio.

package webgpu

import (
	"crypto/sha256"
	"encoding/hex"

	eosartifact "m31labs.dev/eos/artifact/eos"
)

// DeformableWGSLKernels returns all 14 Elio-compiled deformable physics,
// collision, broadphase, Divide-and-Truncate (DAT), and optical strain-wrinkle
// WGSL compute kernels in canonical pipeline order.
func DeformableWGSLKernels() []BuiltinKernel {
	return []BuiltinKernel{
		{
			StepKind:      eosartifact.StepKind("deformable_inertial_predict"),
			Entry:         "inertial_predict",
			Source:        deformableInertialPredictWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_grad_inertial_external"),
			Entry:         "grad_inertial_external",
			Source:        deformableGradInertialExternalWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_grad_triangle_membrane"),
			Entry:         "grad_triangle_membrane",
			Source:        deformableGradTriangleMembraneWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_grad_hinge_bending_plastic"),
			Entry:         "grad_hinge_bending_plastic",
			Source:        deformableGradHingeBendingPlasticWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_grad_tetra_neohookean"),
			Entry:         "grad_tetra_neohookean",
			Source:        deformableGradTetraNeohookeanWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_grad_analytical_contact"),
			Entry:         "grad_analytical_contact",
			Source:        deformableGradAnalyticalContactWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_spatial_hash_insert"),
			Entry:         "spatial_hash_insert",
			Source:        deformableSpatialHashInsertWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_spatial_hash_cell_range"),
			Entry:         "spatial_hash_cell_range",
			Source:        deformableSpatialHashCellRangeWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_grad_mesh_contact"),
			Entry:         "grad_mesh_contact",
			Source:        deformableGradMeshContactWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_build_contact_planes"),
			Entry:         "build_contact_planes",
			Source:        deformableBuildContactPlanesWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_dat_truncate_and_update"),
			Entry:         "dat_truncate_and_update",
			Source:        deformableDATTruncateAndUpdateWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_scale_state_reduce"),
			Entry:         "scale_state_reduce",
			Source:        deformableScaleStateReduceWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_velocity_normal_update"),
			Entry:         "velocity_normal_update",
			Source:        deformableVelocityNormalUpdateWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
		{
			StepKind:      eosartifact.StepKind("deformable_strain_wrinkle"),
			Entry:         "strain_wrinkle",
			Source:        deformableStrainWrinkleWGSL,
			WorkgroupSize: [3]int{64, 1, 1},
			Grid:          "1d",
		},
	}
}

// DeformableWGSLKernelByEntry looks up one of the 14 embedded Elio deformable
// WGSL kernels by its compute entry point name.
func DeformableWGSLKernelByEntry(entry string) (BuiltinKernel, bool) {
	for _, k := range DeformableWGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return BuiltinKernel{}, false
}

// DeformableWGSLSourceHashes returns the expected SHA-256 hex digest of each
// of the 14 verbatim Elio-compiled deformable WGSL kernels keyed by entry name.
func DeformableWGSLSourceHashes() map[string]string {
	return map[string]string{
		"inertial_predict":           "ca02e80cf23a3322c0f73e17f7b609f334adad6662ac0e1f61d9ddd422b12ce2",
		"grad_inertial_external":     "8810795c2bf8f59298249e013f67c3196bf9673c57f05836c9019ef035331f41",
		"grad_triangle_membrane":     "d851d28b76bea8182c4a5a9ca905c06847a5f9e11a4f87c85e7d7e618ade096a",
		"grad_hinge_bending_plastic": "d3170aa847bf7fe1aa3a2d5126c903eacf0b86928baf90d5eac47de926f97344",
		"grad_tetra_neohookean":      "3bafc66831c257958aded9d1150c9212ddb5963c0c2256d88f5ae93985731817",
		"grad_analytical_contact":    "6b65c06ddef273bf973e1ce2a73d5b01aeafd65ecfd6b1cf2cc560c368e1450f",
		"spatial_hash_insert":        "329108e42c33841dba0755c45e0260baba30bb13a6b73efbcbc8e1af04d79e36",
		"spatial_hash_cell_range":    "3938cc06c87a0e114a16aa83e8f949f2ee5c14262dd5adfa51d16318fcc58024",
		"grad_mesh_contact":          "b188a6dad2786bd896b9c007813dc54acd4bb0ebc77d56499ab8cd0e583fb97c",
		"build_contact_planes":       "e8a9f677aa2891eaa25a37f6b67bb8267c0bbf083044594f025cacf40ebc15f4",
		"dat_truncate_and_update":    "8d3d2cba2977f8f1e156584d33b3d7f45f91d966819eb76ffdbb84406d61ca45",
		"scale_state_reduce":         "07b1d7597369f8eaa97617caeeb963833abfcb473fe56651ea9113660d009e00",
		"velocity_normal_update":     "1cce9aee6ad5ff2512895122043efff0dda71197af1bbddf11183478bf7eb1fc",
		"strain_wrinkle":             "9ac1bc2fc2e28c159f1bf212cc9e4f61b182e5a4ce62442b6b93ea327a5a3e9a",
	}
}

// DeformableWGSLBundleHash is the combined SHA-256 digest of all 14 Elio
// deformable WGSL kernels in canonical order.
const DeformableWGSLBundleHash = "ae26552212da77b30cd4d240d5669da97f104727ead46bc0ec8483ac4b0e20f7"

// AllDeformableTriadWGSLKernels returns all 22 WGSL compute kernels in the
// unified Eos deformable triad: the 8 NeDO v1 neural optimizer kernels
// followed by all 14 Elio deformable physics, collision, DAT, and strain kernels.
func AllDeformableTriadWGSLKernels() []BuiltinKernel {
	nedoKernels := NeDOWGSLKernels()
	physKernels := DeformableWGSLKernels()
	out := make([]BuiltinKernel, 0, len(nedoKernels)+len(physKernels))
	for _, nk := range nedoKernels {
		grid := "1d"
		if nk.Entry == "nedo_scale_pool_part" {
			grid = "2d"
		}
		out = append(out, BuiltinKernel{
			StepKind:      eosartifact.StepKind(nk.Entry),
			Entry:         nk.Entry,
			Source:        nk.Source,
			WorkgroupSize: [3]int{int(nk.WorkgroupSize[0]), int(nk.WorkgroupSize[1]), int(nk.WorkgroupSize[2])},
			Grid:          grid,
		})
	}
	out = append(out, physKernels...)
	return out
}

// AllDeformableTriadWGSLKernelByEntry looks up any of the 21 unified triad
// kernels (8 NeDO + 13 Elio deformable/DAT) by its entry point name.
func AllDeformableTriadWGSLKernelByEntry(entry string) (BuiltinKernel, bool) {
	for _, k := range AllDeformableTriadWGSLKernels() {
		if k.Entry == entry {
			return k, true
		}
	}
	return BuiltinKernel{}, false
}

// AllDeformableTriadWGSLSourceHashes returns the SHA-256 hex digest of all 21
// WGSL shaders keyed by entry point name.
func AllDeformableTriadWGSLSourceHashes() map[string]string {
	kernels := AllDeformableTriadWGSLKernels()
	out := make(map[string]string, len(kernels))
	for _, k := range kernels {
		sum := sha256.Sum256([]byte(k.Source))
		out[k.Entry] = hex.EncodeToString(sum[:])
	}
	return out
}

// deformableInertialPredictWGSL is the verbatim Elio WGSL for inertial_predict (stage=predict, sha256=ca02e80cf23a3322c0f73e17f7b609f334adad6662ac0e1f61d9ddd422b12ce2).
const deformableInertialPredictWGSL = `struct InertialPredictParams {
  vertCount : u32,
  useAdaptive : u32,
  initPosToY : u32,
  hasTargets : u32,
  dt : f32,
  damping : f32,
  gravityX : f32,
  gravityY : f32,
  gravityZ : f32,
  _pad0 : f32,
  _pad1 : f32,
  _pad2 : f32,
};

@group(0) @binding(0) var<uniform> params : InertialPredictParams;
@group(0) @binding(1) var<storage, read_write> pos : array<f32>;
@group(0) @binding(2) var<storage, read> vel : array<f32>;
@group(0) @binding(3) var<storage, read_write> pos_prev : array<f32>;
@group(0) @binding(4) var<storage, read_write> pos_y : array<f32>;
@group(0) @binding(5) var<storage, read> inv_mass : array<f32>;
@group(0) @binding(6) var<storage, read> target_pos : array<f32>;
@group(0) @binding(7) var<storage, read> vel_prev : array<f32>;

@compute @workgroup_size(64)
fn inertial_predict(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let b = (i * 3u);
  let px = pos[b];
  let py = pos[(b + 1u)];
  let pz = pos[(b + 2u)];
  pos_prev[b] = px;
  pos_prev[(b + 1u)] = py;
  pos_prev[(b + 2u)] = pz;
  let im = inv_mass[i];
  if ((im <= 0.0)) {
    var kx = px;
    var ky = py;
    var kz = pz;
    if ((params.hasTargets != 0u)) {
      kx = target_pos[b];
      ky = target_pos[(b + 1u)];
      kz = target_pos[(b + 2u)];
    }
    pos_y[b] = kx;
    pos_y[(b + 1u)] = ky;
    pos_y[(b + 2u)] = kz;
    if ((params.initPosToY != 0u)) {
      pos[b] = kx;
      pos[(b + 1u)] = ky;
      pos[(b + 2u)] = kz;
    }
    return;
  }
  let dt = params.dt;
  let dampScale = max((1.0 - (params.damping * dt)), 0.0);
  let vx = vel[b];
  let vy = vel[(b + 1u)];
  let vz = vel[(b + 2u)];
  let vdx = (vx * dampScale);
  let vdy = (vy * dampScale);
  let vdz = (vz * dampScale);
  let g = vec3<f32>(params.gravityX, params.gravityY, params.gravityZ);
  let gLen = length(g);
  var sGrav = 1.0;
  if ((params.useAdaptive != 0u)) {
    if ((gLen > 0.000001)) {
      if ((dt > 0.000001)) {
        let aEst = vec3<f32>(((vx - vel_prev[b]) / dt), ((vy - vel_prev[(b + 1u)]) / dt), ((vz - vel_prev[(b + 2u)]) / dt));
        let aProj = (dot(aEst, g) / gLen);
        sGrav = clamp((aProj / gLen), 0.0, 1.0);
      }
    }
  }
  let dt2s = ((dt * dt) * sGrav);
  let yx = ((px + (dt * vdx)) + (dt2s * g.x));
  let yy = ((py + (dt * vdy)) + (dt2s * g.y));
  let yz = ((pz + (dt * vdz)) + (dt2s * g.z));
  pos_y[b] = yx;
  pos_y[(b + 1u)] = yy;
  pos_y[(b + 2u)] = yz;
  if ((params.initPosToY != 0u)) {
    pos[b] = yx;
    pos[(b + 1u)] = yy;
    pos[(b + 2u)] = yz;
  }
}
`

// deformableGradInertialExternalWGSL is the verbatim Elio WGSL for grad_inertial_external (stage=grad, sha256=8810795c2bf8f59298249e013f67c3196bf9673c57f05836c9019ef035331f41).
const deformableGradInertialExternalWGSL = `struct GradInertialParams {
  vertCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  invDt2 : f32,
  invDt : f32,
  dragCoeff : f32,
  liftCoeff : f32,
  windX : f32,
  windY : f32,
  windZ : f32,
  targetStiffness : f32,
};

@group(0) @binding(0) var<uniform> params : GradInertialParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> pos_prev : array<f32>;
@group(0) @binding(3) var<storage, read> pos_y : array<f32>;
@group(0) @binding(4) var<storage, read> normals : array<f32>;
@group(0) @binding(5) var<storage, read> inv_mass : array<f32>;
@group(0) @binding(6) var<storage, read> target_pos : array<f32>;
@group(0) @binding(7) var<storage, read> target_weight : array<f32>;
@group(0) @binding(8) var<storage, read_write> grad : array<f32>;

@compute @workgroup_size(64)
fn grad_inertial_external(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let b = (i * 3u);
  let im = inv_mass[i];
  if ((im <= 0.0)) {
    grad[b] = 0.0;
    grad[(b + 1u)] = 0.0;
    grad[(b + 2u)] = 0.0;
    return;
  }
  let x = vec3<f32>(pos[b], pos[(b + 1u)], pos[(b + 2u)]);
  let xPrev = vec3<f32>(pos_prev[b], pos_prev[(b + 1u)], pos_prev[(b + 2u)]);
  let y = vec3<f32>(pos_y[b], pos_y[(b + 1u)], pos_y[(b + 2u)]);
  let n = vec3<f32>(normals[b], normals[(b + 1u)], normals[(b + 2u)]);
  let tgt = vec3<f32>(target_pos[b], target_pos[(b + 1u)], target_pos[(b + 2u)]);
  let mass = (1.0 / im);
  let gInertial = ((mass * params.invDt2) * (x - y));
  let kTgt = (params.targetStiffness * target_weight[i]);
  let gTarget = (kTgt * (x - tgt));
  var fWind = vec3<f32>(0.0, 0.0, 0.0);
  if ((params.dragCoeff > 0.0)) {
    let vCurr = ((x - xPrev) * params.invDt);
    let vRel = (vec3<f32>(params.windX, params.windY, params.windZ) - vCurr);
    let vn = (dot(vRel, n) * n);
    let vt = (vRel - vn);
    fWind = ((params.dragCoeff * vn) + (params.liftCoeff * vt));
  } else {
    if ((params.liftCoeff > 0.0)) {
      let vCurr = ((x - xPrev) * params.invDt);
      let vRel = (vec3<f32>(params.windX, params.windY, params.windZ) - vCurr);
      let vn = (dot(vRel, n) * n);
      let vt = (vRel - vn);
      fWind = (params.liftCoeff * vt);
    }
  }
  let g = ((gInertial + gTarget) - fWind);
  grad[b] = g.x;
  grad[(b + 1u)] = g.y;
  grad[(b + 2u)] = g.z;
}
`

// deformableGradTriangleMembraneWGSL is the verbatim Elio WGSL for grad_triangle_membrane (stage=grad, sha256=d851d28b76bea8182c4a5a9ca905c06847a5f9e11a4f87c85e7d7e618ade096a).
const deformableGradTriangleMembraneWGSL = `struct TriMembraneParams {
  vertCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  mu : f32,
  lam : f32,
  thickness : f32,
  _pad3 : f32,
};

@group(0) @binding(0) var<uniform> params : TriMembraneParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> tri_row_ptr : array<u32>;
@group(0) @binding(3) var<storage, read> tri_inc_idx : array<u32>;
@group(0) @binding(4) var<storage, read> tri_local_slot : array<u32>;
@group(0) @binding(5) var<storage, read> tri_v : array<u32>;
@group(0) @binding(6) var<storage, read> tri_dm_inv : array<f32>;
@group(0) @binding(7) var<storage, read> tri_area : array<f32>;
@group(0) @binding(8) var<storage, read_write> grad : array<f32>;

@compute @workgroup_size(64)
fn grad_triangle_membrane(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let start = tri_row_ptr[i];
  let end = tri_row_ptr[(i + 1u)];
  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var k : u32 = start; (k < end); k = (k + 1u)) {
    let t = tri_inc_idx[k];
    let slot = tri_local_slot[k];
    let tb = (t * 3u);
    let i0 = (tri_v[tb] * 3u);
    let i1 = (tri_v[(tb + 1u)] * 3u);
    let i2 = (tri_v[(tb + 2u)] * 3u);
    let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
    let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
    let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
    let e1 = (x1 - x0);
    let e2 = (x2 - x0);
    let db = (t * 4u);
    let b00 = tri_dm_inv[db];
    let b01 = tri_dm_inv[(db + 1u)];
    let b10 = tri_dm_inv[(db + 2u)];
    let b11 = tri_dm_inv[(db + 3u)];
    let f0 = ((b00 * e1) + (b10 * e2));
    let f1 = ((b01 * e1) + (b11 * e2));
    let cr = cross(f0, f1);
    let jVal = sqrt((dot(cr, cr) + 0.000000000001));
    let nHat = (cr / jVal);
    let dPsiDJ = ((params.lam * (jVal - 1.0)) - params.mu);
    let p0 = ((params.mu * f0) + (dPsiDJ * cross(f1, nHat)));
    let p1 = ((params.mu * f1) + (dPsiDJ * cross(nHat, f0)));
    let vol = (tri_area[t] * params.thickness);
    let g1 = (vol * ((b00 * p0) + (b01 * p1)));
    let g2 = (vol * ((b10 * p0) + (b11 * p1)));
    if ((slot == 0u)) {
      acc = ((acc - g1) - g2);
    } else {
      if ((slot == 1u)) {
        acc = (acc + g1);
      } else {
        acc = (acc + g2);
      }
    }
  }
  let bi = (i * 3u);
  grad[bi] = (grad[bi] + acc.x);
  grad[(bi + 1u)] = (grad[(bi + 1u)] + acc.y);
  grad[(bi + 2u)] = (grad[(bi + 2u)] + acc.z);
}
`

// deformableGradHingeBendingPlasticWGSL is the verbatim Elio WGSL for grad_hinge_bending_plastic (stage=grad, sha256=d3170aa847bf7fe1aa3a2d5126c903eacf0b86928baf90d5eac47de926f97344).
const deformableGradHingeBendingPlasticWGSL = `struct HingeBendingParams {
  vertCount : u32,
  commitMode : u32,
  _pad0 : u32,
  _pad1 : u32,
  kb : f32,
  thetaYield : f32,
  hardening : f32,
  _pad2 : f32,
};

@group(0) @binding(0) var<uniform> params : HingeBendingParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> hinge_row_ptr : array<u32>;
@group(0) @binding(3) var<storage, read> hinge_inc_idx : array<u32>;
@group(0) @binding(4) var<storage, read> hinge_local_slot : array<u32>;
@group(0) @binding(5) var<storage, read> hinge_v : array<u32>;
@group(0) @binding(6) var<storage, read> hinge_weight : array<f32>;
@group(0) @binding(7) var<storage, read_write> hinge_state : array<f32>;
@group(0) @binding(8) var<storage, read_write> grad : array<f32>;

@compute @workgroup_size(64)
fn grad_hinge_bending_plastic(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let start = hinge_row_ptr[i];
  let end = hinge_row_ptr[(i + 1u)];
  if ((params.commitMode != 0u)) {
    for (var kc : u32 = start; (kc < end); kc = (kc + 1u)) {
      if ((hinge_local_slot[kc] == 0u)) {
        let hc = hinge_inc_idx[kc];
        let sb = (hc * 4u);
        hinge_state[sb] = hinge_state[(sb + 2u)];
        hinge_state[(sb + 1u)] = hinge_state[(sb + 3u)];
      }
    }
    return;
  }
  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var k : u32 = start; (k < end); k = (k + 1u)) {
    let h = hinge_inc_idx[k];
    let slot = hinge_local_slot[k];
    let hb = (h * 4u);
    let i0 = (hinge_v[hb] * 3u);
    let i1 = (hinge_v[(hb + 1u)] * 3u);
    let i2 = (hinge_v[(hb + 2u)] * 3u);
    let i3 = (hinge_v[(hb + 3u)] * 3u);
    let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
    let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
    let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
    let x3 = vec3<f32>(pos[i3], pos[(i3 + 1u)], pos[(i3 + 2u)]);
    let e = (x1 - x0);
    let e1 = (x2 - x0);
    let e2 = (x3 - x0);
    let eLen2 = dot(e, e);
    let n1 = cross(e, e1);
    let n2 = cross(e2, e);
    let n1Len2 = dot(n1, n1);
    let n2Len2 = dot(n2, n2);
    if ((eLen2 > 0.0000000001)) {
      if ((n1Len2 > 0.0000000001)) {
        if ((n2Len2 > 0.0000000001)) {
          let eLen = sqrt(eLen2);
          let n1Len = sqrt(n1Len2);
          let n2Len = sqrt(n2Len2);
          let eHat = (e / eLen);
          let n1Hat = (n1 / n1Len);
          let n2Hat = (n2 / n2Len);
          let cosTheta = clamp(dot(n1Hat, n2Hat), -1.0, 1.0);
          let sinTheta = dot(cross(n1Hat, n2Hat), eHat);
          let theta = atan2(sinTheta, cosTheta);
          let pOld = hinge_state[hb];
          let alphaOld = hinge_state[(hb + 1u)];
          let trial = (theta - pOld);
          var pNew = pOld;
          var alphaNew = alphaOld;
          if ((params.thetaYield > 0.0)) {
            let absTrial = abs(trial);
            let crit = (params.thetaYield + (params.hardening * alphaOld));
            if ((absTrial > crit)) {
              let dGamma = ((absTrial - crit) / (1.0 + max(params.hardening, 0.0)));
              let dir = select(-1.0, 1.0, (trial >= 0.0));
              pNew = (pOld + (dir * dGamma));
              alphaNew = (alphaOld + dGamma);
            }
          }
          if ((slot == 0u)) {
            hinge_state[(hb + 2u)] = pNew;
            hinge_state[(hb + 3u)] = alphaNew;
          }
          let dTheta = (theta - pNew);
          let scale = ((params.kb * hinge_weight[h]) * dTheta);
          let g2 = ((0.0 - (eLen / n1Len2)) * n1);
          let g3 = ((0.0 - (eLen / n2Len2)) * n2);
          let w1 = (dot(e1, e) / eLen2);
          let w2 = (dot(e2, e) / eLen2);
          let g1 = (((0.0 - w1) * g2) - (w2 * g3));
          let g0 = (((vec3<f32>(0.0, 0.0, 0.0) - g1) - g2) - g3);
          if ((slot == 0u)) {
            acc = (acc + (scale * g0));
          } else {
            if ((slot == 1u)) {
              acc = (acc + (scale * g1));
            } else {
              if ((slot == 2u)) {
                acc = (acc + (scale * g2));
              } else {
                acc = (acc + (scale * g3));
              }
            }
          }
        }
      }
    }
  }
  let bi = (i * 3u);
  grad[bi] = (grad[bi] + acc.x);
  grad[(bi + 1u)] = (grad[(bi + 1u)] + acc.y);
  grad[(bi + 2u)] = (grad[(bi + 2u)] + acc.z);
}
`

// deformableGradTetraNeohookeanWGSL is the verbatim Elio WGSL for grad_tetra_neohookean (stage=grad, sha256=3bafc66831c257958aded9d1150c9212ddb5963c0c2256d88f5ae93985731817).
const deformableGradTetraNeohookeanWGSL = `struct TetNeoHookeanParams {
  vertCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  mu : f32,
  lam : f32,
  _pad3 : f32,
  _pad4 : f32,
};

@group(0) @binding(0) var<uniform> params : TetNeoHookeanParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> tet_row_ptr : array<u32>;
@group(0) @binding(3) var<storage, read> tet_inc_idx : array<u32>;
@group(0) @binding(4) var<storage, read> tet_local_slot : array<u32>;
@group(0) @binding(5) var<storage, read> tet_v : array<u32>;
@group(0) @binding(6) var<storage, read> tet_dm_inv : array<f32>;
@group(0) @binding(7) var<storage, read> tet_vol : array<f32>;
@group(0) @binding(8) var<storage, read_write> grad : array<f32>;

@compute @workgroup_size(64)
fn grad_tetra_neohookean(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let start = tet_row_ptr[i];
  let end = tet_row_ptr[(i + 1u)];
  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var k : u32 = start; (k < end); k = (k + 1u)) {
    let t = tet_inc_idx[k];
    let slot = tet_local_slot[k];
    let tb = (t * 4u);
    let i0 = (tet_v[tb] * 3u);
    let i1 = (tet_v[(tb + 1u)] * 3u);
    let i2 = (tet_v[(tb + 2u)] * 3u);
    let i3 = (tet_v[(tb + 3u)] * 3u);
    let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
    let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
    let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
    let x3 = vec3<f32>(pos[i3], pos[(i3 + 1u)], pos[(i3 + 2u)]);
    let e1 = (x1 - x0);
    let e2 = (x2 - x0);
    let e3 = (x3 - x0);
    let db = (t * 9u);
    let b00 = tet_dm_inv[db];
    let b01 = tet_dm_inv[(db + 1u)];
    let b02 = tet_dm_inv[(db + 2u)];
    let b10 = tet_dm_inv[(db + 3u)];
    let b11 = tet_dm_inv[(db + 4u)];
    let b12 = tet_dm_inv[(db + 5u)];
    let b20 = tet_dm_inv[(db + 6u)];
    let b21 = tet_dm_inv[(db + 7u)];
    let b22 = tet_dm_inv[(db + 8u)];
    let f0 = (((b00 * e1) + (b10 * e2)) + (b20 * e3));
    let f1 = (((b01 * e1) + (b11 * e2)) + (b21 * e3));
    let f2 = (((b02 * e1) + (b12 * e2)) + (b22 * e3));
    let c0 = cross(f1, f2);
    let c1 = cross(f2, f0);
    let c2 = cross(f0, f1);
    let jVal = dot(f0, c0);
    let dPsiDJ = ((params.lam * (jVal - 1.0)) - params.mu);
    let p0 = ((params.mu * f0) + (dPsiDJ * c0));
    let p1 = ((params.mu * f1) + (dPsiDJ * c1));
    let p2 = ((params.mu * f2) + (dPsiDJ * c2));
    let vol = tet_vol[t];
    let g1 = (vol * (((b00 * p0) + (b01 * p1)) + (b02 * p2)));
    let g2 = (vol * (((b10 * p0) + (b11 * p1)) + (b12 * p2)));
    let g3 = (vol * (((b20 * p0) + (b21 * p1)) + (b22 * p2)));
    if ((slot == 0u)) {
      acc = (((acc - g1) - g2) - g3);
    } else {
      if ((slot == 1u)) {
        acc = (acc + g1);
      } else {
        if ((slot == 2u)) {
          acc = (acc + g2);
        } else {
          acc = (acc + g3);
        }
      }
    }
  }
  let bi = (i * 3u);
  grad[bi] = (grad[bi] + acc.x);
  grad[(bi + 1u)] = (grad[(bi + 1u)] + acc.y);
  grad[(bi + 2u)] = (grad[(bi + 2u)] + acc.z);
}
`

// deformableGradAnalyticalContactWGSL is the verbatim Elio WGSL for grad_analytical_contact (stage=grad, sha256=6b65c06ddef273bf973e1ce2a73d5b01aeafd65ecfd6b1cf2cc560c368e1450f).
const deformableGradAnalyticalContactWGSL = `struct ColliderRecord {
  a : vec4<f32>,
  b : vec4<f32>,
  c : vec4<f32>,
};

struct AnalyticalContactParams {
  vertCount : u32,
  colliderCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  frictionEps : f32,
  _pad2 : f32,
  _pad3 : f32,
  _pad4 : f32,
};

@group(0) @binding(0) var<uniform> params : AnalyticalContactParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> pos_prev : array<f32>;
@group(0) @binding(3) var<storage, read> colliders : array<ColliderRecord>;
@group(0) @binding(4) var<storage, read_write> grad : array<f32>;

@compute @workgroup_size(64)
fn grad_analytical_contact(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let bi = (i * 3u);
  let x = vec3<f32>(pos[bi], pos[(bi + 1u)], pos[(bi + 2u)]);
  let xPrev = vec3<f32>(pos_prev[bi], pos_prev[(bi + 1u)], pos_prev[(bi + 2u)]);
  let dxStep = (x - xPrev);
  let eps = max(params.frictionEps, 0.00000001);
  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var ci : u32 = 0u; (ci < params.colliderCount); ci = (ci + 1u)) {
    let col = colliders[ci];
    let kc = col.c.x;
    let muF = col.c.y;
    let rc = col.c.z;
    let flags = col.c.w;
    if ((kc > 0.0)) {
      if ((flags >= -0.5)) {
        let kind = u32((col.a.w + 0.5));
        var dist = 1000000.0;
        var nrm = vec3<f32>(0.0, 1.0, 0.0);
        if ((kind == 0u)) {
          let nRaw = col.a.xyz;
          let nLen = length(nRaw);
          if ((nLen > 0.00000001)) {
            nrm = (nRaw / nLen);
            dist = (dot(nrm, x) - col.b.x);
          }
        } else {
          if ((kind == 1u)) {
            let diff = (x - col.a.xyz);
            let dLen = length(diff);
            if ((dLen > 0.00000001)) {
              nrm = (diff / dLen);
              dist = (dLen - col.b.w);
            } else {
              nrm = vec3<f32>(0.0, 1.0, 0.0);
              dist = (0.0 - col.b.w);
            }
          } else {
            if ((kind == 2u)) {
              let p0 = col.a.xyz;
              let ab = (col.b.xyz - p0);
              let ab2 = dot(ab, ab);
              var tSeg = 0.0;
              if ((ab2 > 0.000000000001)) {
                tSeg = clamp((dot((x - p0), ab) / ab2), 0.0, 1.0);
              }
              let closest = (p0 + (tSeg * ab));
              let diff = (x - closest);
              let dLen = length(diff);
              if ((dLen > 0.00000001)) {
                nrm = (diff / dLen);
                dist = (dLen - col.b.w);
              } else {
                nrm = vec3<f32>(0.0, 1.0, 0.0);
                dist = (0.0 - col.b.w);
              }
            } else {
              if ((kind == 3u)) {
                let rel = (x - col.a.xyz);
                let he = col.b.xyz;
                let qx = (abs(rel.x) - he.x);
                let qy = (abs(rel.y) - he.y);
                let qz = (abs(rel.z) - he.z);
                let ox = max(qx, 0.0);
                let oy = max(qy, 0.0);
                let oz = max(qz, 0.0);
                let outLen = sqrt((((ox * ox) + (oy * oy)) + (oz * oz)));
                let sx = select(-1.0, 1.0, (rel.x >= 0.0));
                let sy = select(-1.0, 1.0, (rel.y >= 0.0));
                let sz = select(-1.0, 1.0, (rel.z >= 0.0));
                if ((outLen > 0.00000001)) {
                  dist = (outLen - col.b.w);
                  nrm = (vec3<f32>((sx * ox), (sy * oy), (sz * oz)) / outLen);
                } else {
                  var bestQ = qx;
                  var bx = sx;
                  var by = 0.0;
                  var bz = 0.0;
                  if ((qy > bestQ)) {
                    bestQ = qy;
                    bx = 0.0;
                    by = sy;
                    bz = 0.0;
                  }
                  if ((qz > bestQ)) {
                    bestQ = qz;
                    bx = 0.0;
                    by = 0.0;
                    bz = sz;
                  }
                  dist = (bestQ - col.b.w);
                  nrm = vec3<f32>(bx, by, bz);
                }
              }
            }
          }
        }
        if ((dist < rc)) {
          let gap = (rc - dist);
          let normalMag = (((3.0 * kc) * gap) * gap);
          let gContact = ((0.0 - normalMag) * nrm);
          acc = (acc + gContact);
          if ((muF > 0.0)) {
            let uTan = (dxStep - (dot(dxStep, nrm) * nrm));
            let slip = length(uTan);
            var fScale = 0.0;
            if ((slip < eps)) {
              fScale = ((2.0 - (slip / eps)) / eps);
            } else {
              fScale = (1.0 / slip);
            }
            acc = (acc + (((muF * normalMag) * fScale) * uTan));
          }
        }
      }
    }
  }
  grad[bi] = (grad[bi] + acc.x);
  grad[(bi + 1u)] = (grad[(bi + 1u)] + acc.y);
  grad[(bi + 2u)] = (grad[(bi + 2u)] + acc.z);
}
`

// deformableSpatialHashInsertWGSL is the verbatim Elio WGSL for spatial_hash_insert (stage=broadphase, sha256=329108e42c33841dba0755c45e0260baba30bb13a6b73efbcbc8e1af04d79e36).
const deformableSpatialHashInsertWGSL = `struct SpatialHashParams {
  itemCount : u32,
  tableSize : u32,
  primKind : u32,
  phase : u32,
  invCellSize : f32,
  queryRadius : f32,
  maxCellsPerAxis : u32,
  _pad0 : u32,
};

@group(0) @binding(0) var<uniform> params : SpatialHashParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> tri_v : array<u32>;
@group(0) @binding(3) var<storage, read_write> cell_counts : array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> cell_offsets : array<u32>;
@group(0) @binding(5) var<storage, read_write> cell_entries : array<u32>;
@group(0) @binding(6) var<storage, read_write> cell_keys : array<u32>;
@group(0) @binding(7) var<storage, read_write> item_hash : array<u32>;

@compute @workgroup_size(64)
fn spatial_hash_insert(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.itemCount)) {
    return;
  }
  let ts = params.tableSize;
  if ((ts == 0u)) {
    return;
  }
  var bbMinX = 0.0;
  var bbMinY = 0.0;
  var bbMinZ = 0.0;
  var bbMaxX = 0.0;
  var bbMaxY = 0.0;
  var bbMaxZ = 0.0;
  if ((params.primKind == 0u)) {
    let b = (i * 3u);
    bbMinX = pos[b];
    bbMinY = pos[(b + 1u)];
    bbMinZ = pos[(b + 2u)];
    bbMaxX = bbMinX;
    bbMaxY = bbMinY;
    bbMaxZ = bbMinZ;
  } else {
    let tb = (i * 3u);
    let i0 = (tri_v[tb] * 3u);
    let i1 = (tri_v[(tb + 1u)] * 3u);
    let i2 = (tri_v[(tb + 2u)] * 3u);
    bbMinX = min(pos[i0], min(pos[i1], pos[i2]));
    bbMinY = min(pos[(i0 + 1u)], min(pos[(i1 + 1u)], pos[(i2 + 1u)]));
    bbMinZ = min(pos[(i0 + 2u)], min(pos[(i1 + 2u)], pos[(i2 + 2u)]));
    bbMaxX = max(pos[i0], max(pos[i1], pos[i2]));
    bbMaxY = max(pos[(i0 + 1u)], max(pos[(i1 + 1u)], pos[(i2 + 1u)]));
    bbMaxZ = max(pos[(i0 + 2u)], max(pos[(i1 + 2u)], pos[(i2 + 2u)]));
  }
  let rq = params.queryRadius;
  let invC = params.invCellSize;
  let minX = i32(floor(((bbMinX - rq) * invC)));
  let minY = i32(floor(((bbMinY - rq) * invC)));
  let minZ = i32(floor(((bbMinZ - rq) * invC)));
  var maxX = i32(floor(((bbMaxX + rq) * invC)));
  var maxY = i32(floor(((bbMaxY + rq) * invC)));
  var maxZ = i32(floor(((bbMaxZ + rq) * invC)));
  var spanCap : i32 = i32(params.maxCellsPerAxis);
  if ((spanCap < 1)) {
    spanCap = 1;
  }
  if ((maxX > ((minX + spanCap) - 1))) {
    maxX = ((minX + spanCap) - 1);
  }
  if ((maxY > ((minY + spanCap) - 1))) {
    maxY = ((minY + spanCap) - 1);
  }
  if ((maxZ > ((minZ + spanCap) - 1))) {
    maxZ = ((minZ + spanCap) - 1);
  }
  let px = (73856093u % ts);
  let py = (19349663u % ts);
  let pz = (83492791u % ts);
  if ((params.phase == 0u)) {
    let cx0 = i32(floor(((0.5 * (bbMinX + bbMaxX)) * invC)));
    let cy0 = i32(floor(((0.5 * (bbMinY + bbMaxY)) * invC)));
    let cz0 = i32(floor(((0.5 * (bbMinZ + bbMaxZ)) * invC)));
    let ux0 = u32((cx0 + 1048576));
    let uy0 = u32((cy0 + 1048576));
    let uz0 = u32((cz0 + 1048576));
    let h0 = ((((((ux0 % ts) * px) % ts) + (((uy0 % ts) * py) % ts)) + (((uz0 % ts) * pz) % ts)) % ts);
    item_hash[i] = h0;
  }
  for (var cz : i32 = minZ; (cz <= maxZ); cz = (cz + 1)) {
    let uz = u32((cz + 1048576));
    let hz = (((uz % ts) * pz) % ts);
    for (var cy : i32 = minY; (cy <= maxY); cy = (cy + 1)) {
      let uy = u32((cy + 1048576));
      let hy = (((uy % ts) * py) % ts);
      for (var cx : i32 = minX; (cx <= maxX); cx = (cx + 1)) {
        let ux = u32((cx + 1048576));
        let hx = (((ux % ts) * px) % ts);
        let h = (((hx + hy) + hz) % ts);
        if ((params.phase == 0u)) {
          let prevCnt = atomicAdd(&cell_counts[h], 1u);
          if ((prevCnt == 4294967295u)) {
            return;
          }
        } else {
          let slot = atomicAdd(&cell_counts[h], 1u);
          let dst = (cell_offsets[h] + slot);
          cell_entries[dst] = i;
          cell_keys[dst] = h;
        }
      }
    }
  }
}
`

// deformableSpatialHashCellRangeWGSL is the verbatim Elio WGSL for spatial_hash_cell_range (stage=broadphase, sha256=3938cc06c87a0e114a16aa83e8f949f2ee5c14262dd5adfa51d16318fcc58024).
const deformableSpatialHashCellRangeWGSL = `struct SpatialHashRangeParams {
  entryCount : u32,
  tableSize : u32,
  _pad0 : u32,
  _pad1 : u32,
};

@group(0) @binding(0) var<uniform> params : SpatialHashRangeParams;
@group(0) @binding(1) var<storage, read> cell_keys : array<u32>;
@group(0) @binding(2) var<storage, read_write> cell_start : array<u32>;
@group(0) @binding(3) var<storage, read_write> cell_end : array<u32>;

@compute @workgroup_size(64)
fn spatial_hash_cell_range(@builtin(global_invocation_id) gid : vec3<u32>) {
  let k = gid.x;
  if ((k >= params.entryCount)) {
    return;
  }
  let key = u32(cell_keys[k]);
  if ((key >= params.tableSize)) {
    return;
  }
  if ((k == 0u)) {
    cell_start[key] = 0u;
  } else {
    let prevKey = u32(cell_keys[(k - 1u)]);
    if ((prevKey != key)) {
      cell_start[key] = k;
    }
  }
  let nextIdx = (k + 1u);
  if ((nextIdx == params.entryCount)) {
    cell_end[key] = nextIdx;
  } else {
    let nextKey = u32(cell_keys[nextIdx]);
    if ((nextKey != key)) {
      cell_end[key] = nextIdx;
    }
  }
}
`

// deformableGradMeshContactWGSL is the verbatim Elio WGSL for grad_mesh_contact (stage=grad, sha256=b188a6dad2786bd896b9c007813dc54acd4bb0ebc77d56499ab8cd0e583fb97c).
const deformableGradMeshContactWGSL = `struct MeshContactParams {
  vertCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  kc : f32,
  muF : f32,
  rc : f32,
  frictionEps : f32,
};

@group(0) @binding(0) var<uniform> params : MeshContactParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> pos_prev : array<f32>;
@group(0) @binding(3) var<storage, read> contact_row_ptr : array<u32>;
@group(0) @binding(4) var<storage, read> contact_inc_idx : array<u32>;
@group(0) @binding(5) var<storage, read> contact_local_slot : array<u32>;
@group(0) @binding(6) var<storage, read> contact_v : array<u32>;
@group(0) @binding(7) var<storage, read> contact_kind : array<u32>;
@group(0) @binding(8) var<storage, read_write> grad : array<f32>;

@compute @workgroup_size(64)
fn grad_mesh_contact(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let start = contact_row_ptr[i];
  let end = contact_row_ptr[(i + 1u)];
  let eps = max(params.frictionEps, 0.00000001);
  var acc = vec3<f32>(0.0, 0.0, 0.0);
  for (var k : u32 = start; (k < end); k = (k + 1u)) {
    let c = contact_inc_idx[k];
    let slot = contact_local_slot[k];
    let kind = contact_kind[c];
    let cb = (c * 4u);
    let i0 = (contact_v[cb] * 3u);
    let i1 = (contact_v[(cb + 1u)] * 3u);
    let i2 = (contact_v[(cb + 2u)] * 3u);
    let i3 = (contact_v[(cb + 3u)] * 3u);
    let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
    let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
    let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
    let x3 = vec3<f32>(pos[i3], pos[(i3 + 1u)], pos[(i3 + 2u)]);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    var a3 = 0.0;
    var rVec = vec3<f32>(0.0, 0.0, 0.0);
    var fbNrm = vec3<f32>(0.0, 1.0, 0.0);
    if ((kind == 0u)) {
      let ab = (x2 - x1);
      let ac = (x3 - x1);
      let ap = (x0 - x1);
      let d1 = dot(ab, ap);
      let d2 = dot(ac, ap);
      var wa = 0.0;
      var wb = 0.0;
      var wc = 0.0;
      var done = false;
      if ((d1 <= 0.0)) {
        if ((d2 <= 0.0)) {
          wa = 1.0;
          done = true;
        }
      }
      if (!done) {
        let bp = (x0 - x2);
        let d3 = dot(ab, bp);
        let d4 = dot(ac, bp);
        if ((d3 >= 0.0)) {
          if ((d4 <= d3)) {
            wb = 1.0;
            done = true;
          }
        }
        if (!done) {
          let vc = ((d1 * d4) - (d3 * d2));
          if ((vc <= 0.0)) {
            if ((d1 >= 0.0)) {
              if ((d3 <= 0.0)) {
                let vAB = (d1 / max((d1 - d3), 0.000000000001));
                wa = (1.0 - vAB);
                wb = vAB;
                done = true;
              }
            }
          }
          if (!done) {
            let cp = (x0 - x3);
            let d5 = dot(ab, cp);
            let d6 = dot(ac, cp);
            if ((d6 >= 0.0)) {
              if ((d5 <= d6)) {
                wc = 1.0;
                done = true;
              }
            }
            if (!done) {
              let vb = ((d5 * d2) - (d1 * d6));
              if ((vb <= 0.0)) {
                if ((d2 >= 0.0)) {
                  if ((d6 <= 0.0)) {
                    let wAC = (d2 / max((d2 - d6), 0.000000000001));
                    wa = (1.0 - wAC);
                    wc = wAC;
                    done = true;
                  }
                }
              }
              if (!done) {
                let va = ((d3 * d6) - (d5 * d4));
                if ((va <= 0.0)) {
                  if (((d4 - d3) >= 0.0)) {
                    if (((d5 - d6) >= 0.0)) {
                      let wBC = ((d4 - d3) / max(((d4 - d3) + (d5 - d6)), 0.000000000001));
                      wb = (1.0 - wBC);
                      wc = wBC;
                      done = true;
                    }
                  }
                }
                if (!done) {
                  let denom = (1.0 / max(((va + vb) + vc), 0.000000000001));
                  wb = (vb * denom);
                  wc = (vc * denom);
                  wa = ((1.0 - wb) - wc);
                }
              }
            }
          }
        }
      }
      a0 = 1.0;
      a1 = (0.0 - wa);
      a2 = (0.0 - wb);
      a3 = (0.0 - wc);
      rVec = (x0 - (((wa * x1) + (wb * x2)) + (wc * x3)));
      let fnRaw = cross(ab, ac);
      let fnLen = length(fnRaw);
      if ((fnLen > 0.00000001)) {
        fbNrm = (fnRaw / fnLen);
      }
    } else {
      let ed1 = (x1 - x0);
      let ed2 = (x3 - x2);
      let rE = (x0 - x2);
      let aa = dot(ed1, ed1);
      let ee = dot(ed2, ed2);
      let ff = dot(ed2, rE);
      var sP = 0.0;
      var tP = 0.0;
      if ((aa <= 0.000000000001)) {
        if ((ee > 0.000000000001)) {
          tP = clamp((ff / ee), 0.0, 1.0);
        }
      } else {
        let cc = dot(ed1, rE);
        if ((ee <= 0.000000000001)) {
          sP = clamp(((0.0 - cc) / aa), 0.0, 1.0);
        } else {
          let bb = dot(ed1, ed2);
          let denom = ((aa * ee) - (bb * bb));
          if ((denom > 0.000000000001)) {
            sP = clamp((((bb * ff) - (cc * ee)) / denom), 0.0, 1.0);
          } else {
            sP = 0.0;
          }
          tP = (((bb * sP) + ff) / ee);
          if ((tP < 0.0)) {
            tP = 0.0;
            sP = clamp(((0.0 - cc) / aa), 0.0, 1.0);
          } else {
            if ((tP > 1.0)) {
              tP = 1.0;
              sP = clamp(((bb - cc) / aa), 0.0, 1.0);
            }
          }
        }
      }
      a0 = (1.0 - sP);
      a1 = sP;
      a2 = (0.0 - (1.0 - tP));
      a3 = (0.0 - tP);
      rVec = ((((1.0 - sP) * x0) + (sP * x1)) - (((1.0 - tP) * x2) + (tP * x3)));
      let enRaw = cross(ed1, ed2);
      let enLen = length(enRaw);
      if ((enLen > 0.00000001)) {
        fbNrm = (enRaw / enLen);
      }
    }
    let dist = length(rVec);
    if ((dist < params.rc)) {
      var nrm = fbNrm;
      if ((dist > 0.00000001)) {
        nrm = (rVec / dist);
      }
      var aSlot = a3;
      if ((slot == 0u)) {
        aSlot = a0;
      } else {
        if ((slot == 1u)) {
          aSlot = a1;
        } else {
          if ((slot == 2u)) {
            aSlot = a2;
          }
        }
      }
      let gap = (params.rc - dist);
      let normalMag = (((3.0 * params.kc) * gap) * gap);
      acc = (acc + ((0.0 - (normalMag * aSlot)) * nrm));
      if ((params.muF > 0.0)) {
        let dx0 = (x0 - vec3<f32>(pos_prev[i0], pos_prev[(i0 + 1u)], pos_prev[(i0 + 2u)]));
        let dx1 = (x1 - vec3<f32>(pos_prev[i1], pos_prev[(i1 + 1u)], pos_prev[(i1 + 2u)]));
        let dx2 = (x2 - vec3<f32>(pos_prev[i2], pos_prev[(i2 + 1u)], pos_prev[(i2 + 2u)]));
        let dx3 = (x3 - vec3<f32>(pos_prev[i3], pos_prev[(i3 + 1u)], pos_prev[(i3 + 2u)]));
        let dxRel = ((((a0 * dx0) + (a1 * dx1)) + (a2 * dx2)) + (a3 * dx3));
        let uTan = (dxRel - (dot(dxRel, nrm) * nrm));
        let slip = length(uTan);
        var fScale = 0.0;
        if ((slip < eps)) {
          fScale = ((2.0 - (slip / eps)) / eps);
        } else {
          fScale = (1.0 / slip);
        }
        acc = (acc + ((((params.muF * normalMag) * fScale) * aSlot) * uTan));
      }
    }
  }
  let bi = (i * 3u);
  grad[bi] = (grad[bi] + acc.x);
  grad[(bi + 1u)] = (grad[(bi + 1u)] + acc.y);
  grad[(bi + 2u)] = (grad[(bi + 2u)] + acc.z);
}
`

// deformableBuildContactPlanesWGSL is the verbatim Elio WGSL for build_contact_planes (stage=dat, sha256=e8a9f677aa2891eaa25a37f6b67bb8267c0bbf083044594f025cacf40ebc15f4).
const deformableBuildContactPlanesWGSL = `struct ContactPlaneParams {
  contactCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  queryRadius : f32,
  margin : f32,
  _pad3 : f32,
  _pad4 : f32,
};

@group(0) @binding(0) var<uniform> params : ContactPlaneParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> contact_v : array<u32>;
@group(0) @binding(3) var<storage, read> contact_kind : array<u32>;
@group(0) @binding(4) var<storage, read_write> contact_planes : array<vec4<f32>>;

@compute @workgroup_size(64)
fn build_contact_planes(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = gid.x;
  if ((c >= params.contactCount)) {
    return;
  }
  let kind = contact_kind[c];
  let cb = (c * 4u);
  let i0 = (contact_v[cb] * 3u);
  let i1 = (contact_v[(cb + 1u)] * 3u);
  let i2 = (contact_v[(cb + 2u)] * 3u);
  let i3 = (contact_v[(cb + 3u)] * 3u);
  let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
  let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
  let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
  let x3 = vec3<f32>(pos[i3], pos[(i3 + 1u)], pos[(i3 + 2u)]);
  var pA = x0;
  var pB = x1;
  if ((kind == 0u)) {
    let ab = (x2 - x1);
    let ac = (x3 - x1);
    let ap = (x0 - x1);
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    var wa = 0.0;
    var wb = 0.0;
    var wc = 0.0;
    var done = false;
    if ((d1 <= 0.0)) {
      if ((d2 <= 0.0)) {
        wa = 1.0;
        done = true;
      }
    }
    if (!done) {
      let bp = (x0 - x2);
      let d3 = dot(ab, bp);
      let d4 = dot(ac, bp);
      if ((d3 >= 0.0)) {
        if ((d4 <= d3)) {
          wb = 1.0;
          done = true;
        }
      }
      if (!done) {
        let vc = ((d1 * d4) - (d3 * d2));
        if ((vc <= 0.0)) {
          if ((d1 >= 0.0)) {
            if ((d3 <= 0.0)) {
              let vAB = (d1 / max((d1 - d3), 0.000000000001));
              wa = (1.0 - vAB);
              wb = vAB;
              done = true;
            }
          }
        }
        if (!done) {
          let cp = (x0 - x3);
          let d5 = dot(ab, cp);
          let d6 = dot(ac, cp);
          if ((d6 >= 0.0)) {
            if ((d5 <= d6)) {
              wc = 1.0;
              done = true;
            }
          }
          if (!done) {
            let vb = ((d5 * d2) - (d1 * d6));
            if ((vb <= 0.0)) {
              if ((d2 >= 0.0)) {
                if ((d6 <= 0.0)) {
                  let wAC = (d2 / max((d2 - d6), 0.000000000001));
                  wa = (1.0 - wAC);
                  wc = wAC;
                  done = true;
                }
              }
            }
            if (!done) {
              let va = ((d3 * d6) - (d5 * d4));
              if ((va <= 0.0)) {
                if (((d4 - d3) >= 0.0)) {
                  if (((d5 - d6) >= 0.0)) {
                    let wBC = ((d4 - d3) / max(((d4 - d3) + (d5 - d6)), 0.000000000001));
                    wb = (1.0 - wBC);
                    wc = wBC;
                    done = true;
                  }
                }
              }
              if (!done) {
                let denom = (1.0 / max(((va + vb) + vc), 0.000000000001));
                wb = (vb * denom);
                wc = (vc * denom);
                wa = ((1.0 - wb) - wc);
              }
            }
          }
        }
      }
    }
    pA = x0;
    pB = (((wa * x1) + (wb * x2)) + (wc * x3));
  } else {
    let ed1 = (x1 - x0);
    let ed2 = (x3 - x2);
    let rE = (x0 - x2);
    let aa = dot(ed1, ed1);
    let ee = dot(ed2, ed2);
    let ff = dot(ed2, rE);
    var sP = 0.0;
    var tP = 0.0;
    if ((aa <= 0.000000000001)) {
      if ((ee > 0.000000000001)) {
        tP = clamp((ff / ee), 0.0, 1.0);
      }
    } else {
      let cc = dot(ed1, rE);
      if ((ee <= 0.000000000001)) {
        sP = clamp(((0.0 - cc) / aa), 0.0, 1.0);
      } else {
        let bb = dot(ed1, ed2);
        let denom = ((aa * ee) - (bb * bb));
        if ((denom > 0.000000000001)) {
          sP = clamp((((bb * ff) - (cc * ee)) / denom), 0.0, 1.0);
        } else {
          sP = 0.0;
        }
        tP = (((bb * sP) + ff) / ee);
        if ((tP < 0.0)) {
          tP = 0.0;
          sP = clamp(((0.0 - cc) / aa), 0.0, 1.0);
        } else {
          if ((tP > 1.0)) {
            tP = 1.0;
            sP = clamp(((bb - cc) / aa), 0.0, 1.0);
          }
        }
      }
    }
    pA = (((1.0 - sP) * x0) + (sP * x1));
    pB = (((1.0 - tP) * x2) + (tP * x3));
  }
  let rVec = (pA - pB);
  let dist = length(rVec);
  let outBase = (c * 2u);
  if ((dist > 0.00000001)) {
    if ((dist < params.queryRadius)) {
      let n = (rVec / dist);
      let mid = (0.5 * (pA + pB));
      let offA = (dot(n, mid) + params.margin);
      let offB = ((0.0 - dot(n, mid)) + params.margin);
      contact_planes[outBase] = vec4<f32>(n.x, n.y, n.z, offA);
      contact_planes[(outBase + 1u)] = vec4<f32>((0.0 - n.x), (0.0 - n.y), (0.0 - n.z), offB);
      return;
    }
  }
  contact_planes[outBase] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  contact_planes[(outBase + 1u)] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
`

// deformableDATTruncateAndUpdateWGSL is the verbatim Elio WGSL for dat_truncate_and_update (stage=dat, sha256=8d3d2cba2977f8f1e156584d33b3d7f45f91d966819eb76ffdbb84406d61ca45).
const deformableDATTruncateAndUpdateWGSL = `struct DATParams {
  vertCount : u32,
  useAnchorLimit : u32,
  _pad0 : u32,
  _pad1 : u32,
  gamma : f32,
  queryRadius : f32,
  stepScale : f32,
  _pad2 : f32,
};

@group(0) @binding(0) var<uniform> params : DATParams;
@group(0) @binding(1) var<storage, read_write> pos : array<f32>;
@group(0) @binding(2) var<storage, read> pos_anchor : array<f32>;
@group(0) @binding(3) var<storage, read> dx_pred : array<f32>;
@group(0) @binding(4) var<storage, read> grad : array<f32>;
@group(0) @binding(5) var<storage, read> inv_mass : array<f32>;
@group(0) @binding(6) var<storage, read> plane_row_ptr : array<u32>;
@group(0) @binding(7) var<storage, read> planes : array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> grad_hist : array<f32>;
@group(0) @binding(9) var<storage, read_write> dx_hist : array<f32>;
@group(0) @binding(10) var<storage, read_write> vert_metrics : array<vec4<f32>>;

@compute @workgroup_size(64)
fn dat_truncate_and_update(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let b = (i * 3u);
  let hb = (i * 9u);
  let x = vec3<f32>(pos[b], pos[(b + 1u)], pos[(b + 2u)]);
  let xAnchor = vec3<f32>(pos_anchor[b], pos_anchor[(b + 1u)], pos_anchor[(b + 2u)]);
  let g = vec3<f32>(grad[b], grad[(b + 1u)], grad[(b + 2u)]);
  let im = inv_mass[i];
  if ((im <= 0.0)) {
    grad_hist[(hb + 6u)] = grad_hist[(hb + 3u)];
    grad_hist[(hb + 7u)] = grad_hist[(hb + 4u)];
    grad_hist[(hb + 8u)] = grad_hist[(hb + 5u)];
    grad_hist[(hb + 3u)] = grad_hist[hb];
    grad_hist[(hb + 4u)] = grad_hist[(hb + 1u)];
    grad_hist[(hb + 5u)] = grad_hist[(hb + 2u)];
    grad_hist[hb] = 0.0;
    grad_hist[(hb + 1u)] = 0.0;
    grad_hist[(hb + 2u)] = 0.0;
    dx_hist[(hb + 6u)] = dx_hist[(hb + 3u)];
    dx_hist[(hb + 7u)] = dx_hist[(hb + 4u)];
    dx_hist[(hb + 8u)] = dx_hist[(hb + 5u)];
    dx_hist[(hb + 3u)] = dx_hist[hb];
    dx_hist[(hb + 4u)] = dx_hist[(hb + 1u)];
    dx_hist[(hb + 5u)] = dx_hist[(hb + 2u)];
    dx_hist[hb] = 0.0;
    dx_hist[(hb + 1u)] = 0.0;
    dx_hist[(hb + 2u)] = 0.0;
    vert_metrics[i] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    return;
  }
  let dxCand = (params.stepScale * vec3<f32>(dx_pred[b], dx_pred[(b + 1u)], dx_pred[(b + 2u)]));
  let gamma = clamp(params.gamma, 0.01, 0.999);
  var alpha = 1.0;
  let pStart = plane_row_ptr[i];
  let pEnd = plane_row_ptr[(i + 1u)];
  for (var p : u32 = pStart; (p < pEnd); p = (p + 1u)) {
    let pl = planes[p];
    let n = pl.xyz;
    let nLen2 = dot(n, n);
    if ((nLen2 > 0.000000000001)) {
      let vn = dot(n, dxCand);
      if ((vn < -0.0000000001)) {
        let d0 = (dot(n, x) - pl.w);
        if ((d0 <= 0.0)) {
          alpha = 0.0;
        } else {
          let aPlane = ((gamma * d0) / (0.0 - vn));
          alpha = min(alpha, aPlane);
        }
      }
    }
  }
  if ((params.useAnchorLimit != 0u)) {
    if ((params.queryRadius > 0.0)) {
      let rAllow = ((0.5 * gamma) * params.queryRadius);
      let dA = (x - xAnchor);
      let candOffset = (dA + (alpha * dxCand));
      let candLen2 = dot(candOffset, candOffset);
      let rAllow2 = (rAllow * rAllow);
      if ((candLen2 > rAllow2)) {
        let qa = dot(dxCand, dxCand);
        if ((qa > 0.000000000001)) {
          let qb = dot(dA, dxCand);
          let qc = (dot(dA, dA) - rAllow2);
          if ((qc <= 0.0)) {
            let disc = max(((qb * qb) - (qa * qc)), 0.0);
            let tBall = (((0.0 - qb) + sqrt(disc)) / qa);
            alpha = min(alpha, max(tBall, 0.0));
          } else {
            if ((qb < 0.0)) {
              let tIn = ((0.0 - qb) / qa);
              alpha = min(alpha, max(tIn, 0.0));
            } else {
              alpha = 0.0;
            }
          }
        }
      }
    }
  }
  alpha = clamp(alpha, 0.0, 1.0);
  let dxActual = (alpha * dxCand);
  let xNew = (x + dxActual);
  pos[b] = xNew.x;
  pos[(b + 1u)] = xNew.y;
  pos[(b + 2u)] = xNew.z;
  grad_hist[(hb + 6u)] = grad_hist[(hb + 3u)];
  grad_hist[(hb + 7u)] = grad_hist[(hb + 4u)];
  grad_hist[(hb + 8u)] = grad_hist[(hb + 5u)];
  grad_hist[(hb + 3u)] = grad_hist[hb];
  grad_hist[(hb + 4u)] = grad_hist[(hb + 1u)];
  grad_hist[(hb + 5u)] = grad_hist[(hb + 2u)];
  grad_hist[hb] = g.x;
  grad_hist[(hb + 1u)] = g.y;
  grad_hist[(hb + 2u)] = g.z;
  dx_hist[(hb + 6u)] = dx_hist[(hb + 3u)];
  dx_hist[(hb + 7u)] = dx_hist[(hb + 4u)];
  dx_hist[(hb + 8u)] = dx_hist[(hb + 5u)];
  dx_hist[(hb + 3u)] = dx_hist[hb];
  dx_hist[(hb + 4u)] = dx_hist[(hb + 1u)];
  dx_hist[(hb + 5u)] = dx_hist[(hb + 2u)];
  dx_hist[hb] = dxActual.x;
  dx_hist[(hb + 1u)] = dxActual.y;
  dx_hist[(hb + 2u)] = dxActual.z;
  let anchorDisp = length((xNew - xAnchor));
  let dxActSq = dot(dxActual, dxActual);
  let dxCandSq = dot(dxCand, dxCand);
  let gradSq = dot(g, g);
  vert_metrics[i] = vec4<f32>(anchorDisp, dxActSq, dxCandSq, gradSq);
}
`

// deformableScaleStateReduceWGSL is the verbatim Elio WGSL for scale_state_reduce (stage=dat, sha256=07b1d7597369f8eaa97617caeeb963833abfcb473fe56651ea9113660d009e00).
const deformableScaleStateReduceWGSL = `struct ScaleReduceParams {
  vertCount : u32,
  resetScale : u32,
  _pad0 : u32,
  _pad1 : u32,
  minScale : f32,
  maxScale : f32,
  emaBeta : f32,
  _pad2 : f32,
};

@group(0) @binding(0) var<uniform> params : ScaleReduceParams;
@group(0) @binding(1) var<storage, read> vert_metrics : array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> scale_state : array<f32>;

var<workgroup> sMaxDisp : array<f32, 64>;
var<workgroup> sSumDx : array<f32, 64>;
var<workgroup> sSumPred : array<f32, 64>;
var<workgroup> sSumGrad : array<f32, 64>;

@compute @workgroup_size(64)
fn scale_state_reduce(@builtin(local_invocation_id) lid : vec3<u32>) {
  let tid = lid.x;
  var lMax = 0.0;
  var lDx = 0.0;
  var lPred = 0.0;
  var lGrad = 0.0;
  for (var i : u32 = tid; (i < params.vertCount); i = (i + 64u)) {
    let m = vert_metrics[i];
    lMax = max(lMax, m.x);
    lDx = (lDx + m.y);
    lPred = (lPred + m.z);
    lGrad = (lGrad + m.w);
  }
  sMaxDisp[tid] = lMax;
  sSumDx[tid] = lDx;
  sSumPred[tid] = lPred;
  sSumGrad[tid] = lGrad;
  workgroupBarrier();
  var stride : u32 = 32u;
  while ((stride > 0u)) {
    if ((tid < stride)) {
      let other = (tid + stride);
      sMaxDisp[tid] = max(sMaxDisp[tid], sMaxDisp[other]);
      sSumDx[tid] = (sSumDx[tid] + sSumDx[other]);
      sSumPred[tid] = (sSumPred[tid] + sSumPred[other]);
      sSumGrad[tid] = (sSumGrad[tid] + sSumGrad[other]);
    }
    workgroupBarrier();
    stride = (stride / 2u);
  }
  if ((tid == 0u)) {
    let denom = max((3.0 * f32(params.vertCount)), 1.0);
    let rmsGrad = sqrt((sSumGrad[0] / denom));
    let rmsDx = sqrt((sSumDx[0] / denom));
    let rmsPred = sqrt((sSumPred[0] / denom));
    var truncRatio = 1.0;
    if ((rmsPred > 0.00000001)) {
      truncRatio = clamp((rmsDx / rmsPred), 0.0, 1.0);
    }
    let lo = max(params.minScale, 0.000001);
    let hi = max(params.maxScale, lo);
    var sNext = clamp(rmsGrad, lo, hi);
    if ((params.resetScale == 0u)) {
      let sPrev = scale_state[0];
      let beta = clamp(params.emaBeta, 0.0, 1.0);
      let sBlend = (((1.0 - beta) * sPrev) + (beta * max(rmsGrad, lo)));
      sNext = clamp(sBlend, lo, hi);
    }
    scale_state[0] = sNext;
    scale_state[1] = rmsGrad;
    scale_state[2] = sMaxDisp[0];
    scale_state[3] = truncRatio;
  }
}
`

// deformableVelocityNormalUpdateWGSL is the verbatim Elio WGSL for velocity_normal_update (stage=update, sha256=1cce9aee6ad5ff2512895122043efff0dda71197af1bbddf11183478bf7eb1fc).
const deformableVelocityNormalUpdateWGSL = `struct VelNormalParams {
  vertCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  invDt : f32,
  _pad3 : f32,
  _pad4 : f32,
  _pad5 : f32,
};

@group(0) @binding(0) var<uniform> params : VelNormalParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> pos_prev : array<f32>;
@group(0) @binding(3) var<storage, read> tri_row_ptr : array<u32>;
@group(0) @binding(4) var<storage, read> tri_inc_idx : array<u32>;
@group(0) @binding(5) var<storage, read> tri_v : array<u32>;
@group(0) @binding(6) var<storage, read_write> vel : array<f32>;
@group(0) @binding(7) var<storage, read_write> normals : array<f32>;

@compute @workgroup_size(64)
fn velocity_normal_update(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let bi = (i * 3u);
  vel[bi] = ((pos[bi] - pos_prev[bi]) * params.invDt);
  vel[(bi + 1u)] = ((pos[(bi + 1u)] - pos_prev[(bi + 1u)]) * params.invDt);
  vel[(bi + 2u)] = ((pos[(bi + 2u)] - pos_prev[(bi + 2u)]) * params.invDt);
  let start = tri_row_ptr[i];
  let end = tri_row_ptr[(i + 1u)];
  var nAcc = vec3<f32>(0.0, 0.0, 0.0);
  for (var k : u32 = start; (k < end); k = (k + 1u)) {
    let t = tri_inc_idx[k];
    let tb = (t * 3u);
    let i0 = (tri_v[tb] * 3u);
    let i1 = (tri_v[(tb + 1u)] * 3u);
    let i2 = (tri_v[(tb + 2u)] * 3u);
    let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
    let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
    let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
    nAcc = (nAcc + cross((x1 - x0), (x2 - x0)));
  }
  let nLen = length(nAcc);
  var nUnit = vec3<f32>(0.0, 1.0, 0.0);
  if ((nLen > 0.00000001)) {
    nUnit = (nAcc / nLen);
  }
  normals[bi] = nUnit.x;
  normals[(bi + 1u)] = nUnit.y;
  normals[(bi + 2u)] = nUnit.z;
}
`

// deformableStrainWrinkleWGSL is the verbatim Elio WGSL for strain_wrinkle (stage=post, sha256=9ac1bc2fc2e28c159f1bf212cc9e4f61b182e5a4ce62442b6b93ea327a5a3e9a).
const deformableStrainWrinkleWGSL = `struct StrainWrinkleParams {
  vertCount : u32,
  _pad0 : u32,
  _pad1 : u32,
  _pad2 : u32,
  wrinkleGain : f32,
  stretchGain : f32,
  aoStrength : f32,
  invDt : f32,
};

@group(0) @binding(0) var<uniform> params : StrainWrinkleParams;
@group(0) @binding(1) var<storage, read> pos : array<f32>;
@group(0) @binding(2) var<storage, read> pos_prev : array<f32>;
@group(0) @binding(3) var<storage, read> normals : array<f32>;
@group(0) @binding(4) var<storage, read> tri_row_ptr : array<u32>;
@group(0) @binding(5) var<storage, read> tri_inc_idx : array<u32>;
@group(0) @binding(6) var<storage, read> tri_v : array<u32>;
@group(0) @binding(7) var<storage, read> tri_dm_inv : array<f32>;
@group(0) @binding(8) var<storage, read> csr_row_ptr : array<u32>;
@group(0) @binding(9) var<storage, read> csr_col_idx : array<u32>;
@group(0) @binding(10) var<storage, read_write> strain_ao : array<f32>;

@compute @workgroup_size(64)
fn strain_wrinkle(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if ((i >= params.vertCount)) {
    return;
  }
  let bi = (i * 3u);
  let xi = vec3<f32>(pos[bi], pos[(bi + 1u)], pos[(bi + 2u)]);
  let xp = vec3<f32>(pos_prev[bi], pos_prev[(bi + 1u)], pos_prev[(bi + 2u)]);
  let ni = vec3<f32>(normals[bi], normals[(bi + 1u)], normals[(bi + 2u)]);
  let tStart = tri_row_ptr[i];
  let tEnd = tri_row_ptr[(i + 1u)];
  var sigMinSum = 0.0;
  var sigMaxSum = 0.0;
  var triCount = 0.0;
  for (var k : u32 = tStart; (k < tEnd); k = (k + 1u)) {
    let t = tri_inc_idx[k];
    let tb = (t * 3u);
    let i0 = (tri_v[tb] * 3u);
    let i1 = (tri_v[(tb + 1u)] * 3u);
    let i2 = (tri_v[(tb + 2u)] * 3u);
    let x0 = vec3<f32>(pos[i0], pos[(i0 + 1u)], pos[(i0 + 2u)]);
    let x1 = vec3<f32>(pos[i1], pos[(i1 + 1u)], pos[(i1 + 2u)]);
    let x2 = vec3<f32>(pos[i2], pos[(i2 + 1u)], pos[(i2 + 2u)]);
    let e1 = (x1 - x0);
    let e2 = (x2 - x0);
    let db = (t * 4u);
    let b00 = tri_dm_inv[db];
    let b01 = tri_dm_inv[(db + 1u)];
    let b10 = tri_dm_inv[(db + 2u)];
    let b11 = tri_dm_inv[(db + 3u)];
    let dmNorm2 = ((((b00 * b00) + (b01 * b01)) + (b10 * b10)) + (b11 * b11));
    if ((dmNorm2 > 0.000000000001)) {
      let f0 = ((b00 * e1) + (b10 * e2));
      let f1 = ((b01 * e1) + (b11 * e2));
      let a = dot(f0, f0);
      let b = dot(f0, f1);
      let c = dot(f1, f1);
      let diff = (a - c);
      let disc = sqrt(max(((diff * diff) + ((4.0 * b) * b)), 0.0));
      let lamMin = max((0.5 * ((a + c) - disc)), 0.0);
      let lamMax = max((0.5 * ((a + c) + disc)), 0.0);
      sigMinSum = (sigMinSum + sqrt(lamMin));
      sigMaxSum = (sigMaxSum + sqrt(lamMax));
      triCount = (triCount + 1.0);
    }
  }
  var avgSigMin = 1.0;
  var avgSigMax = 1.0;
  if ((triCount > 0.0)) {
    avgSigMin = (sigMinSum / triCount);
    avgSigMax = (sigMaxSum / triCount);
  }
  let compression = clamp(((1.0 - avgSigMin) * params.wrinkleGain), 0.0, 1.0);
  let stretch = clamp(((avgSigMax - 1.0) * params.stretchGain), 0.0, 1.0);
  let nStart = csr_row_ptr[i];
  let nEnd = csr_row_ptr[(i + 1u)];
  var concSum = 0.0;
  var nbrCount = 0.0;
  for (var m : u32 = nStart; (m < nEnd); m = (m + 1u)) {
    let j = csr_col_idx[m];
    let bj = (j * 3u);
    let xj = vec3<f32>(pos[bj], pos[(bj + 1u)], pos[(bj + 2u)]);
    let nj = vec3<f32>(normals[bj], normals[(bj + 1u)], normals[(bj + 2u)]);
    let d = (xj - xi);
    let dLen = length(d);
    if ((dLen > 0.000001)) {
      let dir = (d / dLen);
      let elev = max(dot(dir, ni), 0.0);
      let nTurn = max((1.0 - dot(ni, nj)), 0.0);
      concSum = (concSum + (elev * (1.0 + (0.5 * nTurn))));
      nbrCount = (nbrCount + 1.0);
    }
  }
  var avgConc = 0.0;
  if ((nbrCount > 0.0)) {
    avgConc = (concSum / nbrCount);
  }
  let creaseAO = clamp((1.0 - (params.aoStrength * avgConc)), 0.2, 1.0);
  let speed = (length((xi - xp)) * params.invDt);
  let so = (i * 4u);
  strain_ao[so] = compression;
  strain_ao[(so + 1u)] = stretch;
  strain_ao[(so + 2u)] = creaseAO;
  strain_ao[(so + 3u)] = speed;
}
`
