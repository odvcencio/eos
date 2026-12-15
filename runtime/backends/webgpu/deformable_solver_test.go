package webgpu

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/nedo"
)

func resolveNagaPath() (string, error) {
	if p, err := exec.LookPath("naga"); err == nil {
		return p, nil
	}
	if home, err := os.UserHomeDir(); err == nil {
		cand := filepath.Join(home, ".cargo", "bin", "naga")
		if info, statErr := os.Stat(cand); statErr == nil && !info.IsDir() {
			return cand, nil
		}
	}
	return "", fmt.Errorf("naga not found on PATH or ~/.cargo/bin/naga")
}

func TestAll22DeformableTriadWGSLKernelsAndNagaValidation(t *testing.T) {
	wantElio := []string{
		"inertial_predict",
		"grad_inertial_external",
		"grad_triangle_membrane",
		"grad_hinge_bending_plastic",
		"grad_tetra_neohookean",
		"grad_analytical_contact",
		"spatial_hash_insert",
		"spatial_hash_cell_range",
		"grad_mesh_contact",
		"build_contact_planes",
		"dat_truncate_and_update",
		"scale_state_reduce",
		"velocity_normal_update",
		"strain_wrinkle",
	}

	elioKernels := DeformableWGSLKernels()
	if len(elioKernels) != len(wantElio) {
		t.Fatalf("DeformableWGSLKernels count = %d, want %d", len(elioKernels), len(wantElio))
	}
	wantHashes := DeformableWGSLSourceHashes()
	if len(wantHashes) != len(wantElio) {
		t.Fatalf("DeformableWGSLSourceHashes count = %d, want %d", len(wantHashes), len(wantElio))
	}
	bundleHasher := sha256.New()
	for i, k := range elioKernels {
		if k.Entry != wantElio[i] {
			t.Fatalf("elio kernel[%d].Entry = %q, want %q", i, k.Entry, wantElio[i])
		}
		got, ok := DeformableWGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() {
			t.Fatalf("DeformableWGSLKernelByEntry(%q) mismatch", k.Entry)
		}
		if k.SourceHash() != wantHashes[k.Entry] {
			t.Fatalf("kernel %s SHA-256 = %s, want %s", k.Entry, k.SourceHash(), wantHashes[k.Entry])
		}
		fmt.Fprintf(bundleHasher, "%s:%s\n", k.Entry, k.SourceHash())
	}
	if gotBundle := hex.EncodeToString(bundleHasher.Sum(nil)); gotBundle != DeformableWGSLBundleHash {
		t.Fatalf("DeformableWGSLBundleHash = %s, computed %s", DeformableWGSLBundleHash, gotBundle)
	}

	all := AllDeformableTriadWGSLKernels()
	if len(all) != 22 {
		t.Fatalf("AllDeformableTriadWGSLKernels count = %d, want 22 (8 NeDO + 14 Elio)", len(all))
	}
	allHashes := AllDeformableTriadWGSLSourceHashes()
	if len(allHashes) != 22 {
		t.Fatalf("AllDeformableTriadWGSLSourceHashes count = %d, want 22", len(allHashes))
	}

	nagaPath, nagaErr := resolveNagaPath()
	if nagaErr != nil {
		t.Fatalf("naga validator required for 21-kernel WGSL verification: %v", nagaErr)
	}
	tmpDir := t.TempDir()
	seen := make(map[string]bool, len(all))
	validated := 0

	for _, k := range all {
		if seen[k.Entry] {
			t.Fatalf("duplicate kernel entry %q in AllDeformableTriadWGSLKernels", k.Entry)
		}
		seen[k.Entry] = true
		got, ok := AllDeformableTriadWGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() {
			t.Fatalf("AllDeformableTriadWGSLKernelByEntry(%q) mismatch", k.Entry)
		}
		if allHashes[k.Entry] != k.SourceHash() {
			t.Fatalf("AllDeformableTriadWGSLSourceHashes[%q] mismatch", k.Entry)
		}
		wgTotal := k.WorkgroupSize[0] * k.WorkgroupSize[1] * k.WorkgroupSize[2]
		if wgTotal <= 0 || wgTotal > 256 {
			t.Fatalf("%s workgroup size %v exceeds WebGPU baseline limit 256", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@compute") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s source missing @compute or entry signature", k.Entry)
		}

		wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
		if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
			t.Fatalf("write %s: %v", wgslPath, err)
		}
		cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
		}
		validated++
	}
	if validated != 22 {
		t.Fatalf("validated %d kernels, want 22", validated)
	}
	t.Logf("naga (%s) validated %d/22 triad WGSL kernels (8 NeDO + 14 Elio deformable/DAT/strain) with --capabilities none --compact (0 errors)",
		nagaPath, validated)
}

func makeTestClothUpload(t *testing.T, rows, cols int) DeformableMeshUpload {
	t.Helper()
	n := rows * cols
	pos := make([]float32, 3*n)
	pinned := make([]bool, n)
	pinned[0] = true
	pinned[cols-1] = true
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			i := r*cols + c
			pos[i*3+0] = float32(c) / float32(cols-1)
			pos[i*3+1] = 1.0 - float32(r)/float32(rows-1)
			pos[i*3+2] = 0
		}
	}
	tris := make([]uint32, 0, (rows-1)*(cols-1)*6)
	for r := 0; r < rows-1; r++ {
		for c := 0; c < cols-1; c++ {
			i00 := uint32(r*cols + c)
			i01 := uint32(r*cols + c + 1)
			i10 := uint32((r+1)*cols + c)
			i11 := uint32((r+1)*cols + c + 1)
			tris = append(tris, i00, i10, i01, i01, i10, i11)
		}
	}
	mesh, err := nedo.NewClothMesh(pos, tris, pinned)
	if err != nil {
		t.Fatalf("NewClothMesh: %v", err)
	}
	mat := nedo.DefaultClothMaterial()
	mat.PlasticYieldAngle = 0.25
	mat.PlasticHardening = 0.2
	up, err := DeformableMeshUploadFromCloth(mesh, mat)
	if err != nil {
		t.Fatalf("DeformableMeshUploadFromCloth: %v", err)
	}
	return up
}

func makeTestTetUpload(t *testing.T) DeformableMeshUpload {
	t.Helper()
	pos := []float32{
		0, 0, 0,
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
	}
	tets := []uint32{0, 1, 2, 3}
	pinned := []bool{true, false, false, false}
	mesh, err := nedo.NewTetMesh(pos, tets, pinned)
	if err != nil {
		t.Fatalf("NewTetMesh: %v", err)
	}
	up, err := DeformableMeshUploadFromTet(mesh, nedo.DefaultTetMaterial())
	if err != nil {
		t.Fatalf("DeformableMeshUploadFromTet: %v", err)
	}
	return up
}

func TestDeformableUniformPackingZeroAlloc(t *testing.T) {
	sizes := []int{
		InertialPredictUniformBytes, GradInertialUniformBytes, TriMembraneUniformBytes,
		HingeBendingUniformBytes, TetNeoHookeanUniformBytes, AnalyticalContactUniformBytes,
		SpatialHashUniformBytes, SpatialHashRangeUniformBytes, MeshContactUniformBytes,
		ContactPlaneUniformBytes, DATUniformBytes, ScaleReduceUniformBytes, VelNormalUniformBytes,
		StrainWrinkleUniformBytes,
	}
	for i, sz := range sizes {
		if sz == 0 || sz%16 != 0 {
			t.Fatalf("uniform size[%d] = %d not positive multiple of 16", i, sz)
		}
	}

	cfg := nedo.DefaultConfig(nedo.CompactLatentDim)
	up := makeTestClothUpload(t, 6, 6)
	up.MaxContacts = 32
	cols := []nedo.ColliderRecord{
		nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0, 1000, 0.4, 0.02),
		nedo.NewSphereCollider([3]float32{0, 0.5, 0}, 0.25, 1000, 0.4, 0.02),
	}
	params := DeformableFrameParams{
		DT:            1.0 / 60.0,
		Substeps:      2,
		Iterations:    4,
		Wind:          [3]float32{1.5, 0.2, -0.8},
		Gravity:       [3]float32{0, -9.81, 0},
		ColliderBytes: nedo.MarshalCollidersBytes(cols),
		ColliderCount: uint32(len(cols)),
		EnableDAT:     true,
	}

	var pack DeformableFrameUniforms
	PackDeformableFrameUniforms(&pack, cfg, up, params)

	u32 := func(b []byte, slot int) uint32 { return binary.LittleEndian.Uint32(b[slot*4:]) }
	f32 := func(b []byte, slot int) float32 { return math.Float32frombits(u32(b, slot)) }

	subH := params.DT / float32(params.Substeps)
	if u32(pack.InertialPredict[:], 0) != up.NumVerts || u32(pack.InertialPredict[:], 1) != 1 {
		t.Fatalf("InertialPredict header mismatch: %d %d", u32(pack.InertialPredict[:], 0), u32(pack.InertialPredict[:], 1))
	}
	if math.Abs(float64(f32(pack.InertialPredict[:], 4)-subH)) > 1e-6 {
		t.Fatalf("InertialPredict dt = %g, want %g", f32(pack.InertialPredict[:], 4), subH)
	}
	if f32(pack.InertialPredict[:], 7) != -9.81 {
		t.Fatalf("InertialPredict gravityY = %g, want -9.81", f32(pack.InertialPredict[:], 7))
	}
	if f32(pack.GradInertial[:], 8) != 1.5 || f32(pack.GradInertial[:], 10) != -0.8 {
		t.Fatalf("GradInertial wind mismatch: %g %g", f32(pack.GradInertial[:], 8), f32(pack.GradInertial[:], 10))
	}
	if f32(pack.TriMembrane[:], 4) != up.Material.Mu || f32(pack.TriMembrane[:], 5) != up.Material.Lambda {
		t.Fatalf("TriMembrane mu/lam mismatch")
	}
	if u32(pack.HingeGrad[:], 1) != 0 || u32(pack.HingeCommit[:], 1) != 1 {
		t.Fatalf("Hinge commitMode mismatch: grad=%d commit=%d", u32(pack.HingeGrad[:], 1), u32(pack.HingeCommit[:], 1))
	}
	if f32(pack.HingeGrad[:], 5) != 0.25 || f32(pack.HingeGrad[:], 6) != 0.2 {
		t.Fatalf("Hinge plasticity uniforms mismatch")
	}
	if u32(pack.AnalyticalContact[:], 1) != 2 {
		t.Fatalf("AnalyticalContact colliderCount = %d, want 2", u32(pack.AnalyticalContact[:], 1))
	}
	if u32(pack.SpatialHashCount[:], 3) != 0 || u32(pack.SpatialHashScat[:], 3) != 1 {
		t.Fatalf("SpatialHash phase mismatch")
	}
	if u32(pack.DAT[:], 1) != 1 || f32(pack.DAT[:], 4) != 0.85 {
		t.Fatalf("DAT uniforms mismatch: useAnchor=%d gamma=%g", u32(pack.DAT[:], 1), f32(pack.DAT[:], 4))
	}
	if math.Abs(float64(f32(pack.VelNormal[:], 4)-1.0/subH)) > 1e-4 {
		t.Fatalf("VelNormal invDt = %g, want %g", f32(pack.VelNormal[:], 4), 1.0/subH)
	}
	if u32(pack.StrainWrinkle[:], 0) != up.NumVerts {
		t.Fatalf("StrainWrinkle vertCount = %d, want %d", u32(pack.StrainWrinkle[:], 0), up.NumVerts)
	}
	if f32(pack.StrainWrinkle[:], 4) != DefaultWrinkleGain ||
		f32(pack.StrainWrinkle[:], 5) != DefaultStretchGain ||
		f32(pack.StrainWrinkle[:], 6) != DefaultAOStrength {
		t.Fatalf("StrainWrinkle default gains = (%g, %g, %g), want (%g, %g, %g)",
			f32(pack.StrainWrinkle[:], 4), f32(pack.StrainWrinkle[:], 5), f32(pack.StrainWrinkle[:], 6),
			DefaultWrinkleGain, DefaultStretchGain, DefaultAOStrength)
	}
	if math.Abs(float64(f32(pack.StrainWrinkle[:], 7)-1.0/subH)) > 1e-4 {
		t.Fatalf("StrainWrinkle invDt = %g, want %g", f32(pack.StrainWrinkle[:], 7), 1.0/subH)
	}

	allocs := testing.AllocsPerRun(100, func() {
		PackDeformableFrameUniforms(&pack, cfg, up, params)
	})
	if allocs != 0 {
		t.Fatalf("PackDeformableFrameUniforms allocated %.1f times, want 0", allocs)
	}
}

func TestStrainWrinkleUniformsAndNeighborCSR(t *testing.T) {
	// 1. PackStrainWrinkleUniforms exact 32-byte layout + error check + 0 allocs/op.
	if err := PackStrainWrinkleUniforms(make([]byte, StrainWrinkleUniformBytes-1), 16, 1.5, 1.2, 0.85, 60.0); err == nil {
		t.Fatalf("expected error for short dst buffer")
	}
	var dst [StrainWrinkleUniformBytes]byte
	if err := PackStrainWrinkleUniforms(dst[:], 512, 1.5, 1.2, 0.85, 120.0); err != nil {
		t.Fatalf("PackStrainWrinkleUniforms: %v", err)
	}
	u32 := func(slot int) uint32 { return binary.LittleEndian.Uint32(dst[slot*4:]) }
	f32 := func(slot int) float32 { return math.Float32frombits(u32(slot)) }
	if u32(0) != 512 || u32(1) != 0 || u32(2) != 0 || u32(3) != 0 {
		t.Fatalf("unexpected header slots: %d %d %d %d", u32(0), u32(1), u32(2), u32(3))
	}
	if f32(4) != 1.5 || f32(5) != 1.2 || f32(6) != 0.85 || f32(7) != 120.0 {
		t.Fatalf("unexpected float slots: (%g, %g, %g, %g)", f32(4), f32(5), f32(6), f32(7))
	}
	allocs := testing.AllocsPerRun(200, func() {
		_ = PackStrainWrinkleUniforms(dst[:], 512, 1.5, 1.2, 0.85, 120.0)
	})
	if allocs != 0 {
		t.Fatalf("PackStrainWrinkleUniforms allocated %.1f times/op, want 0", allocs)
	}

	// 2. BuildVertexNeighborCSR determinism, sorting, deduplication, and parity with ClothMesh CSR.
	rowPtr, colIdx := BuildVertexNeighborCSR(4, [][3]uint32{
		{0, 2, 1},
		{1, 2, 3},
		{2, 0, 1}, // duplicate triangle
		{0, 0, 1}, // degenerate self-edge
	})
	wantRowPtr := []uint32{0, 2, 5, 8, 10}
	wantColIdx := []uint32{
		1, 2, // v0
		0, 2, 3, // v1
		0, 1, 3, // v2
		1, 2, // v3
	}
	if len(rowPtr) != len(wantRowPtr) || len(colIdx) != len(wantColIdx) {
		t.Fatalf("CSR lengths = (%d, %d), want (%d, %d)", len(rowPtr), len(colIdx), len(wantRowPtr), len(wantColIdx))
	}
	for i := range wantRowPtr {
		if rowPtr[i] != wantRowPtr[i] {
			t.Fatalf("rowPtr[%d] = %d, want %d", i, rowPtr[i], wantRowPtr[i])
		}
	}
	for i := range wantColIdx {
		if colIdx[i] != wantColIdx[i] {
			t.Fatalf("colIdx[%d] = %d, want %d", i, colIdx[i], wantColIdx[i])
		}
	}
	// Cross-check against cloth upload CSR on a 6x6 grid.
	clothUp := makeTestClothUpload(t, 6, 6)
	tris := make([][3]uint32, len(clothUp.Triangles)/3)
	for i := range tris {
		tris[i] = [3]uint32{clothUp.Triangles[i*3], clothUp.Triangles[i*3+1], clothUp.Triangles[i*3+2]}
	}
	gRow, gCol := BuildVertexNeighborCSR(int(clothUp.NumVerts), tris)
	if len(gRow) != len(clothUp.CSRRowPtr) || len(gCol) != len(clothUp.CSRColIdx) {
		t.Fatalf("grid CSR len mismatch: got (%d,%d) want (%d,%d)", len(gRow), len(gCol), len(clothUp.CSRRowPtr), len(clothUp.CSRColIdx))
	}
	for i := range gRow {
		if gRow[i] != clothUp.CSRRowPtr[i] {
			t.Fatalf("grid rowPtr[%d] = %d, want %d", i, gRow[i], clothUp.CSRRowPtr[i])
		}
	}
	for i := range gCol {
		if gCol[i] != clothUp.CSRColIdx[i] {
			t.Fatalf("grid colIdx[%d] = %d, want %d", i, gCol[i], clothUp.CSRColIdx[i])
		}
	}

	// 3. DeformableSolverConfig defaults (1.5, 1.2, 0.85) & custom overrides.
	defCfg := DefaultDeformableSolverConfig()
	if defCfg.WrinkleGain != 1.5 || defCfg.StretchGain != 1.2 || defCfg.AOStrength != 0.85 {
		t.Fatalf("unexpected default solver config: %+v", defCfg)
	}
	zeroCfg := (DeformableSolverConfig{}).WithDefaults()
	if zeroCfg != defCfg {
		t.Fatalf("WithDefaults() = %+v, want %+v", zeroCfg, defCfg)
	}

	// 4. PlanDeformableFrame includes velocity_normal_update + strain_wrinkle when triangles exist,
	//    and only velocity_normal_update when triangles are absent.
	nedoCfg := nedo.DefaultConfig(nedo.CompactLatentDim)
	framePlan, err := PlanDeformableFrame(nedoCfg, clothUp, DeformableFrameParams{DT: 1.0 / 60.0, Substeps: 2, Iterations: 2})
	if err != nil {
		t.Fatalf("PlanDeformableFrame(cloth): %v", err)
	}
	if !framePlan.HasStrainWrinkle || len(framePlan.PostPasses) != 2 {
		t.Fatalf("cloth framePlan HasStrainWrinkle=%v PostPasses=%d, want true and 2", framePlan.HasStrainWrinkle, len(framePlan.PostPasses))
	}
	if framePlan.PostPasses[0].Entry != "velocity_normal_update" || framePlan.PostPasses[1].Entry != "strain_wrinkle" {
		t.Fatalf("unexpected cloth PostPasses order: %+v", framePlan.PostPasses)
	}
	lastDisp := framePlan.Dispatches[len(framePlan.Dispatches)-1]
	if lastDisp.Entry != "strain_wrinkle" || lastDisp.Stage != "post" {
		t.Fatalf("last dispatch = %+v, want strain_wrinkle (stage=post)", lastDisp)
	}

	noTriUp := clothUp
	noTriUp.Triangles = nil
	noTriUp.TriRowPtr = nil
	noTriUp.TriIncIdx = nil
	noTriUp.TriLocalSlot = nil
	noTriUp.TriDmInv = nil
	noTriUp.TriArea = nil
	noTriPlan, err := PlanDeformableFrame(nedoCfg, noTriUp, DeformableFrameParams{DT: 1.0 / 60.0, Substeps: 1, Iterations: 2})
	if err != nil {
		t.Fatalf("PlanDeformableFrame(noTri): %v", err)
	}
	if noTriPlan.HasStrainWrinkle || len(noTriPlan.PostPasses) != 1 || noTriPlan.PostPasses[0].Entry != "velocity_normal_update" {
		t.Fatalf("no-triangle framePlan unexpected PostPasses: HasStrainWrinkle=%v PostPasses=%+v", noTriPlan.HasStrainWrinkle, noTriPlan.PostPasses)
	}

	// 5. SolverConfig propagation through NewDeformableGPUSolverWithConfig and RecordFrame.
	w, err := nedo.NewDeterministicWeights(nedoCfg, 1234)
	if err != nil {
		t.Fatal(err)
	}
	b := New()
	customCfg := DeformableSolverConfig{Iterations: 3, WrinkleGain: 2.25, StretchGain: 1.75, AOStrength: 0.65}
	solver, err := b.NewDeformableGPUSolverWithConfig(context.Background(), w, clothUp, customCfg)
	if err != nil {
		t.Fatalf("NewDeformableGPUSolverWithConfig: %v", err)
	}
	defer solver.Close()
	if got := solver.SolverConfig(); got != customCfg {
		t.Fatalf("SolverConfig() = %+v, want %+v", got, customCfg)
	}
	if err := solver.RecordFrame("enc", DeformableFrameParams{DT: 1.0 / 60.0, Substeps: 1}); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
		t.Fatalf("RecordFrame = %v, want ErrWebGPUDeviceUnavailable", err)
	}
	gotW := math.Float32frombits(binary.LittleEndian.Uint32(solver.gpu.uniformPack.StrainWrinkle[16:20]))
	gotS := math.Float32frombits(binary.LittleEndian.Uint32(solver.gpu.uniformPack.StrainWrinkle[20:24]))
	gotA := math.Float32frombits(binary.LittleEndian.Uint32(solver.gpu.uniformPack.StrainWrinkle[24:28]))
	if gotW != 2.25 || gotS != 1.75 || gotA != 0.65 {
		t.Fatalf("RecordFrame packed StrainWrinkle gains = (%g,%g,%g), want (2.25,1.75,0.65)", gotW, gotS, gotA)
	}
}

func TestDeformableDispatchPlanBoundsAndQualityLadder(t *testing.T) {
	cfg := nedo.DefaultConfig(nedo.DefaultLatentDim)
	clothUp := makeTestClothUpload(t, 8, 8)
	clothUp.MaxContacts = 16
	cols := []nedo.ColliderRecord{
		nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0, 1000, 0.4, 0.02),
	}
	params := DeformableFrameParams{
		DT:            1.0 / 60.0,
		Substeps:      2,
		Iterations:    3,
		Gravity:       [3]float32{0, -9.81, 0},
		ColliderBytes: nedo.MarshalCollidersBytes(cols),
		ColliderCount: 1,
		EnableDAT:     true,
	}

	plan, err := ComputeDeformableDispatchPlan(cfg, clothUp, params)
	if err != nil {
		t.Fatalf("ComputeDeformableDispatchPlan: %v", err)
	}
	if plan.NumVerts != 64 || plan.Substeps != 2 || plan.Iterations != 3 {
		t.Fatalf("unexpected plan header: %+v", plan)
	}
	// Verify every dispatch entry resolves to a valid WGSL triad kernel & respects WebGPU limits.
	seenStage := map[string]int{}
	for _, d := range plan.Dispatches {
		if _, ok := AllDeformableTriadWGSLKernelByEntry(d.Entry); !ok {
			t.Fatalf("dispatch references unknown WGSL entry %q", d.Entry)
		}
		for axis, wg := range d.Workgroups {
			if wg == 0 || wg > 65535 {
				t.Fatalf("%s axis %d workgroups=%d out of [1, 65535]", d.Entry, axis, wg)
			}
		}
		seenStage[d.Stage]++
	}
	for _, wantStage := range []string{"predict", "broadphase", "grad", "nedo", "dat", "update", "post"} {
		if seenStage[wantStage] == 0 {
			t.Fatalf("dispatch plan missing stage %q", wantStage)
		}
	}
	// 2 substeps * 3 iters * 8 NeDO dispatches = 48 NeDO dispatches.
	if seenStage["nedo"] != 2*3*8 {
		t.Fatalf("nedo dispatch count = %d, want 48", seenStage["nedo"])
	}
	if seenStage["post"] != 1 || len(plan.PostPasses) != 2 {
		t.Fatalf("expected 1 strain_wrinkle post dispatch and 2 PostPasses, got post=%d PostPasses=%d", seenStage["post"], len(plan.PostPasses))
	}

	// Verify QualityLadder SetIterations adapts dispatch count live without reallocating.
	w, err := nedo.NewDeterministicWeights(cfg, 99)
	if err != nil {
		t.Fatal(err)
	}
	b := New()
	solver, err := b.NewDeformableGPUSolver(context.Background(), w, clothUp)
	if err != nil {
		t.Fatalf("NewDeformableGPUSolver: %v", err)
	}
	defer solver.Close()

	if solver.Iterations() != DefaultDeformableIterations {
		t.Fatalf("initial Iterations() = %d, want %d", solver.Iterations(), DefaultDeformableIterations)
	}
	solver.SetIterations(-5)
	if solver.Iterations() != 0 {
		t.Fatalf("SetIterations(-5) -> %d, want 0", solver.Iterations())
	}
	pZero, err := solver.DispatchPlan(DeformableFrameParams{DT: 1.0 / 60.0, Substeps: 1})
	if err != nil {
		t.Fatalf("DispatchPlan(K=0): %v", err)
	}
	if len(pZero.Dispatches) != 3 {
		t.Fatalf("K=0 dispatch count = %d, want 3 (inertial_predict + velocity_normal_update + strain_wrinkle)", len(pZero.Dispatches))
	}

	solver.SetIterations(2)
	pTwo, err := solver.DispatchPlan(DeformableFrameParams{DT: 1.0 / 60.0, Substeps: 1})
	if err != nil {
		t.Fatalf("DispatchPlan(K=2): %v", err)
	}
	solver.SetIterations(6)
	pSix, err := solver.DispatchPlan(DeformableFrameParams{DT: 1.0 / 60.0, Substeps: 1})
	if err != nil {
		t.Fatalf("DispatchPlan(K=6): %v", err)
	}
	if len(pSix.Dispatches) <= len(pTwo.Dispatches) {
		t.Fatalf("expected K=6 dispatches (%d) > K=2 dispatches (%d)", len(pSix.Dispatches), len(pTwo.Dispatches))
	}
}

func TestDeformableGPUSolverHostContract(t *testing.T) {
	b := New()
	b.SetExternalDevice("fake-gosx-device")

	uploads := []struct {
		name string
		up   DeformableMeshUpload
		dim  int
	}{
		{"cloth_H32", makeTestClothUpload(t, 6, 6), nedo.CompactLatentDim},
		{"tet_H96", makeTestTetUpload(t), nedo.DefaultLatentDim},
	}

	for _, tc := range uploads {
		t.Run(tc.name, func(t *testing.T) {
			cfg := nedo.DefaultConfig(tc.dim)
			w, err := nedo.NewDeterministicWeights(cfg, uint64(10+tc.dim))
			if err != nil {
				t.Fatal(err)
			}

			// Nil weights rejected.
			if _, err := b.NewDeformableGPUSolver(context.Background(), nil, tc.up); err == nil {
				t.Fatalf("expected error for nil weights")
			}

			solver, err := b.NewDeformableGPUSolver(context.Background(), w, tc.up)
			if err != nil {
				t.Fatalf("NewDeformableGPUSolver: %v", err)
			}
			if solver.NumVerts() != tc.up.NumVerts {
				t.Fatalf("NumVerts = %d, want %d", solver.NumVerts(), tc.up.NumVerts)
			}
			if solver.HasDevice() || solver.HasStrainWrinkle() || solver.CompiledPipelineCount() != 0 {
				t.Fatalf("expected host stub HasDevice=false HasStrainWrinkle=false CompiledPipelineCount=0")
			}
			if solver.PositionsBuffer() != nil || solver.NormalsBuffer() != nil ||
				solver.PrevPositionsBuffer() != nil || solver.StrainAOBuffer() != nil {
				t.Fatalf("expected nil GPU buffer handles on host build")
			}
			if solver.NeDOSession() == nil {
				t.Fatalf("expected embedded NeDOSession to be non-nil")
			}
			mem := solver.MemoryLayout()
			if mem.TotalBytes() == 0 || mem.NeDOBytes == 0 || mem.VertexBytes == 0 || mem.UniformBytes == 0 {
				t.Fatalf("unexpected zero memory layout fields: %+v", mem)
			}

			// Validation errors must surface before ErrWebGPUDeviceUnavailable.
			if err := solver.RecordFrame(nil, DeformableFrameParams{DT: 1.0 / 60.0}); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected nil-encoder validation error, got %v", err)
			}
			if err := solver.RecordFrame("enc", DeformableFrameParams{DT: -1}); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected negative-DT validation error, got %v", err)
			}
			if err := solver.RecordFrame("enc", DeformableFrameParams{DT: 1.0 / 60.0, ColliderCount: 2, ColliderBytes: make([]byte, 16)}); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected short ColliderBytes validation error, got %v", err)
			}

			// Valid call on host returns ErrWebGPUDeviceUnavailable cleanly.
			cols := []nedo.ColliderRecord{nedo.NewPlaneCollider([3]float32{0, 1, 0}, 0, 1000, 0.4, 0.02)}
			validParams := DeformableFrameParams{
				DT:            1.0 / 60.0,
				Substeps:      1,
				Iterations:    4,
				Gravity:       [3]float32{0, -9.81, 0},
				ColliderBytes: nedo.MarshalCollidersBytes(cols),
				ColliderCount: 1,
				EnableDAT:     true,
			}
			if err := solver.RecordFrame("enc", validParams); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("RecordFrame on host = %v, want ErrWebGPUDeviceUnavailable", err)
			}

			solver.Close()
			if err := solver.RecordFrame("enc", validParams); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected closed-solver error, got %v", err)
			}
		})
	}
}
