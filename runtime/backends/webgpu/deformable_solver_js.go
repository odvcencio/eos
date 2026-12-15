//go:build js && wasm

package webgpu

import (
	"context"
	"fmt"
	"syscall/js"

	"m31labs.dev/eos/runtime/nedo"
)

type deformableGPUResources struct {
	runtime *deviceRuntime

	// Up to 14 compiled Elio deformable WGSL compute pipelines
	// (NeDOResidentSession owns the other 8 => up to 22 total).
	// Pipeline 13 (strain_wrinkle) is compiled when device.limits.maxStorageBuffersPerShaderStage >= 10.
	pipelines           [14]js.Value
	strainWrinkleActive bool

	// Persistent STORAGE | VERTEX buffers directly bindable as GoSX RoleVertex streams.
	posBuf      js.Value
	normalsBuf  js.Value
	posPrevBuf  js.Value
	strainAOBuf js.Value

	// Persistent per-vertex simulation state buffers.
	velBuf          js.Value
	velPrevBuf      js.Value
	posYBuf         js.Value
	posAnchorBuf    js.Value
	gradBuf         js.Value
	dxPredBuf       js.Value
	invMassBuf      js.Value
	targetPosBuf    js.Value
	targetWeightBuf js.Value

	// Persistent NeDO + DAT history & reduction buffers.
	csrRowPtrBuf   js.Value
	csrColIdxBuf   js.Value
	gradHistBuf    js.Value
	dxHistBuf      js.Value
	scaleStateBuf  js.Value
	vertMetricsBuf js.Value

	// Static triangle, hinge, and tet CSR + rest-geometry buffers.
	triRowPtrBuf      js.Value
	triIncIdxBuf      js.Value
	triLocalSlotBuf   js.Value
	triVBuf           js.Value
	triDmInvBuf       js.Value
	triAreaBuf        js.Value
	hingeRowPtrBuf    js.Value
	hingeIncIdxBuf    js.Value
	hingeLocalSlotBuf js.Value
	hingeVBuf         js.Value
	hingeWeightBuf    js.Value
	hingeStateBuf     js.Value
	tetRowPtrBuf      js.Value
	tetIncIdxBuf      js.Value
	tetLocalSlotBuf   js.Value
	tetVBuf           js.Value
	tetDmInvBuf       js.Value
	tetVolBuf         js.Value

	// Analytical collider & Tier 2 spatial hash / contact plane buffers.
	collidersBuf        js.Value
	collidersCapBytes   int
	cellCountsBuf       js.Value
	cellOffsetsBuf      js.Value
	cellEntriesBuf      js.Value
	cellKeysBuf         js.Value
	itemHashBuf         js.Value
	cellStartBuf        js.Value
	cellEndBuf          js.Value
	contactRowPtrBuf    js.Value
	contactIncIdxBuf    js.Value
	contactLocalSlotBuf js.Value
	contactVBuf         js.Value
	contactKindBuf      js.Value
	planeRowPtrBuf      js.Value
	contactPlanesBuf    js.Value

	// Dedicated per-stage uniform buffers (zero clobbering across substeps/iterations).
	uInertial        js.Value
	uGradInertial    js.Value
	uTriMembrane     js.Value
	uHingeGrad       js.Value
	uHingeCommit     js.Value
	uTet             js.Value
	uAnalytical      js.Value
	uSpatialCount    js.Value
	uSpatialScatter  js.Value
	uSpatialRange    js.Value
	uMeshContact     js.Value
	uContactPlanes   js.Value
	uDAT             js.Value
	uScaleReduce     js.Value
	uVelNormal       js.Value
	uStrainWrinkle   js.Value

	// Pre-built bind groups (zero per-frame JS allocations).
	bgInertial       js.Value
	bgGradInertial   js.Value
	bgTriMembrane    js.Value
	bgHingeGrad      js.Value
	bgHingeCommit    js.Value
	bgTet            js.Value
	bgAnalytical     js.Value
	bgSpatialCount   js.Value
	bgSpatialScatter js.Value
	bgSpatialRange   js.Value
	bgMeshContact    js.Value
	bgContactPlanes  js.Value
	bgDAT            js.Value
	bgScaleReduce    js.Value
	bgVelNormal      js.Value
	bgStrainWrinkle  js.Value

	nedoBufs NeDOResidentBuffers

	// Reusable host+JS staging views for zero-alloc uniform writes.
	uniformPack DeformableFrameUniforms
	jsU48       js.Value
	jsU32       js.Value
	jsU16       js.Value
}

func (s *DeformableGPUSolver) initGPU(ctx context.Context, externalDevice any) error {
	var rt *deviceRuntime
	var err error
	if externalDevice != nil {
		rt, err = adoptDeviceRuntime(externalDevice)
	} else {
		rt, err = newDeviceRuntime(ctx)
	}
	if err != nil {
		return err
	}
	if rt == nil || !rt.device.Truthy() {
		return ErrWebGPUDeviceUnavailable
	}
	s.gpu.runtime = rt
	dev := rt.device

	// Check WebGPU device storage buffer limit before compiling strain_wrinkle
	// (which binds 10 storage buffers, above WebGPU's baseline minimum of 8).
	maxStorageBuffers := 8
	if limits := dev.Get("limits"); limits.Truthy() {
		if v := limits.Get("maxStorageBuffersPerShaderStage"); v.Type() == js.TypeNumber {
			maxStorageBuffers = v.Int()
		}
	}

	// Compile Elio deformable WGSL kernels once (NeDOResidentSession compiled the other 8).
	kernels := DeformableWGSLKernels()
	if len(kernels) != len(s.gpu.pipelines) {
		return fmt.Errorf("webgpu deformable: expected %d WGSL kernels, got %d", len(s.gpu.pipelines), len(kernels))
	}
	s.gpu.strainWrinkleActive = false
	for i, k := range kernels {
		if k.Entry == "strain_wrinkle" && maxStorageBuffers < 10 {
			// Gracefully skip strain_wrinkle on devices limited to < 10 storage buffers per stage;
			// strainAOBuf stays initialized to rest [0, 0, 1, 0] without failing solver creation.
			continue
		}
		module := dev.Call("createShaderModule", map[string]any{
			"label": k.Entry,
			"code":  k.Source,
		})
		promise := dev.Call("createComputePipelineAsync", map[string]any{
			"label":  k.Entry,
			"layout": "auto",
			"compute": map[string]any{
				"module":     module,
				"entryPoint": k.Entry,
			},
		})
		pipe, pipeErr := awaitPromise(ctx, promise)
		if pipeErr != nil {
			if k.Entry == "strain_wrinkle" {
				continue
			}
			return fmt.Errorf("webgpu deformable: compile pipeline %s: %w", k.Entry, pipeErr)
		}
		s.gpu.pipelines[i] = pipe
		if k.Entry == "strain_wrinkle" {
			s.gpu.strainWrinkleActive = true
		}
	}

	m := s.mesh
	n := int(m.NumVerts)
	kHis := s.cfg.KHis
	if kHis < 3 {
		kHis = 3
	}

	usageVertexStorage := gpuBufferUsage("STORAGE", "VERTEX", "COPY_DST", "COPY_SRC")
	usageStorageRW := gpuBufferUsage("STORAGE", "COPY_DST", "COPY_SRC")
	usageUniform := gpuBufferUsage("UNIFORM", "COPY_DST")

	makeZeroBuf := func(label string, byteSize, usage int) js.Value {
		return dev.Call("createBuffer", map[string]any{
			"label": label,
			"size":  align4(maxInt(byteSize, 4)),
			"usage": usage,
		})
	}
	makeF32Buf := func(label string, vals []float32, usage int) js.Value {
		if len(vals) == 0 {
			vals = []float32{0}
		}
		data := float32Bytes(vals)
		buf := makeZeroBuf(label, len(data), usage)
		u8 := js.Global().Get("Uint8Array").New(len(data))
		js.CopyBytesToJS(u8, data)
		rt.queue.Call("writeBuffer", buf, 0, u8)
		return buf
	}
	makeU32Buf := func(label string, vals []uint32, usage int) js.Value {
		if len(vals) == 0 {
			vals = []uint32{0}
		}
		data := uint32Bytes(vals...)
		buf := makeZeroBuf(label, len(data), usage)
		u8 := js.Global().Get("Uint8Array").New(len(data))
		js.CopyBytesToJS(u8, data)
		rt.queue.Call("writeBuffer", buf, 0, u8)
		return buf
	}

	// Build initial normals and inverse masses if omitted.
	initNormals := m.Normals
	if len(initNormals) != 3*n {
		initNormals = make([]float32, 3*n)
		for i := 0; i < n; i++ {
			initNormals[i*3+1] = 1.0
		}
	}
	initInvMass := m.InvMass
	if len(initInvMass) != n {
		initInvMass = make([]float32, n)
		for i := 0; i < n; i++ {
			if i < len(m.Pinned) && m.Pinned[i] {
				initInvMass[i] = 0
			} else {
				initInvMass[i] = 1.0
			}
		}
	}

	// STORAGE | VERTEX | COPY_DST | COPY_SRC buffers directly bindable by GoSX as RoleVertex streams.
	s.gpu.posBuf = makeF32Buf("deformable_pos", m.Positions, usageVertexStorage)
	s.gpu.normalsBuf = makeF32Buf("deformable_normals", initNormals, usageVertexStorage)
	s.gpu.posPrevBuf = makeF32Buf("deformable_pos_prev", m.Positions, usageVertexStorage)

	// Initialize optical strain_ao stream to rest state [compression=0, stretch=0, creaseAO=1, speed=0].
	initStrainAO := make([]float32, 4*n)
	for i := 0; i < n; i++ {
		initStrainAO[i*4+2] = 1.0
	}
	s.gpu.strainAOBuf = makeF32Buf("deformable_strain_ao", initStrainAO, usageVertexStorage)

	vert3Bytes := 3 * n * 4
	s.gpu.velBuf = makeZeroBuf("deformable_vel", vert3Bytes, usageStorageRW)
	s.gpu.velPrevBuf = makeZeroBuf("deformable_vel_prev", vert3Bytes, usageStorageRW)
	s.gpu.posYBuf = makeF32Buf("deformable_pos_y", m.Positions, usageStorageRW)
	s.gpu.posAnchorBuf = makeF32Buf("deformable_pos_anchor", m.Positions, usageStorageRW)
	s.gpu.gradBuf = makeZeroBuf("deformable_grad", vert3Bytes, usageStorageRW)
	s.gpu.dxPredBuf = makeZeroBuf("deformable_dx_pred", vert3Bytes, usageStorageRW)
	s.gpu.invMassBuf = makeF32Buf("deformable_inv_mass", initInvMass, usageStorageRW)

	targetPos := m.TargetPos
	if len(targetPos) != 3*n {
		targetPos = m.Positions
	}
	targetWeight := m.TargetWeight
	if len(targetWeight) != n {
		targetWeight = make([]float32, n)
	}
	s.gpu.targetPosBuf = makeF32Buf("deformable_target_pos", targetPos, usageStorageRW)
	s.gpu.targetWeightBuf = makeF32Buf("deformable_target_weight", targetWeight, usageStorageRW)

	// 1-ring CSR + NeDO/DAT history + scale_state + per-vertex metrics.
	csrRowPtr := m.CSRRowPtr
	csrColIdx := m.CSRColIdx
	if len(csrRowPtr) != n+1 && len(m.Triangles) > 0 {
		tris := make([][3]uint32, len(m.Triangles)/3)
		for t := range tris {
			tris[t] = [3]uint32{m.Triangles[t*3], m.Triangles[t*3+1], m.Triangles[t*3+2]}
		}
		csrRowPtr, csrColIdx = BuildVertexNeighborCSR(n, tris)
	}
	s.gpu.csrRowPtrBuf = makeU32Buf("deformable_csr_row_ptr", csrRowPtr, usageStorageRW)
	s.gpu.csrColIdxBuf = makeU32Buf("deformable_csr_col_idx", csrColIdx, usageStorageRW)
	histBytes := kHis * 3 * n * 4
	s.gpu.gradHistBuf = makeZeroBuf("deformable_grad_hist", histBytes, usageStorageRW)
	s.gpu.dxHistBuf = makeZeroBuf("deformable_dx_hist", histBytes, usageStorageRW)
	s.gpu.scaleStateBuf = makeF32Buf("deformable_scale_state", []float32{s.cfg.ScaleInit, 1.0, 0.0, s.cfg.ScaleInit}, usageStorageRW)
	s.gpu.vertMetricsBuf = makeZeroBuf("deformable_vert_metrics", n*16, usageStorageRW)

	// Triangle, hinge, and tet CSR buffers (non-zero dummy minimum if unused).
	triRowPtr := m.TriRowPtr
	if len(triRowPtr) != n+1 {
		triRowPtr = make([]uint32, n+1)
	}
	triDmInv := m.TriDmInv
	if tCount := len(m.Triangles) / 3; tCount > 0 && len(triDmInv) < 4*tCount {
		triDmInv = make([]float32, 4*tCount)
	}
	s.gpu.triRowPtrBuf = makeU32Buf("deformable_tri_row_ptr", triRowPtr, usageStorageRW)
	s.gpu.triIncIdxBuf = makeU32Buf("deformable_tri_inc_idx", m.TriIncIdx, usageStorageRW)
	s.gpu.triLocalSlotBuf = makeU32Buf("deformable_tri_local_slot", m.TriLocalSlot, usageStorageRW)
	s.gpu.triVBuf = makeU32Buf("deformable_tri_v", m.Triangles, usageStorageRW)
	s.gpu.triDmInvBuf = makeF32Buf("deformable_tri_dm_inv", triDmInv, usageStorageRW)
	s.gpu.triAreaBuf = makeF32Buf("deformable_tri_area", m.TriArea, usageStorageRW)

	hingeRowPtr := m.HingeRowPtr
	if len(hingeRowPtr) != n+1 {
		hingeRowPtr = make([]uint32, n+1)
	}
	hingeState := m.HingeState
	if len(hingeState) == 0 {
		hingeState = make([]float32, 4)
	}
	s.gpu.hingeRowPtrBuf = makeU32Buf("deformable_hinge_row_ptr", hingeRowPtr, usageStorageRW)
	s.gpu.hingeIncIdxBuf = makeU32Buf("deformable_hinge_inc_idx", m.HingeIncIdx, usageStorageRW)
	s.gpu.hingeLocalSlotBuf = makeU32Buf("deformable_hinge_local_slot", m.HingeLocalSlot, usageStorageRW)
	s.gpu.hingeVBuf = makeU32Buf("deformable_hinge_v", m.HingeVerts, usageStorageRW)
	s.gpu.hingeWeightBuf = makeF32Buf("deformable_hinge_weight", m.HingeWeight, usageStorageRW)
	s.gpu.hingeStateBuf = makeF32Buf("deformable_hinge_state", hingeState, usageStorageRW)

	tetRowPtr := m.TetRowPtr
	if len(tetRowPtr) != n+1 {
		tetRowPtr = make([]uint32, n+1)
	}
	s.gpu.tetRowPtrBuf = makeU32Buf("deformable_tet_row_ptr", tetRowPtr, usageStorageRW)
	s.gpu.tetIncIdxBuf = makeU32Buf("deformable_tet_inc_idx", m.TetIncIdx, usageStorageRW)
	s.gpu.tetLocalSlotBuf = makeU32Buf("deformable_tet_local_slot", m.TetLocalSlot, usageStorageRW)
	s.gpu.tetVBuf = makeU32Buf("deformable_tet_v", m.Tets, usageStorageRW)
	s.gpu.tetDmInvBuf = makeF32Buf("deformable_tet_dm_inv", m.TetDmInv, usageStorageRW)
	s.gpu.tetVolBuf = makeF32Buf("deformable_tet_vol", m.TetVol, usageStorageRW)

	// Analytical collider buffer (48 bytes per record).
	colCapBytes := int(m.EffectiveMaxColliders()) * nedo.ColliderRecordBytes
	s.gpu.collidersBuf = makeZeroBuf("deformable_colliders", colCapBytes, usageStorageRW)
	s.gpu.collidersCapBytes = colCapBytes

	// Spatial hash & Tier 2 contact/plane buffers.
	tableSz := int(m.EffectiveSpatialHashTableSize())
	maxContacts := int(m.MaxContacts)
	if maxContacts < 1 {
		maxContacts = 1
	}
	s.gpu.cellCountsBuf = makeZeroBuf("deformable_cell_counts", tableSz*4, usageStorageRW)
	s.gpu.cellOffsetsBuf = makeZeroBuf("deformable_cell_offsets", tableSz*4, usageStorageRW)
	s.gpu.cellEntriesBuf = makeZeroBuf("deformable_cell_entries", maxInt(n*4, 4)*4, usageStorageRW)
	s.gpu.cellKeysBuf = makeZeroBuf("deformable_cell_keys", maxInt(n*4, 4)*4, usageStorageRW)
	s.gpu.itemHashBuf = makeZeroBuf("deformable_item_hash", n*4, usageStorageRW)
	s.gpu.cellStartBuf = makeZeroBuf("deformable_cell_start", tableSz*4, usageStorageRW)
	s.gpu.cellEndBuf = makeZeroBuf("deformable_cell_end", tableSz*4, usageStorageRW)

	s.gpu.contactRowPtrBuf = makeZeroBuf("deformable_contact_row_ptr", (n+1)*4, usageStorageRW)
	s.gpu.contactIncIdxBuf = makeZeroBuf("deformable_contact_inc_idx", maxContacts*4*4, usageStorageRW)
	s.gpu.contactLocalSlotBuf = makeZeroBuf("deformable_contact_local_slot", maxContacts*4*4, usageStorageRW)
	s.gpu.contactVBuf = makeZeroBuf("deformable_contact_v", maxContacts*4*4, usageStorageRW)
	s.gpu.contactKindBuf = makeZeroBuf("deformable_contact_kind", maxContacts*4, usageStorageRW)
	s.gpu.planeRowPtrBuf = makeZeroBuf("deformable_plane_row_ptr", (n+1)*4, usageStorageRW)
	s.gpu.contactPlanesBuf = makeZeroBuf("deformable_contact_planes", maxContacts*2*16, usageStorageRW)

	// Dedicated per-stage uniform buffers.
	s.gpu.uInertial = makeZeroBuf("u_inertial_predict", InertialPredictUniformBytes, usageUniform)
	s.gpu.uGradInertial = makeZeroBuf("u_grad_inertial", GradInertialUniformBytes, usageUniform)
	s.gpu.uTriMembrane = makeZeroBuf("u_tri_membrane", TriMembraneUniformBytes, usageUniform)
	s.gpu.uHingeGrad = makeZeroBuf("u_hinge_grad", HingeBendingUniformBytes, usageUniform)
	s.gpu.uHingeCommit = makeZeroBuf("u_hinge_commit", HingeBendingUniformBytes, usageUniform)
	s.gpu.uTet = makeZeroBuf("u_tet_neohookean", TetNeoHookeanUniformBytes, usageUniform)
	s.gpu.uAnalytical = makeZeroBuf("u_analytical_contact", AnalyticalContactUniformBytes, usageUniform)
	s.gpu.uSpatialCount = makeZeroBuf("u_spatial_count", SpatialHashUniformBytes, usageUniform)
	s.gpu.uSpatialScatter = makeZeroBuf("u_spatial_scatter", SpatialHashUniformBytes, usageUniform)
	s.gpu.uSpatialRange = makeZeroBuf("u_spatial_range", SpatialHashRangeUniformBytes, usageUniform)
	s.gpu.uMeshContact = makeZeroBuf("u_mesh_contact", MeshContactUniformBytes, usageUniform)
	s.gpu.uContactPlanes = makeZeroBuf("u_contact_planes", ContactPlaneUniformBytes, usageUniform)
	s.gpu.uDAT = makeZeroBuf("u_dat", DATUniformBytes, usageUniform)
	s.gpu.uScaleReduce = makeZeroBuf("u_scale_reduce", ScaleReduceUniformBytes, usageUniform)
	s.gpu.uVelNormal = makeZeroBuf("u_vel_normal", VelNormalUniformBytes, usageUniform)
	s.gpu.uStrainWrinkle = makeZeroBuf("u_strain_wrinkle", StrainWrinkleUniformBytes, usageUniform)

	s.gpu.jsU48 = js.Global().Get("Uint8Array").New(48)
	s.gpu.jsU32 = js.Global().Get("Uint8Array").New(32)
	s.gpu.jsU16 = js.Global().Get("Uint8Array").New(16)

	// Build cached bind groups for all active Elio deformable pipelines.
	s.buildPhysicsBindGroups()

	// Bind persistent buffers to the embedded 8-kernel NeDOResidentSession.
	s.gpu.nedoBufs = NeDOResidentBuffers{
		GradCurr:   s.gpu.gradBuf,
		GradHist:   s.gpu.gradHistBuf,
		DXHist:     s.gpu.dxHistBuf,
		CSRRowPtr:  s.gpu.csrRowPtrBuf,
		CSRColIdx:  s.gpu.csrColIdxBuf,
		ScaleState: s.gpu.scaleStateBuf,
		DXPred:     s.gpu.dxPredBuf,
	}
	if err := s.nedo.Bind(s.gpu.nedoBufs); err != nil {
		return fmt.Errorf("webgpu deformable: bind NeDO session: %w", err)
	}
	return nil
}

func (s *DeformableGPUSolver) buildPhysicsBindGroups() {
	dev := s.gpu.runtime.device
	mkGroup := func(pipeIdx int, bufs ...js.Value) js.Value {
		entries := make([]any, len(bufs))
		for idx, b := range bufs {
			entries[idx] = map[string]any{
				"binding": idx,
				"resource": map[string]any{
					"buffer": b,
				},
			}
		}
		return dev.Call("createBindGroup", map[string]any{
			"layout":  s.gpu.pipelines[pipeIdx].Call("getBindGroupLayout", 0),
			"entries": entries,
		})
	}
	g := &s.gpu
	g.bgInertial = mkGroup(0, g.uInertial, g.posBuf, g.velBuf, g.posPrevBuf, g.posYBuf, g.invMassBuf, g.targetPosBuf, g.velPrevBuf)
	g.bgGradInertial = mkGroup(1, g.uGradInertial, g.posBuf, g.posPrevBuf, g.posYBuf, g.normalsBuf, g.invMassBuf, g.targetPosBuf, g.targetWeightBuf, g.gradBuf)
	g.bgTriMembrane = mkGroup(2, g.uTriMembrane, g.posBuf, g.triRowPtrBuf, g.triIncIdxBuf, g.triLocalSlotBuf, g.triVBuf, g.triDmInvBuf, g.triAreaBuf, g.gradBuf)
	g.bgHingeGrad = mkGroup(3, g.uHingeGrad, g.posBuf, g.hingeRowPtrBuf, g.hingeIncIdxBuf, g.hingeLocalSlotBuf, g.hingeVBuf, g.hingeWeightBuf, g.hingeStateBuf, g.gradBuf)
	g.bgHingeCommit = mkGroup(3, g.uHingeCommit, g.posBuf, g.hingeRowPtrBuf, g.hingeIncIdxBuf, g.hingeLocalSlotBuf, g.hingeVBuf, g.hingeWeightBuf, g.hingeStateBuf, g.gradBuf)
	g.bgTet = mkGroup(4, g.uTet, g.posBuf, g.tetRowPtrBuf, g.tetIncIdxBuf, g.tetLocalSlotBuf, g.tetVBuf, g.tetDmInvBuf, g.tetVolBuf, g.gradBuf)
	g.bgAnalytical = mkGroup(5, g.uAnalytical, g.posBuf, g.posPrevBuf, g.collidersBuf, g.gradBuf)
	g.bgSpatialCount = mkGroup(6, g.uSpatialCount, g.posBuf, g.triVBuf, g.cellCountsBuf, g.cellOffsetsBuf, g.cellEntriesBuf, g.cellKeysBuf, g.itemHashBuf)
	g.bgSpatialScatter = mkGroup(6, g.uSpatialScatter, g.posBuf, g.triVBuf, g.cellCountsBuf, g.cellOffsetsBuf, g.cellEntriesBuf, g.cellKeysBuf, g.itemHashBuf)
	g.bgSpatialRange = mkGroup(7, g.uSpatialRange, g.cellKeysBuf, g.cellStartBuf, g.cellEndBuf)
	g.bgMeshContact = mkGroup(8, g.uMeshContact, g.posBuf, g.posPrevBuf, g.contactRowPtrBuf, g.contactIncIdxBuf, g.contactLocalSlotBuf, g.contactVBuf, g.contactKindBuf, g.gradBuf)
	g.bgContactPlanes = mkGroup(9, g.uContactPlanes, g.posBuf, g.contactVBuf, g.contactKindBuf, g.contactPlanesBuf)
	g.bgDAT = mkGroup(10, g.uDAT, g.posBuf, g.posAnchorBuf, g.dxPredBuf, g.gradBuf, g.invMassBuf, g.planeRowPtrBuf, g.contactPlanesBuf, g.gradHistBuf, g.dxHistBuf, g.vertMetricsBuf)
	g.bgScaleReduce = mkGroup(11, g.uScaleReduce, g.vertMetricsBuf, g.scaleStateBuf)
	g.bgVelNormal = mkGroup(12, g.uVelNormal, g.posBuf, g.posPrevBuf, g.triRowPtrBuf, g.triIncIdxBuf, g.triVBuf, g.velBuf, g.normalsBuf)
	if g.strainWrinkleActive {
		g.bgStrainWrinkle = mkGroup(13,
			g.uStrainWrinkle,
			g.posBuf,
			g.posPrevBuf,
			g.normalsBuf,
			g.triRowPtrBuf,
			g.triIncIdxBuf,
			g.triVBuf,
			g.triDmInvBuf,
			g.csrRowPtrBuf,
			g.csrColIdxBuf,
			g.strainAOBuf,
		)
	}
}

// HasDevice reports whether this solver owns live WebGPU pipelines and buffers.
func (s *DeformableGPUSolver) HasDevice() bool {
	if s == nil {
		return false
	}
	s.mu.RLock()
	closed := s.closed
	s.mu.RUnlock()
	return !closed && s.gpu.runtime != nil && s.gpu.runtime.device.Truthy() && s.nedo != nil && s.nedo.HasDevice()
}

// HasStrainWrinkle reports whether the optional 10-storage-buffer strain_wrinkle
// compute pipeline is compiled and active on the current WebGPU device.
func (s *DeformableGPUSolver) HasStrainWrinkle() bool {
	return s.HasDevice() && s.gpu.strainWrinkleActive
}

// CompiledPipelineCount returns the number of compiled WGSL compute pipelines
// (8 NeDO + 13..14 Elio physics/DAT/strain_wrinkle = 22 when strain_wrinkle is
// supported, or 21 on devices with maxStorageBuffersPerShaderStage < 10).
func (s *DeformableGPUSolver) CompiledPipelineCount() int {
	if !s.HasDevice() {
		return 0
	}
	count := 8
	for _, p := range s.gpu.pipelines {
		if p.Truthy() {
			count++
		}
	}
	return count
}

// PositionsBuffer returns the persistent STORAGE | VERTEX | COPY_DST | COPY_SRC
// GPUBuffer (syscall/js.Value on js/wasm) holding deformed vec3<f32> vertex
// positions, directly bindable as a GoSX RoleVertex stream.
func (s *DeformableGPUSolver) PositionsBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.posBuf
}

// NormalsBuffer returns the persistent STORAGE | VERTEX | COPY_DST | COPY_SRC
// GPUBuffer (syscall/js.Value on js/wasm) holding smooth unit vec3<f32> vertex
// normals, directly bindable as a GoSX RoleVertex stream.
func (s *DeformableGPUSolver) NormalsBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.normalsBuf
}

// PrevPositionsBuffer returns the persistent STORAGE | VERTEX | COPY_DST | COPY_SRC
// GPUBuffer (syscall/js.Value on js/wasm) holding previous-substep vec3<f32>
// vertex positions, directly bindable as GoSX's RoleVertex prevPositions stream.
func (s *DeformableGPUSolver) PrevPositionsBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.posPrevBuf
}

// StrainAOBuffer returns the persistent STORAGE | VERTEX | COPY_DST | COPY_SRC
// GPUBuffer (syscall/js.Value on js/wasm) holding per-vertex vec4<f32> optical
// cloth streams [compression, stretch, creaseAO, speed] (rest [0, 0, 1, 0]),
// directly bindable as GoSX's RoleVertex strainAO stream.
func (s *DeformableGPUSolver) StrainAOBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.strainAOBuf
}

// GradientsBuffer returns the persistent GPUBuffer holding per-vertex energy gradients.
func (s *DeformableGPUSolver) GradientsBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.gradBuf
}

// ScaleStateBuffer returns the persistent GPUBuffer holding scale_state[4].
func (s *DeformableGPUSolver) ScaleStateBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.scaleStateBuf
}

// CollidersBuffer returns the persistent GPUBuffer holding 48-byte analytical colliders.
func (s *DeformableGPUSolver) CollidersBuffer() any {
	if !s.HasDevice() {
		return nil
	}
	return s.gpu.collidersBuf
}

// RecordFrame uploads frame uniforms and collider records before compute passes
// open, then records the entire substeps x iterations physics + NeDO + DAT +
// velocity/normal pipeline onto GoSX's shared GPUCommandEncoder with zero CPU readback.
func (s *DeformableGPUSolver) RecordFrame(encoder any, params DeformableFrameParams) error {
	if s == nil {
		return fmt.Errorf("webgpu deformable: nil solver")
	}
	s.mu.RLock()
	closed := s.closed
	activeIter := s.iterations
	solverCfg := s.solverCfg
	s.mu.RUnlock()
	if closed {
		return fmt.Errorf("webgpu deformable: solver is closed")
	}
	if !s.HasDevice() {
		return ErrWebGPUDeviceUnavailable
	}
	if err := params.Validate(); err != nil {
		return err
	}
	enc, ok := encoder.(js.Value)
	if !ok || !enc.Truthy() {
		return fmt.Errorf("webgpu deformable: encoder must be a live syscall/js GPUCommandEncoder, got %T", encoder)
	}

	substeps := params.Substeps
	if substeps <= 0 {
		substeps = 1
	}
	iterations := params.Iterations
	if iterations == 0 {
		iterations = activeIter
	}
	if params.WrinkleGain <= 0 {
		params.WrinkleGain = solverCfg.WrinkleGain
	}
	if params.StretchGain <= 0 {
		params.StretchGain = solverCfg.StretchGain
	}
	if params.AOStrength <= 0 {
		params.AOStrength = solverCfg.AOStrength
	}

	g := &s.gpu
	q := g.runtime.queue

	// Upload collider records BEFORE compute passes open, auto-growing if needed.
	if params.ColliderCount > 0 {
		needBytes := int(params.ColliderCount) * nedo.ColliderRecordBytes
		if needBytes > g.collidersCapBytes {
			if g.collidersBuf.Truthy() {
				g.collidersBuf.Call("destroy")
			}
			g.collidersBuf = g.runtime.device.Call("createBuffer", map[string]any{
				"label": "deformable_colliders",
				"size":  align4(needBytes),
				"usage": gpuBufferUsage("STORAGE", "COPY_DST", "COPY_SRC"),
			})
			g.collidersCapBytes = needBytes
			// Rebuild analytical contact bind group with the grown buffer.
			g.bgAnalytical = g.runtime.device.Call("createBindGroup", map[string]any{
				"layout": g.pipelines[5].Call("getBindGroupLayout", 0),
				"entries": []any{
					map[string]any{"binding": 0, "resource": map[string]any{"buffer": g.uAnalytical}},
					map[string]any{"binding": 1, "resource": map[string]any{"buffer": g.posBuf}},
					map[string]any{"binding": 2, "resource": map[string]any{"buffer": g.posPrevBuf}},
					map[string]any{"binding": 3, "resource": map[string]any{"buffer": g.collidersBuf}},
					map[string]any{"binding": 4, "resource": map[string]any{"buffer": g.gradBuf}},
				},
			})
		}
		colJS := js.Global().Get("Uint8Array").New(needBytes)
		js.CopyBytesToJS(colJS, params.ColliderBytes[:needBytes])
		q.Call("writeBuffer", g.collidersBuf, 0, colJS)
	}

	// Pack and upload all frame uniform buffers once before any compute pass opens.
	PackDeformableFrameUniforms(&g.uniformPack, s.cfg, s.mesh, params)
	writeU := func(buf js.Value, src []byte, scratch js.Value) {
		js.CopyBytesToJS(scratch, src)
		q.Call("writeBuffer", buf, 0, scratch)
	}
	writeU(g.uInertial, g.uniformPack.InertialPredict[:], g.jsU48)
	writeU(g.uGradInertial, g.uniformPack.GradInertial[:], g.jsU48)
	writeU(g.uTriMembrane, g.uniformPack.TriMembrane[:], g.jsU32)
	writeU(g.uHingeGrad, g.uniformPack.HingeGrad[:], g.jsU32)
	writeU(g.uHingeCommit, g.uniformPack.HingeCommit[:], g.jsU32)
	writeU(g.uTet, g.uniformPack.TetNeoHookean[:], g.jsU32)
	writeU(g.uAnalytical, g.uniformPack.AnalyticalContact[:], g.jsU32)
	writeU(g.uSpatialCount, g.uniformPack.SpatialHashCount[:], g.jsU32)
	writeU(g.uSpatialScatter, g.uniformPack.SpatialHashScat[:], g.jsU32)
	writeU(g.uSpatialRange, g.uniformPack.SpatialHashRange[:], g.jsU16)
	writeU(g.uMeshContact, g.uniformPack.MeshContact[:], g.jsU32)
	writeU(g.uContactPlanes, g.uniformPack.ContactPlane[:], g.jsU32)
	writeU(g.uDAT, g.uniformPack.DAT[:], g.jsU32)
	writeU(g.uScaleReduce, g.uniformPack.ScaleReduce[:], g.jsU32)
	writeU(g.uVelNormal, g.uniformPack.VelNormal[:], g.jsU32)
	if g.strainWrinkleActive {
		writeU(g.uStrainWrinkle, g.uniformPack.StrainWrinkle[:], g.jsU32)
	}

	vertGroups64 := ceilDivU32(s.mesh.NumVerts, 64)
	vert3Bytes := int(s.mesh.NumVerts) * 3 * 4
	hasTri := s.mesh.HasTriangleMembrane()
	hasHinge := s.mesh.HasHinges()
	hasTet := s.mesh.HasTets()
	hasContacts := s.mesh.MaxContacts > 0
	contactGroups := uint32(0)
	if hasContacts {
		contactGroups = ceilDivU32(s.mesh.MaxContacts, 64)
	}

	dispatch1D := func(pass js.Value, pipeIdx int, bg js.Value, groups uint32) {
		pass.Call("setPipeline", g.pipelines[pipeIdx])
		pass.Call("setBindGroup", 0, bg)
		pass.Call("dispatchWorkgroups", groups, 1, 1)
	}

	for sub := 0; sub < substeps; sub++ {
		// 1. Substep inertial prediction (+ optional spatial hash broadphase).
		predPass := enc.Call("beginComputePass")
		dispatch1D(predPass, 0, g.bgInertial, vertGroups64)
		if hasContacts {
			dispatch1D(predPass, 6, g.bgSpatialCount, vertGroups64)
			dispatch1D(predPass, 6, g.bgSpatialScatter, vertGroups64)
			dispatch1D(predPass, 7, g.bgSpatialRange, vertGroups64)
		}
		predPass.Call("end")

		// 2. K optimization iterations: gradients -> 8-kernel NeDO -> DAT + scale reduce.
		for k := 0; k < iterations; k++ {
			gradPass := enc.Call("beginComputePass")
			dispatch1D(gradPass, 1, g.bgGradInertial, vertGroups64)
			if hasTri {
				dispatch1D(gradPass, 2, g.bgTriMembrane, vertGroups64)
			}
			if hasHinge {
				dispatch1D(gradPass, 3, g.bgHingeGrad, vertGroups64)
			}
			if hasTet {
				dispatch1D(gradPass, 4, g.bgTet, vertGroups64)
			}
			if params.ColliderCount > 0 {
				dispatch1D(gradPass, 5, g.bgAnalytical, vertGroups64)
			}
			if hasContacts {
				dispatch1D(gradPass, 8, g.bgMeshContact, vertGroups64)
				dispatch1D(gradPass, 9, g.bgContactPlanes, contactGroups)
			}
			gradPass.Call("end")

			// Eos 8-kernel NeDO v1 neural descent step (zero allocations, zero readback).
			if err := s.nedo.RecordOnto(encoder, g.nedoBufs, s.mesh.NumVerts); err != nil {
				return fmt.Errorf("webgpu deformable: substep %d iter %d nedo: %w", sub, k, err)
			}

			// DAT planar truncation + history shift + scale_state_reduce.
			datPass := enc.Call("beginComputePass")
			dispatch1D(datPass, 10, g.bgDAT, vertGroups64)
			dispatch1D(datPass, 11, g.bgScaleReduce, 1)
			datPass.Call("end")
		}

		// 3. End-of-substep plastic commit, velocity update, and smooth RoleVertex normals.
		updPass := enc.Call("beginComputePass")
		if hasHinge {
			dispatch1D(updPass, 3, g.bgHingeCommit, vertGroups64)
		}
		dispatch1D(updPass, 12, g.bgVelNormal, vertGroups64)
		updPass.Call("end")

		// Carry vel -> vel_prev (for VBD adaptive gravity) and pos -> pos_anchor (for DAT).
		enc.Call("copyBufferToBuffer", g.velBuf, 0, g.velPrevBuf, 0, vert3Bytes)
		enc.Call("copyBufferToBuffer", g.posBuf, 0, g.posAnchorBuf, 0, vert3Bytes)
	}

	// 4. End-of-frame optical strain-wrinkle & concave crease micro-AO post-pass.
	if g.strainWrinkleActive && s.mesh.HasSurfaceTriangles() {
		postPass := enc.Call("beginComputePass")
		dispatch1D(postPass, 13, g.bgStrainWrinkle, vertGroups64)
		postPass.Call("end")
	}
	return nil
}

// Close destroys all owned GPU buffers and closes the embedded NeDOResidentSession
// without touching GoSX's shared GPUDevice.
func (s *DeformableGPUSolver) Close() {
	if s == nil {
		return
	}
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	s.mu.Unlock()

	if s.nedo != nil {
		s.nedo.Close()
	}
	g := &s.gpu
	destroyBuffers([]js.Value{
		g.posBuf, g.normalsBuf, g.posPrevBuf, g.strainAOBuf, g.velBuf, g.velPrevBuf,
		g.posYBuf, g.posAnchorBuf, g.gradBuf, g.dxPredBuf, g.invMassBuf,
		g.targetPosBuf, g.targetWeightBuf, g.csrRowPtrBuf, g.csrColIdxBuf,
		g.gradHistBuf, g.dxHistBuf, g.scaleStateBuf, g.vertMetricsBuf,
		g.triRowPtrBuf, g.triIncIdxBuf, g.triLocalSlotBuf, g.triVBuf, g.triDmInvBuf, g.triAreaBuf,
		g.hingeRowPtrBuf, g.hingeIncIdxBuf, g.hingeLocalSlotBuf, g.hingeVBuf, g.hingeWeightBuf, g.hingeStateBuf,
		g.tetRowPtrBuf, g.tetIncIdxBuf, g.tetLocalSlotBuf, g.tetVBuf, g.tetDmInvBuf, g.tetVolBuf,
		g.collidersBuf, g.cellCountsBuf, g.cellOffsetsBuf, g.cellEntriesBuf, g.cellKeysBuf,
		g.itemHashBuf, g.cellStartBuf, g.cellEndBuf,
		g.contactRowPtrBuf, g.contactIncIdxBuf, g.contactLocalSlotBuf, g.contactVBuf, g.contactKindBuf,
		g.planeRowPtrBuf, g.contactPlanesBuf,
		g.uInertial, g.uGradInertial, g.uTriMembrane, g.uHingeGrad, g.uHingeCommit,
		g.uTet, g.uAnalytical, g.uSpatialCount, g.uSpatialScatter, g.uSpatialRange,
		g.uMeshContact, g.uContactPlanes, g.uDAT, g.uScaleReduce, g.uVelNormal, g.uStrainWrinkle,
	})
}
