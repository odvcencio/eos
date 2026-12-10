package nedo

import (
	"slices"
	"testing"
)

func TestContactWarmStartRecoversMovingCapsule(t *testing.T) {
	floor := NewPlaneCollider([3]float32{0, 1, 0}, 0, 1, 0, 0)
	previousCollider := NewCapsuleCollider([3]float32{-1, .25, 0}, [3]float32{-1, 1, 0}, .3, 1, 0, 0)
	currentCollider := NewCapsuleCollider([3]float32{0, .25, 0}, [3]float32{0, 1, 0}, .3, 1, 0, 0)
	// The moving capsule's axis now passes through the carried vertex.
	carried := [3]float32{0, .6, 0}
	if distance, _ := evalAnalyticalSDF(previousCollider, carried); distance <= 0 {
		t.Fatal("the carried vertex must start outside the previous collider")
	}
	start, anchor := ContactWarmStart(carried, [3]float32{0, -1, 0}, []ColliderRecord{floor, currentCollider}, .85)
	for _, point := range [][3]float32{anchor, start} {
		for _, collider := range []ColliderRecord{floor, currentCollider} {
			if distance, _ := evalAnalyticalSDF(collider, point); distance < 0 {
				t.Fatalf("point %v is still inside %v by %g", point, collider.Kind(), -distance)
			}
		}
	}
	if anchor == carried {
		t.Fatal("the carried vertex needs recovery")
	}
}

func TestContactWarmStartClipsFromFeasiblePoint(t *testing.T) {
	floor := NewPlaneCollider([3]float32{0, 1, 0}, 0, 1, 0, 0)
	carried := [3]float32{0, .1, 0}
	start, anchor := ContactWarmStart(carried, [3]float32{0, -.2, 0}, []ColliderRecord{floor}, .85)
	if anchor != carried || start[1] < .01499 || start[1] > .01501 {
		t.Fatalf("got start %v and anchor %v", start, anchor)
	}
}

func TestSweptCapsuleFollowsArcWithClearEndpoints(t *testing.T) {
	old := NewCapsuleCollider([3]float32{-1.3, 0, 0}, [3]float32{1.3, 0, 0}, .12, 1000, 0, 0)
	next := NewCapsuleCollider([3]float32{0, -1.3, 0}, [3]float32{0, 1.3, 0}, .12, 1000, 0, 0)
	p := [3]float32{.73, .73, 0}
	for _, pose := range []ColliderRecord{old, next} {
		if d, _ := evalAnalyticalSDF(pose, p); d < .6 {
			t.Fatalf("fixture must clear both endpoint poses, distance = %g", d)
		}
	}
	if start, _ := ContactWarmStart(p, [3]float32{}, []ColliderRecord{next}, .85); start != p {
		t.Fatalf("static contact moved a clear point: %v", start)
	}
	motion := PrepareContactMotion([]ColliderRecord{old}, []ColliderRecord{next})
	start, _ := motion.WarmStart(p, [3]float32{}, .85)
	if start[0] >= p[0]-.3 || start[1] <= p[1]+.3 {
		t.Fatalf("rotating capsule did not carry the point along the impact normal: %v", start)
	}
	nearMiss := [3]float32{.73, .73, .2}
	if got, _ := motion.WarmStart(nearMiss, [3]float32{}, .85); got != nearMiss {
		t.Fatalf("arc broadphase near miss moved: %v", got)
	}
}

func TestSweptClothSelfContactKeepsPinnedLayerAndBlocksCrossing(t *testing.T) {
	source := []float32{-1, 0, -1, 1, 0, -1, 0, 0, 1, -.2, .16, -.3, .2, .16, -.3, 0, .16, .2}
	triangles := []uint32{0, 1, 2, 3, 4, 5}
	pinned := []bool{true, true, true, false, false, false}
	mesh, err := NewClothMesh(source, triangles, pinned)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewClothSim(mesh, DefaultClothMaterial(), nil)
	if err != nil {
		t.Fatal(err)
	}
	copy(s.PrevPositions, source)
	for v := 3; v < 6; v++ {
		s.Positions[v*3+1] = -.16
	}
	s.projectClothSelfContact(.045)
	for v := range pinned {
		want := source[v*3+1]
		got := s.Positions[v*3+1]
		if v < 3 && got != want || v >= 3 && got < .0449 {
			t.Errorf("vertex %d ended at y=%g (started at %g)", v, got, want)
		}
	}
}

func TestSweptClothBlocksEdgeOnlyCrossing(t *testing.T) {
	// The projected triangles intersect at their edge interiors. No vertex is
	// inside the other projected triangle, so vertex–face tests alone miss it.
	source := []float32{-1, 0, -.08, 1, 0, -.08, 1, 0, .08, -.08, .16, -1, -.08, .16, 1, .08, .16, 1}
	triangles := []uint32{0, 1, 2, 3, 4, 5}
	mesh, err := NewClothMesh(source, triangles, []bool{true, true, true, false, false, false})
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewClothSim(mesh, DefaultClothMaterial(), nil)
	if err != nil {
		t.Fatal(err)
	}
	copy(s.PrevPositions, source)
	for v := 3; v < 6; v++ {
		s.Positions[v*3+1] = -.16
	}
	s.projectClothSelfContact(.045)
	crossing := .52*s.Positions[10] + .24*s.Positions[13] + .24*s.Positions[16]
	if crossing < .04 || !slices.Equal(s.Positions[:9], source[:9]) {
		t.Fatalf("edge crossing has %.4g m clearance with positions %v", crossing, s.Positions)
	}
	t.Logf("crossing clearance %.6g m", crossing)
}

func TestSweptClothKeepsRigidCeilingFeasible(t *testing.T) {
	source := []float32{-1, 0, -.08, 1, 0, -.08, 1, 0, .08, -.08, .049, -1, -.08, .049, 1, .08, .049, 1}
	mesh, err := NewClothMesh(source, []uint32{0, 1, 2, 3, 4, 5}, []bool{true, true, true, false, false, false})
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewClothSim(mesh, DefaultClothMaterial(), nil)
	if err != nil {
		t.Fatal(err)
	}
	copy(s.PrevPositions, source)
	for v := 3; v < 6; v++ {
		s.Positions[v*3+1] = -.16
	}
	ceiling := NewPlaneCollider([3]float32{0, -1, 0}, -.05, 1000, 0, 0)
	s.projectClothSelfContact(.045, ceiling)
	crossing := .52*s.Positions[10] + .24*s.Positions[13] + .24*s.Positions[16]
	for v := 3; v < 6; v++ {
		if y := s.Positions[v*3+1]; y > .050002 {
			t.Fatalf("combined contact pushed vertex %d through ceiling: %g", v, y)
		}
	}
	if crossing < .044 || !slices.Equal(s.Positions[:9], source[:9]) {
		t.Fatalf("edge crossing clearance %.4g m with positions %v", crossing, s.Positions)
	}
	t.Logf("combined edge crossing clearance %.6g m with upper vertex %.6g m", crossing, s.Positions[10])
}
