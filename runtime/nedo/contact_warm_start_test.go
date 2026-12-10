package nedo

import "testing"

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
