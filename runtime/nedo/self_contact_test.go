package nedo

import (
	"math/rand"
	"slices"
	"testing"
)

// The query point lies near the far corner of a stretched face. Its cell is
// outside the first four cells on the long axis, and it has no shared vertex.
func TestSelfContactStretchedFace(t *testing.T) {
	for axis := range 3 {
		positions := []float32{
			-5, 0, 0, 5, 0, 0, 5, 0, 2,
			4.5, 0.005, 0.5, 4, 1, 0.5, 4.5, 1, 0.2,
		}
		for i := 0; i < len(positions); i += 3 {
			positions[i], positions[i+axis] = positions[i+axis], positions[i]
		}
		mesh, err := NewClothMesh(positions, []uint32{0, 1, 2, 3, 4, 5}, nil)
		if err != nil {
			t.Fatal(err)
		}
		mat := DefaultClothMaterial()
		mat.EnableSelfContact = true
		s, err := NewClothSim(mesh, mat, nil)
		if err != nil {
			t.Fatal(err)
		}
		copy(s.PrevPositions, s.Positions)
		planes := s.evalGradMeshSelfContact()
		if len(planes) != 6 || len(planes[3]) != 1 || s.diagH[3] <= 0 || v3Len(v3At(s.Grad, 3)) == 0 {
			t.Fatalf("axis %d: missed contact near the far end of a stretched face", axis)
		}
		// DAT must give the query and triangle opposite planes, one each.
		for _, vertex := range []int{0, 1, 2} {
			if len(planes[vertex]) != 1 || planes[vertex][0].n != v3Neg(planes[3][0].n) || planes[vertex][0].off != -planes[3][0].off {
				t.Fatalf("axis %d: inconsistent separating plane on vertex %d", axis, vertex)
			}
		}
		var net [3]float32
		for v := range 6 {
			net = v3Add(net, v3At(s.Grad, v))
		}
		if v3Len(net) > 1e-6 {
			t.Fatalf("axis %d: unbalanced contact force %v", axis, net)
		}
		// Move the two surfaces apart. Reused buckets and separating planes
		// must not leak any contact into the next iteration.
		for i := 9; i < len(s.Positions); i += 3 {
			s.Positions[i+2] += 20
		}
		clear(s.Grad)
		clear(s.diagH)
		for _, list := range s.evalGradMeshSelfContact() {
			if len(list) != 0 {
				t.Fatal("stale plane after separation")
			}
		}
		if !slices.Equal(s.Grad, make([]float32, len(s.Grad))) {
			t.Fatal("stale gradient after separation")
		}
	}
}

// Compare the exact narrow-phase visit order against an unpartitioned scan.
// Include overlapping regular and stretched faces, mixed signs, cell
// boundaries and a moving query that changes the occupied buckets.
func TestContactGridMatchesFullScan(t *testing.T) {
	rng := rand.New(rand.NewSource(361))
	var positions []float32
	mesh := new(ClothMesh)
	for i := range 40 {
		x, z := rng.Float32()-0.5, rng.Float32()-0.5
		size := float32(0.04)
		if i%4 == 0 {
			size = 3
		}
		v := uint32(len(positions) / 3)
		positions = append(positions, x, 0, z, x+size, 0, z, x, 0, z+size)
		mesh.Triangles = append(mesh.Triangles, v, v+1, v+2)
		mesh.NumTris++
	}
	positions = append(positions, -0.25, 0.01, 0, 1e15, 0.01, -1e15)
	var w selfContactWorkspace
	for _, r := range []float32{0.08, 0.125, 0.02} {
		w.rebuild(mesh, positions, r)
		for v := range w.vertexCell {
			x := v3At(positions, v)
			seen := make([]bool, mesh.NumTris)
			last := -1
			for _, tri := range w.candidates(v) {
				if tri <= last {
					t.Fatalf("non-monotone candidates for vertex %d: %d after %d", v, tri, last)
				}
				last = tri
				seen[tri] = w.bounds[tri].contains(x)
			}
			for tri := range mesh.NumTris {
				a, b, c := v3At(positions, tri*3), v3At(positions, tri*3+1), v3At(positions, tri*3+2)
				q, _, _, _ := closestPointTriangle(x, a, b, c)
				if v3Len(v3Sub(x, q)) < r && !seen[tri] {
					t.Fatalf("vertex %d missed face %d at radius %g", v, tri, r)
				}
			}
		}
		positions[len(positions)-6] += 0.125
	}
}

func TestSelfContactReusesStorage(t *testing.T) {
	mesh, err := NewClothMesh([]float32{0, 0, 0, .1, 0, 0, 0, 0, .1, 0, .01, 0, .1, .01, 0, 0, .01, .1}, []uint32{0, 1, 2, 3, 4, 5}, nil)
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewClothSim(mesh, DefaultClothMaterial(), nil)
	if err != nil {
		t.Fatal(err)
	}
	copy(s.PrevPositions, s.Positions)
	s.PrevPositions[0] -= 0.002 // Include the friction branch.
	run := func() {
		clear(s.Grad)
		clear(s.diagH)
		s.evalGradMeshSelfContact()
	}
	run()
	want := slices.Clone(s.Grad)
	if want[0] == 0 || want[1] == 0 {
		t.Fatal("expected both normal and friction forces")
	}
	if got := testing.AllocsPerRun(50, run); got != 0 {
		t.Fatalf("warmed contact allocations: %g", got)
	}
	if !slices.Equal(s.Grad, want) {
		t.Fatal("contact gradient changed between identical queries")
	}
}

func TestSelfContactMergedCandidates(t *testing.T) {
	var w selfContactWorkspace
	// A local face shares a cell with two vertices. The stretched face
	// crosses both cells. Rebuild with different face IDs.
	positions := []float32{0, 0, 0, .01, 0, 0, 0, .01, 0, 1, 0, 0, 2, 0, 0, 1, .01, 0}
	c := &ClothMesh{NumTris: 2, Triangles: []uint32{0, 1, 2, 3, 4, 5}}
	w.rebuild(c, positions, .01)
	for _, v := range []int{0, 1, 3, 2} {
		want := []int{0, 1}
		if v == 3 {
			want = []int{1}
		}
		if got := w.candidates(v); !slices.Equal(got, want) {
			t.Fatalf("vertex %d: %v, want %v", v, got, want)
		}
	}
	// Cell zero is reused with different candidates, including both lists.
	c.Triangles = []uint32{3, 4, 5, 0, 1, 2, 0, 1, 2}
	c.NumTris = 3
	w.rebuild(c, positions, .01)
	if got := w.candidates(0); !slices.Equal(got, []int{0, 1, 2}) {
		t.Fatalf("stale candidates %v", got)
	}
}

func BenchmarkSelfContactGroupedCandidates(b *testing.B) {
	w := selfContactWorkspace{buckets: make([][]int, 2), vertexCell: make([]int, 16)}
	for i := range w.vertexCell {
		w.vertexCell[i] = i / 8
	}
	for i := range 64 {
		w.wide = append(w.wide, 3*i)
		for j := range w.buckets {
			w.buckets[j] = append(w.buckets[j], 3*i+j+1)
		}
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		w.candidates(i % len(w.vertexCell))
	}
}
