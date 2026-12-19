package nedo

import "math"

type contactCell [3]int32

// Grid keys are conservative. Extreme coordinates may share a cell, but the
// range loops cannot wrap around int32 at either end.
func contactCellAt(x [3]float32, invCell float32) (key contactCell) {
	for axis, value := range x {
		key[axis] = int32(math.Floor(float64(clampF32(value*invCell, -1<<30, 1<<30))))
	}
	return key
}

type meshContactBounds struct {
	lo, hi [3]float32
}

func (b meshContactBounds) contains(x [3]float32) bool {
	return x[0] >= b.lo[0] && x[0] <= b.hi[0] &&
		x[1] >= b.lo[1] && x[1] <= b.hi[1] &&
		x[2] >= b.lo[2] && x[2] <= b.hi[2]
}

// selfContactWorkspace belongs to a single sim. Only cells containing
// vertices need triangle lists. The solver consumes the planes before the
// next rebuild, so each vertex can reuse its high-water capacity.
type selfContactWorkspace struct {
	cells        map[contactCell]int
	buckets      [][]int
	vertexCell   []int
	bounds       []meshContactBounds
	planes       [][]plane4
	wide, merged []int
	mergedCell   int
	mergedValid  bool
}

func (w *selfContactWorkspace) rebuild(c *ClothMesh, positions []float32, rq float32) {
	n := len(positions) / 3
	if len(w.vertexCell) != n {
		w.cells = make(map[contactCell]int, n)
		w.buckets = make([][]int, n)
		w.vertexCell = make([]int, n)
		w.planes = make([][]plane4, n)
	}
	if len(w.bounds) != c.NumTris {
		w.bounds = make([]meshContactBounds, c.NumTris)
	}
	clear(w.cells)
	w.mergedValid = false
	w.wide = w.wide[:0]
	invCell := 1 / max(rq*2, 0.05)
	for v := range n {
		key := contactCellAt(v3At(positions, v), invCell)
		i, ok := w.cells[key]
		if !ok {
			i = len(w.cells)
			w.cells[key] = i
			w.buckets[i] = w.buckets[i][:0]
		}
		w.vertexCell[v] = i
		w.planes[v] = w.planes[v][:0]
	}
	// Visit triangles in index order. Each vertex sees the same ordered
	// candidates regardless of map iteration or the size of a triangle.
	for t := range c.NumTris {
		triangle := c.Triangles[3*t : 3*t+3]
		a, b, d := v3At(positions, int(triangle[0])), v3At(positions, int(triangle[1])), v3At(positions, int(triangle[2]))
		var box meshContactBounds
		for axis := range 3 {
			box.lo[axis] = min3(a[axis], b[axis], d[axis]) - rq
			box.hi[axis] = max3(a[axis], b[axis], d[axis]) + rq
		}
		w.bounds[t] = box
		lo, hi := contactCellAt(box.lo, invCell), contactCellAt(box.hi, invCell)
		// A stretched face can span billions of cells. Keep it once, in a
		// separate ordered list, instead of clipping or filling the box.
		if hi[0] > lo[0]+3 || hi[1] > lo[1]+3 || hi[2] > lo[2]+3 {
			w.wide = append(w.wide, t)
			continue
		}
		for z := lo[2]; z <= hi[2]; z++ {
			for y := lo[1]; y <= hi[1]; y++ {
				for x := lo[0]; x <= hi[0]; x++ {
					if i, ok := w.cells[contactCell{x, y, z}]; ok {
						w.buckets[i] = append(w.buckets[i], t)
					}
				}
			}
		}
	}
}

// candidates merges disjoint lists in triangle order, so a stretched face
// never changes the accumulation order of the other contacts. The returned
// slice is only live until the next query.
func (w *selfContactWorkspace) candidates(v int) []int {
	cell := w.vertexCell[v]
	local, wide := w.buckets[cell], w.wide
	if len(wide) == 0 {
		return local
	}
	if len(local) == 0 {
		return wide
	}
	if w.mergedValid && w.mergedCell == cell {
		return w.merged
	}
	out := w.merged[:0]
	for len(local) > 0 && len(wide) > 0 {
		if local[0] < wide[0] {
			out = append(out, local[0])
			local = local[1:]
		} else {
			out = append(out, wide[0])
			wide = wide[1:]
		}
	}
	w.merged = append(append(out, local...), wide...)
	w.mergedCell, w.mergedValid = cell, true
	return w.merged
}
