package grapheval

import (
	"slices"

	"m31labs.dev/eos/ir/graph"
	"m31labs.dev/eos/runtime/nemotronh"
)

// State holds the values a program keeps between steps. An append state has
// its current length as its first size. Values of an f16 state are kept as
// float32, already rounded to f16.
type State struct {
	p     *Program
	slots []tensor // by state index
}

// NewState returns a zero state: cell states are all zeros and append states
// are empty.
func (p *Program) NewState() *State {
	s := &State{p: p, slots: make([]tensor, len(p.g.States))}
	s.Reset()
	return s
}

// Reset returns the state to its value from NewState.
func (s *State) Reset() {
	for i, decl := range s.p.g.States {
		shape := sizes(decl.Type.Shape)
		if decl.Append {
			shape[0] = 0
		}
		t := tensor{shape: shape}
		switch decl.Type.DType {
		case graph.I32:
			t.i = make([]int32, count(shape))
		case graph.Bool:
			t.b = make([]bool, count(shape))
		default:
			t.f = make([]float32, count(shape))
		}
		s.slots[i] = t
	}
}

// Clone returns an independent copy.
func (s *State) Clone() *State {
	c := &State{p: s.p, slots: make([]tensor, len(s.slots))}
	for i, t := range s.slots {
		c.slots[i] = t.clone()
	}
	return c
}

// commit applies the writes of a step that succeeded.
func (s *State) commit(vals []tensor) {
	for _, w := range s.p.g.Writes {
		decl := s.p.g.States[w.State]
		v := vals[w.Node]
		if !decl.Append {
			// The value may share memory with a parameter or another state.
			v = v.clone()
			if decl.Type.DType == graph.F16 {
				roundF16(v.f)
			}
		}
		// An append result is already this state's history plus a rounded row.
		s.slots[w.State] = v
	}
}

func (t tensor) clone() tensor {
	return tensor{shape: slices.Clone(t.shape), f: slices.Clone(t.f), i: slices.Clone(t.i), b: slices.Clone(t.b)}
}

// roundF16 rounds each value to the nearest binary16 value, in place, with
// nemotronh.Float32ToHalf as the reference does. In the normal range that
// rounds a tie up, not to even.
func roundF16(x []float32) {
	for i, v := range x {
		x[i] = nemotronh.HalfToFloat32(nemotronh.Float32ToHalf(v))
	}
}
