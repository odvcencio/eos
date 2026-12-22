package graph

import (
	"fmt"
	"slices"
)

const topLevel = -1

// Validate checks that the graph is well formed: declarations are legal, every
// operand is an earlier node whose type fits the operator, each state is written
// at most once, and region values stay inside their region.
func (g *Graph) Validate() error {
	if err := g.validateDecls(); err != nil {
		return err
	}
	for i, n := range g.Nodes {
		t, err := g.nodeType(NodeID(i), n)
		if err == nil && !t.Equal(n.Type) {
			err = fmt.Errorf("%v: recorded type %v, operator gives %v", n.Op, n.Type, t)
		}
		if err != nil {
			return fmt.Errorf("node %d at %d:%d: %w", i, n.Pos.Line, n.Pos.Column, err)
		}
	}
	visible, err := g.validateRegions()
	if err != nil {
		return err
	}
	if err := g.validateWrites(visible); err != nil {
		return err
	}
	if err := visible(g.Output, topLevel); err != nil {
		return fmt.Errorf("output: %w", err)
	}
	out := g.Nodes[g.Output].Type
	if out.DType != F32 || fixed(out) != nil {
		return fmt.Errorf("output: must be f32 with fixed axes, got %v", out)
	}
	return nil
}

func (g *Graph) validateDecls() error {
	for _, p := range g.Params {
		if p.Name == "" || (p.Type.DType != F32 && p.Type.DType != F16) || !validSizes(p.Type, 1) || fixed(p.Type) != nil {
			return fmt.Errorf("param %q: needs a name and an f32 or f16 type with fixed axes of at least 1 and a countable size, got %v", p.Name, p.Type)
		}
	}
	names := map[string]bool{}
	for _, s := range g.States {
		if s.Name == "" || names[s.Name] {
			return fmt.Errorf("state %q: names must be set and unique", s.Name)
		}
		names[s.Name] = true
		if s.Type.DType == DTypeInvalid || s.Type.DType > Bool || !validSizes(s.Type, minSize(s)) {
			return fmt.Errorf("state %q: invalid type %v", s.Name, s.Type)
		}
		rest := s.Type
		if s.Append {
			if len(rest.Shape) == 0 || !rest.Shape[0].Bounded || rest.Shape[0].Size < 1 {
				return fmt.Errorf("state %q: the first axis of an append state must be bounded, got %v", s.Name, s.Type)
			}
			rest.Shape = rest.Shape[1:]
		}
		if fixed(rest) != nil {
			return fmt.Errorf("state %q: unexpected bounded axis in %v", s.Name, s.Type)
		}
	}
	return nil
}

// minSize is the smallest axis a state declaration may have. A cell state holds
// a value from the start, so it cannot be empty.
func minSize(s StateDecl) int {
	if s.Append {
		return 0 // the bounded axis is checked separately
	}
	return 1
}

// validSizes reports whether every axis is at least least and the element count
// fits an int.
func validSizes(t Type, least int) bool {
	_, err := elements(t.Shape)
	return err == nil && !slices.ContainsFunc(t.Shape, func(d Dim) bool { return d.Size < least })
}

// validateRegions checks the regions and the operands of every node against
// them. It returns a function that reports whether a node may be used from
// inside a region (or from the top level).
func (g *Graph) validateRegions() (func(NodeID, int) error, error) {
	sum := make([]NodeID, len(g.Regions)) // the OpExpertSum node of each region
	for r := range sum {
		sum[r] = -1
	}
	for i, n := range g.Nodes {
		if n.Op != OpExpertSum {
			continue
		}
		r := n.Attr.Index
		if sum[r] >= 0 {
			return nil, fmt.Errorf("region %d: used by nodes %d and %d", r, sum[r], i)
		}
		sum[r] = NodeID(i)
	}

	owner := make([]int, len(g.Nodes))
	for i := range owner {
		owner[i] = topLevel
	}
	declared := make([]bool, len(g.Nodes))
	for r, region := range g.Regions {
		if sum[r] < 0 {
			return nil, fmt.Errorf("region %d: no expert_sum uses it", r)
		}
		for j, m := range region.Body {
			switch {
			case m < 0 || int(m) >= len(g.Nodes):
				return nil, fmt.Errorf("region %d: body node %d does not exist", r, m)
			case j > 0 && m <= region.Body[j-1]:
				return nil, fmt.Errorf("region %d: body is not in ascending order", r)
			case m >= sum[r]:
				return nil, fmt.Errorf("region %d: body node %d must come before expert_sum node %d", r, m, sum[r])
			case owner[m] != topLevel:
				return nil, fmt.Errorf("region %d: node %d is also in region %d", r, m, owner[m])
			}
			owner[m] = r
		}
		if len(region.Inputs) != 2 {
			return nil, fmt.Errorf("region %d: needs 2 inputs (id, weight), got %d", r, len(region.Inputs))
		}
		for j, m := range region.Inputs {
			if !slices.Contains(region.Body, m) || g.Nodes[m].Op != OpRegionInput || g.Nodes[m].Attr.Index != j {
				return nil, fmt.Errorf("region %d: input %d (node %d) must be a region input with index %d in the body", r, j, m, j)
			}
			declared[m] = true
		}
	}
	for i, n := range g.Nodes {
		if n.Op == OpRegionInput && !declared[i] {
			return nil, fmt.Errorf("node %d: region input is not declared by any region", i)
		}
	}

	// A body comes before its sum, so the chain of enclosing regions ends.
	visible := func(m NodeID, from int) error {
		if m < 0 || int(m) >= len(g.Nodes) {
			return fmt.Errorf("node %d does not exist", m)
		}
		for r := from; owner[m] != topLevel; r = owner[sum[r]] {
			if r == topLevel {
				return fmt.Errorf("node %d is inside region %d and cannot be used outside it", m, owner[m])
			}
			if r == owner[m] {
				break
			}
		}
		return nil
	}
	for i, n := range g.Nodes {
		for _, m := range n.In {
			if err := visible(m, owner[i]); err != nil {
				return nil, fmt.Errorf("node %d (%v): %w", i, n.Op, err)
			}
		}
	}
	for r, region := range g.Regions {
		if err := visible(region.Result, r); err != nil {
			return nil, fmt.Errorf("region %d result: %w", r, err)
		}
	}
	return visible, nil
}

func (g *Graph) validateWrites(visible func(NodeID, int) error) error {
	written := make([]bool, len(g.States))
	stored := map[NodeID]bool{}
	for _, w := range g.Writes {
		if w.State < 0 || w.State >= len(g.States) {
			return fmt.Errorf("write: state %d is not declared", w.State)
		}
		s := g.States[w.State]
		if written[w.State] {
			return fmt.Errorf("write: state %q is written twice in one step", s.Name)
		}
		written[w.State] = true
		if err := visible(w.Node, topLevel); err != nil {
			return fmt.Errorf("write to state %q: %w", s.Name, err)
		}
		n := g.Nodes[w.Node]
		want := s.Type
		if want.DType == F16 {
			want.DType = F32
		}
		if !n.Type.Equal(want) {
			return fmt.Errorf("write to state %q: value %v does not match state %v", s.Name, n.Type, s.Type)
		}
		isAppend := n.Op == OpAppend && g.Nodes[n.In[0]].Attr.Index == w.State
		if (s.Append || n.Op == OpAppend) && !isAppend {
			return fmt.Errorf("write to state %q: an append state takes its own append, and an append goes only to its own state", s.Name)
		}
		stored[w.Node] = true
	}
	for i, n := range g.Nodes {
		if n.Op == OpAppend && !stored[NodeID(i)] {
			return fmt.Errorf("node %d at %d:%d: append to state %q is never written back", i, n.Pos.Line, n.Pos.Column, g.States[g.Nodes[n.In[0]].Attr.Index].Name)
		}
	}
	return nil
}
