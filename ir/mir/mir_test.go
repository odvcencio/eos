package mir

import "testing"

func TestModulePreservesOperations(t *testing.T) {
	m := Module{Name: "x", Ops: []Op{{Name: "a", Kind: OpGather}}}
	if m.Name != "x" || len(m.Ops) != 1 || m.Ops[0].Kind != OpGather {
		t.Fatalf("unexpected module: %#v", m)
	}
}
