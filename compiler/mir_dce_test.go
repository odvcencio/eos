package compiler

import (
	"reflect"
	"testing"

	"m31labs.dev/eos/ir/mir"
)

func TestEliminateDeadMIROpsRemovesUnusedPureOps(t *testing.T) {
	ops := []mir.Op{
		{Name: "dead", Kind: mir.OpMatMul, Outputs: []string{"unused"}},
		{Name: "live", Kind: mir.OpPointwise, Inputs: []string{"input"}, Outputs: []string{"result"}},
		{Name: "return", Kind: mir.OpReduce, Inputs: []string{"result"}, Outputs: []string{"out"}},
	}
	got := eliminateDeadMIROps(ops)
	if len(got) != 2 || got[0].Name != "live" || got[1].Name != "return" {
		t.Fatalf("eliminateDeadMIROps() = %#v, want live and return ops", got)
	}
}

func TestEliminateDeadMIROpsPreservesDependenciesAndEffects(t *testing.T) {
	ops := []mir.Op{
		{Name: "source", Kind: mir.OpMatMul, Outputs: []string{"a"}},
		{Name: "effect", Kind: mir.OpKVWrite, Inputs: []string{"a"}},
		{Name: "unused", Kind: mir.OpDequant, Outputs: []string{"b"}},
		{Name: "return", Kind: mir.OpReduce, Inputs: []string{"result"}, Outputs: []string{"out"}},
	}
	got := eliminateDeadMIROps(ops)
	if len(got) != 3 || got[0].Name != "source" || got[1].Name != "effect" || got[2].Name != "return" {
		t.Fatalf("eliminateDeadMIROps() = %#v, want source, effect, and return", got)
	}
}

func TestEliminateDeadMIROpsPreservesUnknownKinds(t *testing.T) {
	ops := []mir.Op{{Name: "unknown", Kind: mir.OpKind("future"), Outputs: []string{"unused"}}}
	if got := eliminateDeadMIROps(ops); !reflect.DeepEqual(got, ops) {
		t.Fatalf("eliminateDeadMIROps() = %#v, want %#v", got, ops)
	}
}

func TestEliminateDeadMIROpsEmpty(t *testing.T) {
	if got := eliminateDeadMIROps(nil); len(got) != 0 {
		t.Fatalf("eliminateDeadMIROps(nil) = %#v, want empty", got)
	}
}
