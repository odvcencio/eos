package hir

import "testing"

func TestModuleCarriesEntriesAndParams(t *testing.T) {
	m := Module{Name: "x", Params: []Param{{Name: "p"}}, EntryPoints: []EntryPoint{{Name: "run"}}}
	if m.Name != "x" || len(m.Params) != 1 || len(m.EntryPoints) != 1 {
		t.Fatalf("unexpected module: %#v", m)
	}
}
