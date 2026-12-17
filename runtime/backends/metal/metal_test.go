package metal

import "testing"

func TestCloneLaunchConfig(t *testing.T) {
	if got := cloneLaunchConfig(nil); got != nil {
		t.Fatalf("cloneLaunchConfig(nil) = %#v, want nil", got)
	}
	if got := cloneLaunchConfig(map[string]any{}); got != nil {
		t.Fatalf("cloneLaunchConfig(empty) = %#v, want nil", got)
	}

	input := map[string]any{"entry": "kernel", "enabled": true}
	got := cloneLaunchConfig(input)
	if len(got) != len(input) || got["entry"] != input["entry"] || got["enabled"] != input["enabled"] {
		t.Fatalf("cloneLaunchConfig(non-empty) = %#v, want copy of %#v", got, input)
	}
	got["entry"] = "changed"
	if input["entry"] != "kernel" {
		t.Fatalf("cloneLaunchConfig returned aliased map: input = %#v", input)
	}
}
