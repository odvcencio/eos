package grapheval_test

import (
	"os"
	"testing"

	"m31labs.dev/eos/syntax"
)

const nemotronSource = "../../models/nemotron_h.eos"

func parseNemotron(t *testing.T) *syntax.File {
	t.Helper()
	src, err := os.ReadFile(nemotronSource)
	if err != nil {
		t.Fatal(err)
	}
	file, diags := syntax.Parse("nemotron_h", src)
	if len(diags) > 0 {
		t.Fatalf("%s:\n%s", nemotronSource, syntax.DebugString(diags))
	}
	return file
}

func TestNemotronSourceParses(t *testing.T) {
	parseNemotron(t)
}
