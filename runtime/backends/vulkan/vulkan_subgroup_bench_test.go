//go:build (linux || windows) && cgo

package vulkan

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestVulkanSubgroupParityAndSpeedup(t *testing.T) {
	glslang, err := exec.LookPath("glslangValidator")
	if err != nil {
		t.Skip("glslangValidator not installed")
	}
	nedoSPV := filepath.Join(t.TempDir(), "nedo_infer.spv")
	if out, err := exec.Command(glslang, "-V", "--target-env", "vulkan1.1", "-Os", "-o", nedoSPV, "nedo_infer.comp").CombinedOutput(); err != nil {
		t.Fatalf("glslangValidator nedo_infer.comp: %v\n%s", err, out)
	}
	nedoBytes, err := os.ReadFile(nedoSPV)
	if err != nil {
		t.Fatal(err)
	}
	device, sgSize, hasArith, results, err := runSubgroupBenchSuite(nedoBytes)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("device: %s | subgroupSize=%d | hasSubgroupArith=%v", device, sgSize, hasArith)
	if !hasArith || sgSize != 32 {
		t.Skip("adapter lacks subgroupSize=32 arithmetic")
	}
	for _, r := range results {
		baseMS := float64(r.BaseDur.Nanoseconds()) / 1e6
		subMS := float64(r.SubDur.Nanoseconds()) / 1e6
		speedup := baseMS / subMS
		t.Logf("%s: base=%.3f ms | subgroup=%.3f ms | speedup=%.2fx | max_diff=%.3e",
			r.Name, baseMS, subMS, speedup, r.MaxDiff)
		if !(r.MaxDiff < 1e-5) {
			t.Fatalf("%s max_diff=%g >= 1e-5", r.Name, r.MaxDiff)
		}
	}
}
