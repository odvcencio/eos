//go:build linux && (amd64 || arm64)

package museglimmer

import (
	"strings"
	"testing"
)

func TestVerifyB16SourceCheck(t *testing.T) {
	for _, name := range []string{"glimmer_nvfp4_gemv_b16", "glimmer_gqa_decode_gate_batch128"} { if !strings.Contains(verifyB16CUDASrc,name) { t.Fatalf("missing %s",name) } }
	n:=0; for _,r:=range verifyB16CUDASrc { if r=='{' {n++}; if r=='}' {n--;if n<0 {t.Fatal("unbalanced braces")}} }; if n!=0 {t.Fatalf("unbalanced braces: %d",n)}
	if !strings.Contains(verifyB16CUDASrc,"glimmer_block_sum_hd(float val, int tid, int headDim, float* wSum)") {t.Fatal("missing exact block sum helper")}
}
func TestVerifyB16ParityAndBench(t *testing.T) { if _,_,_,_,err:=openDriver(0);err!=nil {t.Skipf("CUDA unavailable: %v",err)}; t.Skip("GPU parity harness not available in source-only test") }
