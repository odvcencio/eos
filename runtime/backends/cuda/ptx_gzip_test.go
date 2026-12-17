//go:build (linux && (amd64 || arm64)) || (windows && amd64)

package cuda

import (
	"strings"
	"testing"
)

func TestPTXEmbeddedDecompresses(t *testing.T) {
	for name, compressed := range map[string][]byte{
		"delta_net_prefill":      deltaNetPrefillPTX,
		"delta_net_prefill_sm80": deltaNetPrefillSM80PTX,
		"looped":                 loopedPTX,
		"looped_sm80":            loopedSM80PTX,
		"nedo":                   nedoInferencePTX,
		"neucodec":               neuCodecPTX,
		"dflash":                 recurrentMoEDFlashPTX,
		"dflash_sm80":            recurrentMoEDFlashSM80PTX,
		"resident_prefill":       residentPrefillPTX,
		"resident_prefill_sm80":  residentPrefillSM80PTX,
		"q4":                     q4ExpertPTX,
		"nvfp4":                  nvfp4SM120PTX,
	} {
		t.Run(name, func(t *testing.T) {
			ptx, err := decompressPTX(compressed)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(ptx, ".version") {
				t.Fatal("decompressed PTX lacks .version")
			}
		})
	}
}
