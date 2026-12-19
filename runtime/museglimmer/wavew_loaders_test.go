package museglimmer

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"testing"
)

func TestVisionPreprocessPNG(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 128, 96))
	for y := 0; y < 96; y++ {
		for x := 0; x < 128; x++ {
			img.SetRGBA(x, y, color.RGBA{R: uint8(x * 2), G: uint8(y * 2), B: 180, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	vc := DefaultGlimmer15Config().VisionConfig
	patches, gh, gw, err := PreprocessImageBytes(buf.Bytes(), vc, 112)
	if err != nil {
		t.Fatalf("PreprocessImageBytes: %v", err)
	}
	if gh%vc.MergeSize != 0 || gw%vc.MergeSize != 0 {
		t.Fatalf("grid %dx%d not divisible by merge_size=%d", gh, gw, vc.MergeSize)
	}
	wantLen := gh * gw * 3 * vc.PatchTemporal * vc.PatchSize * vc.PatchSize
	if len(patches) != wantLen {
		t.Fatalf("patches len=%d want %d", len(patches), wantLen)
	}
}

func TestVisionTowerRealCheckpointMetadataLoad(t *testing.T) {
	const modelDir = "/home/draco/work/eos/datasets/muse-glimmer-1.5-30b-nvfp4"
	if _, err := os.Stat(modelDir + "/config.json"); err != nil {
		t.Skip("real checkpoint not present")
	}
	if testing.Short() {
		t.Skip("skipping full 50-layer vision weight load in -short")
	}
	vt, err := LoadVisionTowerFromDir(modelDir)
	if err != nil {
		t.Fatalf("LoadVisionTowerFromDir: %v", err)
	}
	if vt.LayerCount() != 50 {
		t.Fatalf("LayerCount=%d want 50", vt.LayerCount())
	}
}

func TestSyntheticTokenDrafterInterface(t *testing.T) {
	cfg := DefaultGlimmer15AssistantConfig()
	cfg.HiddenSize = 64
	cfg.VocabSize = 128
	cfg.DFlashConfig.BlockSize = 5
	cfg.DFlashConfig.SelectorRank = 16
	cfg.DFlashConfig.SelectorTopK = 4
	d, err := NewSyntheticTokenDrafter(cfg, 9)
	if err != nil {
		t.Fatalf("NewSyntheticTokenDrafter: %v", err)
	}
	var _ TokenDrafter = d
	if got := d.TargetLayerIDs(); len(got) != 5 || got[0] != 1 || got[4] != 49 {
		t.Fatalf("unexpected taps: %v", got)
	}
	anchor := make([]float32, 64)
	anchor[0] = 0.5
	taps := make([][]float32, 5)
	for i := range taps {
		taps[i] = make([]float32, 64)
		taps[i][i] = 0.25
	}
	draft := d.Propose(anchor, taps, []int{1, 2, 3}, 4)
	if len(draft) != 4 {
		t.Fatalf("draft len=%d want 4", len(draft))
	}
}
