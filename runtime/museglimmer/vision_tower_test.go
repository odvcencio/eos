package museglimmer

import (
	"math"
	"testing"
)

func TestVisionTowerImageAndVideo(t *testing.T) {
	cfg := VisionConfig{HiddenSize: 16, IntermediateSize: 32, NumHiddenLayers: 4, PatchSize: 4, MergeSize: 2, PatchTemporal: 2, UseIJPosEncoding: true, PosEmbHeight: 4, PosEmbWidth: 4, LayerNormEps: 1e-6, LayerTypes: []string{"window_attention", "full_attention", "window_attention", "full_attention"}}
	tower, err := NewSyntheticVisionTower(cfg, 64, 32, 24, 7)
	if err != nil {
		t.Fatal(err)
	}
	rgb := make([]float32, 16*16*3)
	for i := range rgb {
		rgb[i] = float32(i%31) / 31
	}
	got, err := tower.EncodeImage(rgb, 16, 16)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 4 {
		t.Fatalf("tokens=%d", len(got))
	}
	for _, v := range got {
		if len(v) != 64 {
			t.Fatalf("hidden=%d", len(v))
		}
		for _, x := range v {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				t.Fatal("non-finite output")
			}
		}
	}
	again, _ := tower.EncodeImage(rgb, 16, 16)
	for i := range got {
		for j := range got[i] {
			if got[i][j] != again[i][j] {
				t.Fatal("nondeterministic output")
			}
		}
	}
	frames := make([][]float32, 4)
	for i := range frames {
		frames[i] = rgb
	}
	video, err := tower.EncodeVideoFrames(frames, 16, 16)
	if err != nil {
		t.Fatal(err)
	}
	if len(video) != 8 {
		t.Fatalf("video tokens=%d", len(video))
	}
	if _, err = tower.EncodeImage(rgb, 15, 16); err == nil {
		t.Fatal("expected invalid dimension error")
	}
	if _, err = tower.EncodeImage(rgb[:3], 16, 16); err == nil {
		t.Fatal("expected RGB length error")
	}
}
