package webgpu

import (
	"context"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"m31labs.dev/eos/runtime/imagerestore"
)

func TestDenoiserWGSLKernelsAndNagaValidation(t *testing.T) {
	kernels := DenoiserWGSLKernels()
	wantEntries := []string{
		"eos_denoiser_stem_f16",
		"eos_denoiser_body_q4",
		"eos_denoiser_head_f16",
		"eos_temporal_reproject",
	}
	if len(kernels) != len(wantEntries) {
		t.Fatalf("DenoiserWGSLKernels count = %d, want %d", len(kernels), len(wantEntries))
	}

	nagaPath, nagaErr := resolveNagaPath()
	if nagaErr != nil {
		t.Fatalf("naga validator required for denoiser WGSL verification: %v", nagaErr)
	}
	tmpDir := t.TempDir()
	validated := 0

	for i, k := range kernels {
		if k.Entry != wantEntries[i] {
			t.Fatalf("kernel[%d].Entry = %q, want %q", i, k.Entry, wantEntries[i])
		}
		got, ok := DenoiserWGSLKernelByEntry(k.Entry)
		if !ok || got.SourceHash() != k.SourceHash() {
			t.Fatalf("DenoiserWGSLKernelByEntry(%q) mismatch", k.Entry)
		}
		if k.WorkgroupSize != [3]int{8, 8, 1} {
			t.Fatalf("%s WorkgroupSize = %v, want [8 8 1]", k.Entry, k.WorkgroupSize)
		}
		if !strings.Contains(k.Source, "@workgroup_size(8, 8, 1)") || !strings.Contains(k.Source, "fn "+k.Entry+"(") {
			t.Fatalf("%s missing @workgroup_size(8, 8, 1) or entry signature", k.Entry)
		}
		storageCount := strings.Count(k.Source, "var<storage,")
		if storageCount == 0 || storageCount > 8 {
			t.Fatalf("%s uses %d storage buffers, must be in [1, 8]", k.Entry, storageCount)
		}

		wgslPath := filepath.Join(tmpDir, k.Entry+".wgsl")
		if err := os.WriteFile(wgslPath, []byte(k.Source), 0o644); err != nil {
			t.Fatalf("write %s: %v", wgslPath, err)
		}
		cmd := exec.Command(nagaPath, "--capabilities", "none", "--compact", wgslPath)
		out, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("naga validation failed for %s: %v\n%s", k.Entry, err, string(out))
		}
		validated++
	}
	if validated != 4 {
		t.Fatalf("validated %d denoiser shaders, want 4", validated)
	}
	t.Logf("naga (%s) validated %d/4 denoiser WGSL kernels with --capabilities none --compact (0 errors)", nagaPath, validated)
}

func makeAnalyticTestDenoiserModel(t *testing.T) *imagerestore.Model {
	t.Helper()
	var payload []byte
	for layer := range imagerestore.LayerCount {
		if layer == 0 || layer == imagerestore.LayerCount-1 {
			inC, outC := 3, 16
			diag := uint16(0x3c00) // FP16 +1.0
			if layer != 0 {
				inC, outC = 16, 3
				diag = 0xb800 // FP16 -0.5
			}
			weight := make([]byte, inC*outC*9*2)
			for c := range 3 {
				binary.LittleEndian.PutUint16(weight[2*((c*inC+c)*9+4):], diag)
			}
			payload = append(payload, weight...)
			payload = append(payload, make([]byte, outC*2)...)
			continue
		}
		weight := make([]byte, 16*16*9/2)
		for i := range weight {
			weight[i] = 0x88 // both Q4 nibbles encode zero (8 - 8 = 0)
		}
		for c := range 3 {
			idx := (c*16+c)*9 + 4
			xorVal := byte(1) // 8 ^ 1 = 9 -> +1
			if layer == 2 {
				xorVal = 9 // 8 ^ 9 = 1 -> -7
			}
			weight[idx/2] ^= xorVal << (4 * (idx % 2))
		}
		payload = append(payload, weight...)
		payload = append(payload, make([]byte, 16*2)...)
		for range 16 {
			payload = binary.LittleEndian.AppendUint32(payload, math.Float32bits(1.0))
		}
	}
	if len(payload) != imagerestore.PayloadBytes {
		t.Fatalf("payload len = %d, want %d", len(payload), imagerestore.PayloadBytes)
	}
	sealed, err := imagerestore.Seal(payload)
	if err != nil {
		t.Fatalf("imagerestore.Seal: %v", err)
	}
	path := filepath.Join(t.TempDir(), "denoiser_test.mll")
	if err := os.WriteFile(path, sealed, 0o600); err != nil {
		t.Fatalf("write mll: %v", err)
	}
	model, err := imagerestore.Read(path)
	if err != nil {
		t.Fatalf("imagerestore.Read: %v", err)
	}
	return model
}

func TestDenoiseCPUIdentityAndAnalyticParity(t *testing.T) {
	// 1. Zero-weight residual identity test on [0, 1] input.
	zeroModel, err := NewZeroIdentityDenoiserModel()
	if err != nil {
		t.Fatalf("NewZeroIdentityDenoiserModel: %v", err)
	}
	const w0, h0 = 17, 13
	rgb0 := make([]float32, w0*h0*3)
	for i := range rgb0 {
		rgb0[i] = float32((i*73+19)%256) / 255.0
	}
	idOut := DenoiseCPU(zeroModel, rgb0, w0, h0)
	if len(idOut) != len(rgb0) {
		t.Fatalf("DenoiseCPU identity len = %d, want %d", len(idOut), len(rgb0))
	}
	for i, got := range idOut {
		if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) {
			t.Fatalf("identity output[%d] non-finite: %v", i, got)
		}
		if diff := math.Abs(float64(got - rgb0[i])); diff > 1e-6 {
			t.Fatalf("zero-weight residual identity mismatch at %d: got %g want %g (diff %g)", i, got, rgb0[i], diff)
		}
	}

	// 2. Analytic odd-shape Q4+FP16 parity matching runtime/backends/cuda/image_restore_linux_test.go.
	model := makeAnalyticTestDenoiserModel(t)
	const w, h = 19, 15
	rgb := make([]float32, w*h*3)
	for i := range rgb {
		rgb[i] = float32((i*149+23)%256) / 255.0
	}
	got := DenoiseCPU(model, rgb, w, h)
	if len(got) != len(rgb) {
		t.Fatalf("DenoiseCPU output len = %d, want %d", len(got), len(rgb))
	}

	hw, hh := (w+1)/2, (h+1)/2
	qw, qh := (hw+1)/2, (hh+1)/2
	pix := func(x, y, c int) float64 { return float64(rgb[(y*w+x)*3+c]) }
	silu := func(x float64) float64 { return x / (1.0 + math.Exp(-x)) }

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			for c := 0; c < 3; c++ {
				hx, hy := x*hw/w, y*hh/h
				half := silu(silu(pix(2*hx, 2*hy, c)))
				qx, qy := hx*qw/hw, hy*qh/hh
				body := silu(silu(-7.0 * silu(silu(pix(4*qx, 4*qy, c)))))
				in := pix(x, y, c)
				want := math.Max(0, math.Min(1, in-0.5*(silu(in)+half+silu(body))))
				v := float64(got[(y*w+x)*3+c])
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("non-finite pixel (%d,%d,%d)", x, y, c)
				}
				if diff := math.Abs(v - want); diff > 1e-4 {
					t.Fatalf("analytic Q4 parity mismatch at (%d,%d,%d): got %g want %g (diff %g)", x, y, c, v, want, diff)
				}
			}
		}
	}
}

func TestDenoiserResidentSessionRoundTripAndDispatchBounds(t *testing.T) {
	model := makeAnalyticTestDenoiserModel(t)
	b := New()
	b.SetExternalDevice("fake-gosx-device")

	// Test both RGB (eos-tiny-denoiser-w4-v1) and temporal G-Buffer (eos-gbuf-denoiser-w4-v1) modes.
	cfgs := []struct {
		name         string
		cfg          DenoiserConfig
		wantStages   int
		wantStemInCh uint32
		bindings     DenoiserBindings
	}{
		{
			name:         "rgb_6conv",
			cfg:          DefaultDenoiserConfig(1920, 1080),
			wantStages:   6,
			wantStemInCh: 3,
			bindings: DenoiserBindings{
				NoisyRGB: "noisy_rgb",
				OutHDR:   "out_hdr",
			},
		},
		{
			name:         "gbuf_temporal_7stage",
			cfg:          DefaultGBufferDenoiserConfig(1920, 1080),
			wantStages:   7,
			wantStemInCh: 13,
			bindings: DenoiserBindings{
				NoisyRGB:     "noisy_hdr",
				OutHDR:       "out_hdr",
				PrevHDR:      "prev_hdr",
				Velocity:     "velocity",
				CurrGBuf:     "curr_gbuf",
				PrevGBuf:     "prev_gbuf",
				HasPrevFrame: true,
			},
		},
	}

	for _, tc := range cfgs {
		t.Run(tc.name, func(t *testing.T) {
			sess, err := b.NewDenoiserResidentSession(context.Background(), model, tc.cfg)
			if err != nil {
				t.Fatalf("NewDenoiserResidentSession: %v", err)
			}
			defer sess.Close()

			if sess.HasDevice() {
				t.Fatalf("expected HasDevice() == false on host build")
			}
			packed := sess.PackedWeights()
			if packed.InputChannels != tc.wantStemInCh {
				t.Fatalf("InputChannels = %d, want %d", packed.InputChannels, tc.wantStemInCh)
			}
			if tc.wantStemInCh == 3 && packed.TotalBytes() != 6760 {
				// 6,758 payload bytes + 2 bytes u32 alignment padding on head.bias (3 FP16 -> 4 FP16).
				t.Fatalf("RGB packed weight bytes = %d, want 6760", packed.TotalBytes())
			}
			layout := sess.ScratchLayout()
			if layout.TotalBytes() == 0 || layout.WeightsQ4Bytes != 4*1152 {
				t.Fatalf("unexpected scratch layout: %+v", layout)
			}

			for _, res := range [][2]uint32{{1, 1}, {37, 31}, {640, 360}, {1920, 1080}} {
				plan, err := sess.DispatchPlan(res[0], res[1])
				if err != nil {
					t.Fatalf("DispatchPlan(%dx%d): %v", res[0], res[1], err)
				}
				if len(plan.Dispatches) != tc.wantStages {
					t.Fatalf("DispatchPlan stages = %d, want %d", len(plan.Dispatches), tc.wantStages)
				}
				for _, d := range plan.Dispatches {
					if _, ok := DenoiserWGSLKernelByEntry(d.Entry); !ok {
						t.Fatalf("unknown kernel entry %q in dispatch plan", d.Entry)
					}
					for axis, wg := range d.Workgroups {
						if wg == 0 || wg > 65535 {
							t.Fatalf("%s axis %d workgroups=%d out of [1, 65535]", d.Entry, axis, wg)
						}
					}
				}
			}

			// Verify zero-alloc uniform packing.
			var uPack DenoiserFrameUniforms
			allocs := testing.AllocsPerRun(100, func() {
				PackDenoiserFrameUniforms(&uPack, tc.cfg, packed, 1280, 720, tc.bindings.HasPrevFrame)
			})
			if allocs != 0 {
				t.Fatalf("PackDenoiserFrameUniforms allocated %.1f times, want 0", allocs)
			}

			// Validation errors surface before ErrWebGPUDeviceUnavailable.
			if err := sess.RecordOnto(nil, tc.bindings, 640, 360); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected nil-encoder error, got %v", err)
			}
			if err := sess.RecordOnto("enc", tc.bindings, 0, 360); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected zero-width error, got %v", err)
			}
			if err := sess.RecordOnto("enc", tc.bindings, 1921, 1080); err == nil || errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("expected out-of-bounds width error, got %v", err)
			}
			if tc.cfg.TemporalEnabled() {
				incomplete := tc.bindings
				incomplete.Velocity = nil
				if err := sess.Bind(incomplete); err == nil {
					t.Fatalf("expected error for missing Velocity in temporal mode")
				}
			}

			if err := sess.Bind(tc.bindings); err != nil {
				t.Fatalf("Bind valid buffers: %v", err)
			}
			if err := sess.RecordOnto("enc", tc.bindings, 1280, 720); !errors.Is(err, ErrWebGPUDeviceUnavailable) {
				t.Fatalf("RecordOnto on host = %v, want ErrWebGPUDeviceUnavailable", err)
			}
		})
	}
}
