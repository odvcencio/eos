package mistral

import (
	"errors"
	"math"
	"slices"
	"sort"
	"testing"
)

func referenceRoutedTopK(logits, bias []float32, k int) ([]int, []float64) {
	ids := make([]int, len(logits))
	scores := make([]float64, len(logits))
	for i, v := range logits {
		ids[i], scores[i] = i, float64(v)
		if len(bias) != 0 {
			scores[i] = 1/(1+math.Exp(-scores[i])) + float64(bias[i])
		}
	}
	sort.Slice(ids, func(i, j int) bool {
		a, b := ids[i], ids[j]
		return scores[a] > scores[b] || scores[a] == scores[b] && a < b
	})
	ids = ids[:k]
	weights := make([]float64, k)
	peak := math.Inf(-1)
	for j, id := range ids {
		v := float64(logits[id])
		if len(bias) != 0 {
			v = math.Min(v, 0) - math.Log1p(math.Exp(-math.Abs(v)))
		}
		weights[j] = v
		peak = math.Max(peak, v)
	}
	total := 0.0
	for j, v := range weights {
		weights[j] = math.Exp(v - peak)
		total += weights[j]
	}
	for j := range weights {
		weights[j] /= total
	}
	return ids, weights
}

func TestRoutedTopKDifferential(t *testing.T) {
	for _, tc := range []struct {
		n, k int
		bias bool
	}{{1, 1, false}, {13, 13, true}, {128, 4, false}, {128, 4, true}, {512, 10, false}, {512, 10, true}, {37, 7, true}} {
		logits, bias := make([]float32, tc.n), make([]float32, tc.n)
		for i := range logits {
			// Repeated values exercise exact score ties; extreme negatives exercise
			// stable log-sigmoid normalization without sigmoid underflow.
			logits[i] = float32((i*7919)%101-50) / 3
			if i%11 == 0 {
				logits[i] = -1000
			}
			bias[i] = float32((i*17)%13-6) / 10
		}
		if !tc.bias {
			bias = nil
		}
		gotIDs, gotWeights := routedTopK(logits, bias, tc.k)
		wantIDs, wantWeights := referenceRoutedTopK(logits, bias, tc.k)
		if !slices.Equal(gotIDs, wantIDs) || !slices.Equal(gotWeights, wantWeights) {
			t.Fatalf("n=%d k=%d bias=%v: got %v %v, want %v %v", tc.n, tc.k, tc.bias, gotIDs, gotWeights, wantIDs, wantWeights)
		}
	}
}

func BenchmarkRoutedTopK128x4(b *testing.B) {
	logits := make([]float32, 128)
	for i := range logits {
		logits[i] = float32((i*7919)%101-50) / 3
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		routedTopK(logits, nil, 4)
	}
}

func BenchmarkRoutedTopK512x10(b *testing.B) {
	logits, bias := make([]float32, 512), make([]float32, 512)
	for i := range logits {
		logits[i] = float32((i*7919)%101-50) / 3
		bias[i] = float32((i*17)%13-6) / 10
	}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		routedTopK(logits, bias, 10)
	}
}

func TestRoutedSmall4Softmax(t *testing.T) {
	c := Config{Dim: 1, MoE: &MoEConfig{Experts: 3, ExpertsPerToken: 2, SharedExperts: 1, HiddenDim: 1}}
	var selected []int
	project := func(id int, kind string, in []float32) ([]float32, error) {
		switch kind {
		case "gate":
			selected = append(selected, id)
			return []float32{1}, nil
		case "up":
			return []float32{2}, nil
		case "down":
			if math.Abs(float64(in[0])-1.46211715726) > 1e-6 {
				t.Fatalf("SwiGLU = %v", in)
			}
			return []float32{float32(id + 2)}, nil
		}
		t.Fatalf("unexpected projection %s", kind)
		return nil, nil
	}
	// Expert 0 wins the tie against 2. The shared expert adds one unscaled.
	got, err := Routed(c, []float32{1}, []float32{999, 1000, 999}, nil, 2, project)
	want := 1 + 2*(3*math.E+2)/(1+math.E)
	if err != nil || !slices.Equal(selected, []int{1, 0, -1}) || len(got) != 1 || math.Abs(float64(got[0])-want) > 1e-6 {
		t.Fatalf("selected %v, got %v, want %v, err %v", selected, got, want, err)
	}
}

func nanoRouteConfig() Config {
	return Config{
		Dim: 3, NormEps: 1e-5, FFNType: "squared_relu", SquaredReLUTanhClampScale: 16,
		MoE: &MoEConfig{
			Experts: 3, ExpertsPerToken: 2, SharedExperts: 1, HiddenDim: 2, LatentDim: 2,
			LatentNorm: true, ExpertsFakeQuant: "mxfp4", RenormStrategy: "NORMALIZED_SIGMOID", BiasSpace: "score",
		},
	}
}

func TestRoutedNanoShortcut(t *testing.T) {
	c := nanoRouteConfig()
	routed, shared := []float32{1, 2, 3}, []float32{4, 5, 6}
	// Unbiased sigmoid scores are [0.75, 0.5, 0.25]. Bias selects 2 and 1,
	// whose original scores normalize to 1/3 and 2/3. Scaling by three gives
	// the latent sum [1,2], which the callback normalizes before expansion.
	log3 := float32(math.Log(3))
	logits := []float32{log3, 0, -log3}
	bias := []float32{-.4, 0, .4}
	var order []string
	var selected []int
	n := float32(1 / math.Sqrt(2.5+c.NormEps))
	project := func(id int, kind string, in []float32) ([]float32, error) {
		order = append(order, kind)
		switch kind {
		case "latent_in":
			if id != -2 || !slices.Equal(in, routed) {
				t.Fatalf("latent shortcut %d %v", id, in)
			}
			return []float32{7, 8}, nil
		case "up":
			selected = append(selected, id)
			want := []float32{7, 8}
			if id == -1 {
				want = shared
			}
			if !slices.Equal(in, want) {
				t.Fatalf("expert %d input %v, want %v", id, in, want)
			}
			return []float32{16, -4}, nil
		case "down":
			if len(in) != 2 || math.Abs(float64(in[0])-256*math.Pow(math.Tanh(1), 2)) > 1e-5 || in[1] != 0 {
				t.Fatalf("clamped squared ReLU %v", in)
			}
			switch id {
			case 2:
				return []float32{1, 0}, nil
			case 1:
				return []float32{0, 1}, nil
			case -1:
				return []float32{1, 2, 3}, nil
			}
		case "latent_norm":
			if id != -2 || !slices.Equal(in, []float32{1, 2}) {
				t.Fatalf("latent reduction %d %v", id, in)
			}
			// Emulate routed_expert_norm.weight = [2,1].
			inv := float32(1 / math.Sqrt(float64(in[0]*in[0]+in[1]*in[1])/2+c.NormEps))
			return []float32{2 * in[0] * inv, in[1] * inv}, nil
		case "latent_out":
			if id != -2 || !slices.Equal(in, []float32{2 * n, 2 * n}) {
				t.Fatalf("normalized vector %d %v", id, in)
			}
			return []float32{in[0], in[1], 0}, nil
		}
		t.Fatalf("unexpected projection %d %s", id, kind)
		return nil, nil
	}
	got, err := RoutedWithSharedInput(c, routed, shared, logits, bias, 3, project)
	if err != nil || !slices.Equal(got, []float32{1 + 2*n, 2 + 2*n, 3}) {
		t.Fatalf("got %v, err %v", got, err)
	}
	want := []string{"latent_in", "up", "down", "up", "down", "latent_norm", "latent_out", "up", "down"}
	if !slices.Equal(order, want) || !slices.Equal(selected, []int{2, 1, -1}) {
		t.Fatalf("order %v, experts %v", order, selected)
	}
}

func TestRoutedNanoWithoutSharedOrNorm(t *testing.T) {
	c := nanoRouteConfig()
	c.MoE.LatentNorm = false
	c.MoE.SharedExperts = 0
	x := make([]float32, 3)
	project := func(id int, name string, in []float32) ([]float32, error) {
		if id == -1 || name == "latent_norm" {
			t.Fatalf("unexpected expert %d %s", id, name)
		}
		switch name {
		case "down":
			return []float32{float32(id + 1), 1}, nil
		case "latent_out":
			return []float32{in[0], in[1], 0}, nil
		}
		return []float32{0, 0}, nil
	}
	// Bias selects 1 and 2 even though the sigmoid scores underflow.
	got, err := RoutedWithSharedInput(c, x, nil, []float32{-1000, -1000, -1000}, []float32{0, 1, 1}, 2, project)
	if err != nil || !slices.Equal(got, []float32{5, 2, 0}) {
		t.Fatalf("got %v, err %v", got, err)
	}
}

func TestRoutedRejectsUnsupportedInputs(t *testing.T) {
	for _, change := range []func(*Config){
		func(c *Config) { c.MoE.ExpertsPerToken = 0 },
		func(c *Config) { c.MoE.ExpertsPerToken = 4 },
		func(c *Config) { c.MoE.BiasSpace = "logit" },
		func(c *Config) { c.MoE.RenormStrategy = "unknown" },
		func(c *Config) { c.MoE.ExpertsFakeQuant = "unknown" },
		func(c *Config) { c.MoE.LatentDim = 0 },
		func(c *Config) { c.MoE.HiddenDim = math.MaxUint64 },
		func(c *Config) { c.MoE.SharedExperts = 2 },
		func(c *Config) { c.NormEps = math.NaN() },
		func(c *Config) { c.FFNType = "unknown" },
		func(c *Config) { c.SquaredReLUTanhClampScale = math.Inf(1) },
	} {
		c := nanoRouteConfig()
		change(&c)
		x := make([]float32, 3)
		if _, err := Routed(c, x, x, x, 1, failUnexpectedProjection); err == nil {
			t.Fatalf("accepted bad Nano mode %+v", c)
		}
	}
	c := Config{Dim: 1, MoE: &MoEConfig{Experts: 1, ExpertsPerToken: 1, HiddenDim: 1}}
	x, bad := []float32{1}, []float32{float32(math.NaN())}
	for _, tc := range []struct {
		in, logits, bias []float32
		scale            float32
	}{
		{x, x, x, 1}, {x, nil, nil, 1}, {bad, x, nil, 1}, {x, bad, nil, 1},
		{x, x, nil, 0}, {x, x, nil, bad[0]}, {nil, x, nil, 1},
	} {
		if _, err := Routed(c, tc.in, tc.logits, tc.bias, tc.scale, failUnexpectedProjection); err == nil {
			t.Fatal("accepted invalid input")
		}
	}
	c.FFNType = "squared_relu"
	if _, err := Routed(c, x, x, nil, 1, failUnexpectedProjection); err == nil {
		t.Fatal("accepted unsupported Small 4 activation")
	}
}

func failUnexpectedProjection(int, string, []float32) ([]float32, error) {
	panic("invalid arguments reached projection")
}

func TestRoutedChecksProjections(t *testing.T) {
	c := nanoRouteConfig()
	x := make([]float32, 3)
	problem := errors.New("missing tensor")
	for _, projection := range []string{"latent_in", "up", "down", "latent_norm", "latent_out"} {
		for _, mode := range []string{"shape", "nonfinite", "error"} {
			project := func(id int, kind string, in []float32) ([]float32, error) {
				width := 2
				if kind == "latent_out" || kind == "down" && id == -1 {
					width = 3
				}
				out := make([]float32, width)
				if kind == projection {
					switch mode {
					case "shape":
						out = out[:1]
					case "nonfinite":
						out[0] = float32(math.Inf(1))
					case "error":
						return nil, problem
					}
				}
				return out, nil
			}
			if _, err := Routed(c, x, x, x, 1, project); err == nil || mode == "error" && !errors.Is(err, problem) {
				t.Fatalf("%s %s: got %v", projection, mode, err)
			}
		}
	}
}
