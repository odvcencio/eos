package mistral

import (
	"encoding/binary"
	"math"
	"os"
	"testing"
)

func testDevice(t *testing.T) Device {
	t.Helper()
	name := os.Getenv("EOS_MISTRAL_TEST_BACKEND")
	if name == "" {
		t.Skip("set EOS_MISTRAL_TEST_BACKEND=cuda or metal")
	}
	d, err := OpenDevice(name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := d.Close(); err != nil {
			t.Error(err)
		}
	})
	return d
}

func closeDeviceValues(t *testing.T, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal("value count", len(got), len(want))
	}
	for i, v := range got {
		if !(math.Abs(float64(v-want[i])) <= 5e-5*(1+math.Abs(float64(want[i])))) {
			t.Fatalf("value %d: %g want %g", i, v, want[i])
		}
	}
}

func TestDeviceProjections(t *testing.T) {
	d := testDevice(t)
	for f := 0; f <= 4; f++ {
		const cols, groups, rows = 37, 2, 5
		x := make([]float32, cols*groups)
		for i := range x {
			x[i] = float32(i%11-5) * .25
		}
		var buf []byte
		var want []float32
		gain := float32(1)
		if f < 3 {
			for i := range groups * rows {
				var v float32
				for j := range cols {
					a := float32(1)
					if (i+j)%3 == 0 {
						a = -1
					}
					bits := math.Float32bits(a)
					switch f {
					case 0:
						buf = binary.LittleEndian.AppendUint32(buf, bits)
					case 1:
						buf = binary.LittleEndian.AppendUint16(buf, uint16(bits>>16))
					case 2:
						buf = binary.LittleEndian.AppendUint16(buf, uint16(bits>>16)&0x8000|0x3c00)
					}
					v += a * x[(i/rows)*cols+j]
				}
				want = append(want, v)
			}
		} else {
			block := 32
			if f == 3 {
				block = 16
				gain = .375
			}
			stride, sc := (cols+1)/2, (cols+block-1)/block
			all := make([]byte, groups*rows*(stride+sc))
			codes, scales := all[:groups*rows*stride], all[groups*rows*stride:]
			for i := range codes {
				codes[i] = byte(i*37 + 5)
			}
			for i := range scales {
				if f == 3 {
					scales[i] = byte(44 + i%20)
				} else {
					scales[i] = byte(124 + i%7)
				}
			}
			buf = all
			for g := range groups {
				a, b, u := codes[g*rows*stride:(g+1)*rows*stride], scales[g*rows*sc:(g+1)*rows*sc], x[g*cols:(g+1)*cols]
				var y []float32
				var err error
				if f == 3 {
					y, err = NVFP4MatVec(a, b, gain, u, rows, cols)
				} else {
					y, err = MXFP4MatVec(a, b, u, rows, cols)
				}
				if err != nil {
					t.Fatal(err)
				}
				want = append(want, y...)
			}
		}
		id, err := d.Upload(buf)
		if err != nil {
			t.Fatal(err)
		}
		y, err := d.MatVec(id, f, rows, cols, groups, gain, x)
		if err != nil {
			t.Fatal(f, err)
		}
		closeDeviceValues(t, y, want)
		if f >= 3 {
			buf[len(buf)-1] = 255
			if err = d.Replace(id, buf); err != nil {
				t.Fatal(err)
			}
			if _, err = d.MatVec(id, f, rows, cols, groups, gain, x); err == nil {
				t.Fatal("invalid FP4 scale accepted")
			}
		}
		if err = d.Free(id); err != nil {
			t.Fatal(err)
		}
		if _, err = d.MatVec(id, f, rows, cols, groups, gain, x); err == nil {
			t.Fatal("stale handle accepted")
		}
	}
}

func TestDeviceDecoderParity(t *testing.T) {
	for _, name := range []string{"nano", "small"} {
		t.Run(name, func(t *testing.T) {
			var c Config
			var w *Weights
			if name == "nano" {
				c, w = nanoFixture(t)
			} else {
				c, w = smallDecoderConfig(), decoderTestWeights(t)
			}
			for _, budget := range []uint64{0, 544, 4096} {
				dev := testDevice(t)
				ref, err := NewDecoder(c, w, 4)
				if err != nil {
					t.Fatal(err)
				}
				fast, err := NewGPUDecoder(c, w, 4, dev, 1024*1024, budget)
				if err != nil {
					t.Fatal(err)
				}
				for run := 0; run < 2; run++ {
					ref.Reset()
					fast.Reset()
					for i, id := range []int{0, 1, 2, 1} {
						y, err := ref.Step(id)
						if err != nil {
							t.Fatal(err)
						}
						if run == 1 && i < 2 {
							if err := fast.Consume(id); err != nil {
								t.Fatal(err)
							}
							continue
						}
						z, err := fast.Step(id)
						if err != nil {
							t.Fatal(err)
						}
						closeDeviceValues(t, z, y)
					}
					if name == "small" {
						if err = fast.Truncate(2); err != nil {
							t.Fatal(err)
						}
						if err = ref.Truncate(2); err != nil {
							t.Fatal(err)
						}
						z, err := fast.Step(0)
						if err != nil {
							t.Fatal(err)
						}
						y, err := ref.Step(0)
						if err != nil {
							t.Fatal(err)
						}
						closeDeviceValues(t, z, y)
					}
				}
				st := fast.DeviceStats()
				if name == "nano" && (st.KVBytes != 4*4*4 || st.RecurrentBytes != 2*2*4) ||
					name == "small" && (st.KVBytes != 2*4*6*4 || st.RecurrentBytes != 0) {
					t.Fatalf("unexpected device state bytes %+v", st)
				}
				if st.ExpertBytes > budget || st.ExpertMisses == 0 || st.DenseHits == 0 || budget == 4096 && st.ExpertHits == 0 {
					t.Fatal(st)
				}
				if err = dev.Close(); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}
func TestDeviceLongAttention(t *testing.T) {
	d := testDevice(t)
	for _, extra := range []int{0, 64} {
		const heads, dim, n = 3, 256, 83
		var keys, values [][]float32
		for pos := range n {
			makeRow := func(count, seed int) []float32 {
				a := make([]float32, count)
				for j := range a {
					a[j] = float32(math.Sin(float64(seed+j) * .09))
				}
				return a
			}
			q, k, v := makeRow(heads*(dim+extra), pos), makeRow(dim+extra, 2*pos), makeRow(dim, 3*pos)
			if extra > 0 {
				v = k[:dim]
			}
			keys = append(keys, k)
			values = append(values, v)
			var idx []int
			if pos == n-1 && extra == 0 {
				idx = []int{0, 1, 3, 5, 13, 20, 27, 30, 38, 44, 45, 51, 55, 60, 63, 70, 71, 78, 82}
			}
			got, err := d.Attention(extra, pos, n, heads, dim, extra, .05, q, k, v, idx)
			if err != nil {
				t.Fatal(err)
			}
			if pos != n-1 && pos != n-2 {
				continue
			}
			if idx == nil {
				for i := range pos + 1 {
					idx = append(idx, i)
				}
			}
			want := make([]float32, heads*dim)
			for h := range heads {
				var total float64
				for _, i := range idx {
					var dot float64
					for j, x := range keys[i] {
						dot += float64(x) * float64(q[h*(dim+extra)+j])
					}
					w := math.Exp(.05 * dot)
					total += w
					for j, x := range values[i] {
						want[h*dim+j] += float32(w) * x
					}
				}
				for j := range dim {
					want[h*dim+j] /= float32(total)
				}
			}
			closeDeviceValues(t, got, want)
		}
	}
}

// Exercise the actual Nano cutoff while keeping the synthetic values
// analytically tractable. The first sparse row drops position zero.
func TestDeviceNanoSparseTransition(t *testing.T) {
	dev := testDevice(t)
	const k = 2048
	a := &nanoMQA{heads: 1, headDim: 2, indexHeads: 1, indexDim: 1, topK: k, capacity: k + 1}
	a.attend = func(q, key, v []float32, positions []int) ([]float32, error) {
		if a.length < k && positions != nil {
			t.Fatal("selected too early")
		}
		if a.length == k && (len(positions) != k || positions[0] != 1 || positions[k-1] != k) {
			t.Fatalf("wrong sparse rows %v", positions)
		}
		return dev.Attention(0, a.length, a.capacity, 1, 2, 0, 1, q, key, v, positions)
	}
	for i := range k + 1 {
		v := []float32{1, 2}
		if i == 0 {
			v[0] += k
		}
		y, err := a.step([]float32{0, 0}, []float32{0, 0}, v, []float32{1}, []float32{float32(i)}, []float32{1})
		if err != nil {
			t.Fatalf("step %d: %v", i, err)
		}
		if i == k-1 {
			closeDeviceValues(t, y, []float32{2, 2})
		}
		if i == k {
			closeDeviceValues(t, y, []float32{1, 2})
		}
	}
}
