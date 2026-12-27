package eosruntime

import "m31labs.dev/eos/runtime/backend"

// Assemble views once after loading the checkpoint. The forward and
// backward passes continue using tensor-shaped slices. The optimizer can
// transfer their backing store in one copy each way without packing per step.
type moeAdamWTensor struct {
	param, grad, m, v *[]float32
}

type moeAdamWGroup struct {
	packed []float32
	single moeAdamWTensor
}

type moeAdamWOptimizer struct {
	acc    backend.LoopedMoETrainAccelerator
	packed backend.PackedAdamWAccelerator
	groups []moeAdamWGroup
}

func prepareMoEAdamW(params []*loraParam, acc backend.LoopedMoETrainAccelerator) moeAdamWOptimizer {
	opt := moeAdamWOptimizer{acc: acc}
	opt.packed, _ = acc.(backend.PackedAdamWAccelerator)
	limit := 0
	if opt.packed != nil {
		limit = opt.packed.AdamWPackLimit()
	}
	var pending []moeAdamWTensor
	size := 0
	flush := func() {
		if size == 0 {
			return
		}
		data := make([]float32, 4*size)
		index := 0
		for _, t := range pending {
			n := len(*t.param)
			for i, src := range [4]*[]float32{t.param, t.m, t.v, t.grad} {
				start := i*size + index
				part := data[start : start+n : start+n]
				copy(part, *src)
				*src = part
			}
			index += n
		}
		opt.groups = append(opt.groups, moeAdamWGroup{packed: data})
		pending = pending[:0]
		size = 0
	}
	add := func(t moeAdamWTensor) {
		n := len(*t.param)
		if n == 0 {
			return
		}
		if n > limit || len(*t.grad) != n || len(*t.m) != n || len(*t.v) != n {
			flush()
			opt.groups = append(opt.groups, moeAdamWGroup{single: t})
			return
		}
		if n > limit-size {
			flush()
		}
		pending = append(pending, t)
		size += n
	}
	for _, p := range params {
		add(moeAdamWTensor{&p.proj.AF32, &p.dA, &p.mA, &p.vA})
		add(moeAdamWTensor{&p.proj.BF32, &p.dB, &p.mB, &p.vB})
		if n := len(p.dBias); n > 0 {
			for _, s := range []*[]float32{&p.proj.BiasDelta, &p.mBias, &p.vBias} {
				if len(*s) != n {
					resized := moeZeroF32(n)
					copy(resized, *s)
					*s = resized
				}
			}
			add(moeAdamWTensor{&p.proj.BiasDelta, &p.dBias, &p.mBias, &p.vBias})
		}
	}
	flush()
	return opt
}

func (o *moeAdamWOptimizer) update(lr, wd float32, step int) error {
	for _, g := range o.groups {
		if g.packed != nil {
			if err := o.packed.AdamWUpdatePacked(g.packed, lr, 0.9, 0.999, 1e-8, wd, step); err != nil {
				return err
			}
		} else {
			t := g.single
			if err := moeAdamWUpdate(o.acc, *t.param, *t.grad, *t.m, *t.v, lr, wd, step); err != nil {
				return err
			}
		}
	}
	return nil
}
