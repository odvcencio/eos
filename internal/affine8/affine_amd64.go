package affine8

import "golang.org/x/sys/cpu"

var accelerated = cpu.X86.HasAVX2

//go:noescape
func apply4(dst, weights, bias, input *float32, rows, cols int, relu bool)
