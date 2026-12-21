//go:build !darwin || !cgo

package nemotronh

import "errors"

var ErrMetalUnavailable = errors.New("nemotronh: Metal backend requires darwin with cgo")

type MetalEngine struct {
	DeviceName string
}

func NewMetalEngine() (*MetalEngine, error) { return nil, ErrMetalUnavailable }
func (e *MetalEngine) Close()               {}
