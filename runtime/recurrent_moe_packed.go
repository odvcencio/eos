package eosruntime

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"

	"m31labs.dev/eos/runtime/backend"
	"m31labs.dev/turboquant"
)

const RecurrentMoEQ4GroupSize = backend.RoutedQ4GroupSize

type RecurrentMoEPackedExpertReader func(layer, id int) (backend.Q4ExpertPage, error)

// This deterministic three-round rotation is part of the tq3g128-v1 layout.
var recurrentMoETQ3Quantizer = turboquant.NewHadamardRoundsWithSeed(backend.RoutedTQ3GroupSize, 3, 3, 42)

func RecurrentMoETQ3Spec() turboquant.QuantizerSpec { return recurrentMoETQ3Quantizer.Spec() }

// PackRecurrentMoEExpertMatrix quantizes one matrix slice in a fused expert bank.
func PackRecurrentMoEExpertMatrix(data SafeTensorData, rows, cols int) ([]byte, error) {
	return PackRecurrentMoEExpertWeights(data, rows, cols, backend.ExpertQ4)
}

// PackRecurrentMoEExpertWeights packs one fused expert slice in the selected layout.
func PackRecurrentMoEExpertWeights(data SafeTensorData, rows, cols int, packing backend.ExpertPacking) ([]byte, error) {
	if _, err := backend.ParseExpertPacking(string(packing)); err != nil {
		return nil, err
	}
	if rows <= 0 || cols <= 0 || cols%packing.GroupSize() != 0 || !slices.Equal(data.Shape, []int64{int64(rows), int64(cols)}) {
		return nil, fmt.Errorf("RecurrentMoE packed matrix %s has shape %v, want group-aligned [%d %d]", data.Name, data.Shape, rows, cols)
	}
	values, err := decodeSafeTensorFloat32Values(data)
	if err != nil {
		return nil, err
	}
	if packing == backend.ExpertTQ3 {
		group := packing.GroupSize()
		blockBytes := turboquant.PackedSize(group, 3)
		codes := len(values) * 3 / 8
		out := make([]byte, packing.MatrixBytes(rows, cols))
		for i := range len(values) / group {
			norm := recurrentMoETQ3Quantizer.QuantizeTo(out[i*blockBytes:(i+1)*blockBytes], values[i*group:(i+1)*group])
			binary.LittleEndian.PutUint32(out[codes+i*4:], math.Float32bits(norm))
		}
		return out, nil
	}
	weight, err := QuantizeLinearWeight(rows, cols, values, WeightFormatQ4, RecurrentMoEQ4GroupSize)
	if err != nil {
		return nil, err
	}
	out := make([]byte, backend.Q4PageMatrixBytes(rows, cols))
	copy(out, weight.Q4)
	for i, scale := range weight.Scales {
		binary.LittleEndian.PutUint32(out[len(weight.Q4)+i*4:], math.Float32bits(scale))
	}
	return out, nil
}

func recurrentMoEPackedMatrix(raw []byte, rows, cols int) (*LinearWeight, error) {
	if len(raw) != backend.Q4PageMatrixBytes(rows, cols) {
		return nil, fmt.Errorf("RecurrentMoE expert page has %d bytes for [%d %d]", len(raw), rows, cols)
	}
	q4Len := rows * cols / 2
	scales := make([]float32, (len(raw)-q4Len)/4)
	for i := range scales {
		scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[q4Len+i*4:]))
	}
	return &LinearWeight{Format: WeightFormatQ4, GroupSize: RecurrentMoEQ4GroupSize, Rows: rows, Cols: cols, Q4: raw[:q4Len], Scales: scales}, nil
}

func (m *RecurrentMoEMoE) forwardPacked(dst, x []float32, routes []RecurrentMoERoute) error {
	pages := make([]backend.Q4ExpertPage, len(routes))
	weights := make([]float32, len(routes))
	for i, route := range routes {
		page, err := m.packed(m.layer, route.Expert)
		if err != nil {
			return fmt.Errorf("read layer %d expert %d: %w", m.layer, route.Expert, err)
		}
		pages[i], weights[i] = page, route.Weight
	}
	if m.accelerator != nil {
		return m.accelerator.Forward(dst, x, weights, pages)
	}
	gateUp := make([]float32, m.width*2)
	partial := make([]float32, m.hidden)
	for i, page := range pages {
		gu, err := recurrentMoEPackedMatrix(page.GateUp, m.width*2, m.hidden)
		if err != nil {
			return err
		}
		down, err := recurrentMoEPackedMatrix(page.Down, m.hidden, m.width)
		if err != nil {
			return err
		}
		gu.MatVec(gateUp, x, nil)
		for j, g := range gateUp[:m.width] {
			gateUp[j] = g * recurrentMoESigmoid(g) * gateUp[m.width+j]
		}
		down.MatVec(partial, gateUp[:m.width], nil)
		for j, value := range partial {
			dst[j] += value * weights[i]
		}
	}
	return nil
}
