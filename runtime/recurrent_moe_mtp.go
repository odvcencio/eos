package eosruntime

import (
	"errors"
	"fmt"
	"io/fs"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

// LoadRecurrentMoEMTP attaches the stock prediction layer to an initialized target.
// The draft uses the target's token embedding and vocabulary weights.
func LoadRecurrentMoEMTP(cfg RecurrentMoETextConfig, read RecurrentMoETensorReader, experts backend.ExpertBankReader, device backend.RecurrentMoEMTPExecutor) error {
	const layer = "mtp.layers.0."
	var weights backend.RecurrentMoEMTPWeights
	for _, part := range []struct {
		normName, matrixName string
		normWidth            int
		norm                 *[]float32
		projection           *backend.Q4Projection
	}{
		{"pre_fc_norm_hidden", "fc_hidden", cfg.HiddenSize * cfg.ResidualStreams, &weights.HiddenNorm, &weights.Hidden},
		{"pre_fc_norm_embedding", "fc_embedding", cfg.HiddenSize, &weights.EmbeddingNorm, &weights.Embedding},
	} {
		norm, err := recurrentMoETensor(read, "mtp."+part.normName+".weight", nil, int64(part.normWidth))
		if err != nil {
			return err
		}
		for i := range norm {
			norm[i]++
		}
		*part.norm = norm
		weight, err := recurrentMoEMatrixFormat(read, "mtp."+part.matrixName+".weight", nil, cfg.HiddenSize, cfg.HiddenSize, WeightFormatQ4)
		if err != nil {
			return err
		}
		*part.projection, err = recurrentMoEQ4Projection(weight)
		if err != nil {
			return err
		}
	}
	for _, part := range []struct {
		prefix      string
		inject      bool
		destination *backend.ResidualMixWeights
	}{
		{layer + "attn_hyper_connection.", true, &weights.AttentionMix},
		{layer + "mlp_hyper_connection.", true, &weights.ExpertMix},
		{"mtp.hyper_connection_mixer.", false, &weights.OutputMix},
	} {
		mixer, err := newRecurrentMoEResidual(cfg, read, part.prefix, part.inject, WeightFormatQ4)
		if err != nil {
			return err
		}
		*part.destination, err = mixer.prefillWeights()
		if err != nil {
			return err
		}
	}
	attention, err := newRecurrentMoEAttention(cfg, read, layer+"self_attn.", WeightFormatQ4)
	if err != nil {
		return err
	}
	weights.Attention, err = attention.prefillWeights()
	if err != nil {
		return err
	}
	weights.Shared, err = recurrentMoESharedExpertBF16(read, layer+"mlp.", cfg.HiddenSize, cfg.SharedExpertWidth)
	if err != nil {
		return err
	}
	router, err := recurrentMoEBF16Matrix(read, layer+"mlp.gate.weight", cfg.NumExperts, cfg.HiddenSize)
	if err != nil {
		return err
	}
	weights.Router = router.Bytes
	weights.NormalizeTopK = cfg.NormalizeTopK == nil || *cfg.NormalizeTopK
	return device.LoadRecurrentMoEMTP(weights, experts)
}

func (m *RecurrentMoETextModel) proposeMTP(current int32, limit int, state *RecurrentMoETextState,
	device *recurrentMoEDeviceDecode, stops []int32) ([]int32, error) {
	draft := make([]int32, 0, limit)
	token := current
	var pre *recurrentMoEDraftPrefetch
	for step := range limit {
		index := int64(token)
		input, err := recurrentMoETensor(m.draftRead, m.embedTensorName(), &index, int64(m.cfg.HiddenSize))
		if errors.Is(err, fs.ErrNotExist) {
			if pre != nil {
				pre.wait()
			}
			return draft, nil
		}
		if err != nil {
			if pre != nil {
				pre.wait()
			}
			return nil, fmt.Errorf("read RecurrentMoE MTP embedding: %w", err)
		}
		if step == 0 {
			// Overlap block[0]'s 16 PLE row lookups with the GPU MTP draft round.
			pre = m.startDraftPrefetch(current, input, state, device)
		} else {
			// For MTP width >= 2, overlap block[step]'s 16 PLE row lookups with DraftResidentMTP(step).
			m.startDraftPrefetchNext(pre, token, input, state, device)
		}
		sine, cosine := device.rotary.rotary(state.position - 1 + step)
		id, ok, err := device.mtp.DraftResidentMTP(input, append(sine, cosine...), step == 0)
		if err != nil {
			if pre != nil {
				pre.wait()
			}
			return nil, err
		}
		if !ok {
			break
		}
		draft = append(draft, id)
		if id == int32(m.cfg.EndToken) || slices.Contains(stops, id) {
			break
		}
		token = id
	}
	if len(draft) > 0 {
		state.draftPre = pre
	} else if pre != nil {
		pre.wait()
	}
	return draft, nil
}
