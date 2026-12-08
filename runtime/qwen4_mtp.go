package eosruntime

import (
	"errors"
	"fmt"
	"io/fs"
	"slices"

	"m31labs.dev/eos/runtime/backend"
)

// LoadQwen4MTP attaches the stock prediction layer to an initialized target.
// The draft uses the target's token embedding and vocabulary weights.
func LoadQwen4MTP(cfg Qwen4TextConfig, read Qwen4TensorReader, experts backend.ExpertBankReader, device backend.Qwen4MTPExecutor) error {
	const layer = "mtp.layers.0."
	var weights backend.Qwen4MTPWeights
	for _, part := range []struct {
		normName, matrixName string
		normWidth            int
		norm                 *[]float32
		projection           *backend.Q4Projection
	}{
		{"pre_fc_norm_hidden", "fc_hidden", cfg.HiddenSize * cfg.ResidualStreams, &weights.HiddenNorm, &weights.Hidden},
		{"pre_fc_norm_embedding", "fc_embedding", cfg.HiddenSize, &weights.EmbeddingNorm, &weights.Embedding},
	} {
		norm, err := qwen4Tensor(read, "mtp."+part.normName+".weight", nil, int64(part.normWidth))
		if err != nil {
			return err
		}
		for i := range norm {
			norm[i]++
		}
		*part.norm = norm
		weight, err := qwen4MatrixFormat(read, "mtp."+part.matrixName+".weight", nil, cfg.HiddenSize, cfg.HiddenSize, WeightFormatQ4)
		if err != nil {
			return err
		}
		*part.projection, err = qwen4Q4Projection(weight)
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
		mixer, err := newQwen4Residual(cfg, read, part.prefix, part.inject, WeightFormatQ4)
		if err != nil {
			return err
		}
		*part.destination, err = mixer.prefillWeights()
		if err != nil {
			return err
		}
	}
	attention, err := newQwen4Attention(cfg, read, layer+"self_attn.", WeightFormatQ4)
	if err != nil {
		return err
	}
	weights.Attention, err = attention.prefillWeights()
	if err != nil {
		return err
	}
	weights.Shared, err = qwen4SharedExpertBF16(read, layer+"mlp.", cfg.HiddenSize, cfg.SharedExpertWidth)
	if err != nil {
		return err
	}
	router, err := qwen4BF16Matrix(read, layer+"mlp.gate.weight", cfg.NumExperts, cfg.HiddenSize)
	if err != nil {
		return err
	}
	weights.Router = router.Bytes
	weights.NormalizeTopK = cfg.NormalizeTopK == nil || *cfg.NormalizeTopK
	return device.LoadQwen4MTP(weights, experts)
}

func (m *Qwen4TextModel) proposeMTP(current int32, limit int, state *Qwen4TextState,
	device *qwen4DeviceDecode, stops []int32) ([]int32, error) {
	draft := make([]int32, 0, limit)
	token := current
	var pre *qwen4DraftPrefetch
	for step := range limit {
		index := int64(token)
		input, err := qwen4Tensor(m.draftRead, qwen4LanguageModel+"embed_tokens.weight", &index, int64(m.cfg.HiddenSize))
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
			return nil, fmt.Errorf("read Qwen4 MTP embedding: %w", err)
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
