package qwen4checkpoint

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"m31labs.dev/eos/runtime/backend"
)

const mtpExpertPrefix = "mtp.layers.0.mlp.experts."

func (s *Source) mtpBank(down bool) expertBank {
	if down {
		return expertBank{filepath.Join(s.Dir, "mtp-down.tq3g128-v1"), s.Config.HiddenSize, s.Config.ExpertWidth, backend.ExpertTQ3}
	}
	return expertBank{filepath.Join(s.Dir, "mtp-gate-up.tq3g128-v1"), 2 * s.Config.ExpertWidth, s.Config.HiddenSize, backend.ExpertTQ3}
}

// PrepareMTP prepares only the stock checkpoint's prediction layer.
func (s *Source) PrepareMTP(progress func(string)) error {
	tensors := make(map[string][]expertBank)
	for name := range s.index.WeightMap {
		if strings.HasPrefix(name, "mtp.") {
			tensors[name] = nil
		}
	}
	if len(tensors) == 0 {
		return fmt.Errorf("checkpoint does not contain Qwen4 MTP weights")
	}
	tensors[mtpExpertPrefix+"gate_up_proj"] = []expertBank{s.mtpBank(false)}
	tensors[mtpExpertPrefix+"down_proj"] = []expertBank{s.mtpBank(true)}
	pending, err := s.preparationTensors(tensors, NGramFormatBF16)
	if err != nil {
		return err
	}
	return s.prepareTensors(PrepareOptions{StreamRanges: true, Progress: progress}, pending)
}

func (s *Source) MTPExpertBanks() (backend.ExpertBankReader, error) {
	banks := [2]expertBank{s.mtpBank(false), s.mtpBank(true)}
	for _, bank := range banks {
		size := int64(s.Config.NumExperts) * int64(bank.packing.MatrixBytes(bank.rows, bank.cols))
		if !sameSize(bank.path, size) {
			return nil, fmt.Errorf("missing prepared Qwen4 MTP bank %s", bank.path)
		}
	}
	return func(layer int, down bool) ([]byte, error) {
		if layer != 0 {
			return nil, fmt.Errorf("invalid Qwen4 MTP layer %d", layer)
		}
		if down {
			return os.ReadFile(banks[1].path)
		}
		return os.ReadFile(banks[0].path)
	}, nil
}
