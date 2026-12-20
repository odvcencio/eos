package qwen3tts

import (
	"fmt"
	"strings"
)

// Tokenizer is the minimal tokenization contract needed by Qwen3-TTS prompt building.
type Tokenizer interface {
	Encode(text string) []int32
}

// PromptPrefixKey uniquely identifies the cacheable prompt prefix
// (instruct + role + codec language tag + speaker + codec_pad).
type PromptPrefixKey struct {
	Speaker  string
	Language string
	Instruct string
	HasRefSpk bool
}

// PromptRequest describes a single TTS utterance to convert into Talker input embeddings.
type PromptRequest struct {
	Text                string
	Language            string
	Speaker             string
	Instruct            string
	NonStreamingMode    bool
	RefText             string
	RefCode             []int32 // flattened [RefFrames, numCodeGroups]
	RefFrames           int
	RefSpeakerEmbedding []float32 // optional Base x-vector / ICL speaker embedding [talkerHidden]
	XVectorOnly         bool
}

// BuiltPrompt holds the exact embedding sequence matching Qwen3TTSForConditionalGeneration.generate.
type BuiltPrompt struct {
	PrefixKey    PromptPrefixKey
	PrefixEmbeds []float32 // [PrefixTokens, talkerHidden] — cacheable across lines
	PrefixTokens int
	SuffixEmbeds []float32 // [SuffixTokens, talkerHidden] — utterance-specific
	SuffixTokens int
	TrailingText []float32 // [TrailingTokens, talkerHidden]
	TrailingLen  int
	TTSPadEmbed  []float32 // [talkerHidden]
	TTSEOSEmbed  []float32 // [talkerHidden]
}

// BuildAssistantText matches Qwen3TTSModel._build_assistant_text.
func BuildAssistantText(text string) string {
	return "<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
}

// BuildRefText matches Qwen3TTSModel._build_ref_text.
func BuildRefText(text string) string {
	return "<|im_start|>assistant\n" + text + "<|im_end|>\n"
}

// BuildInstructText matches Qwen3TTSModel._build_instruct_text.
func BuildInstructText(instruct string) string {
	return "<|im_start|>user\n" + instruct + "<|im_end|>\n"
}

// ProjectTextToken computes ResizeMLP(text_embedding(id)) = linear_fc2(SiLU(linear_fc1(emb))).
func (tw *TalkerWeights) ProjectTextToken(id int32) ([]float32, error) {
	raw := make([]float32, tw.TextHiddenSize)
	if err := tw.TextEmbedding.LookupInto(raw, id); err != nil {
		return nil, err
	}
	return tw.applyTextProjection(raw), nil
}

// ProjectTextTokens computes ResizeMLP(text_embedding(ids)) as flattened [len(ids), talkerHidden].
func (tw *TalkerWeights) ProjectTextTokens(ids []int32) ([]float32, error) {
	H := tw.TalkerHiddenDim
	out := make([]float32, len(ids)*H)
	raw := make([]float32, tw.TextHiddenSize)
	mid := make([]float32, tw.TextProjFC1.Rows)
	for i, id := range ids {
		if err := tw.TextEmbedding.LookupInto(raw, id); err != nil {
			return nil, err
		}
		tw.TextProjFC1.MatVec(mid, raw)
		for j := range mid {
			mid[j] = siluF32(mid[j])
		}
		tw.TextProjFC2.MatVec(out[i*H:(i+1)*H], mid)
	}
	return out, nil
}

func (tw *TalkerWeights) applyTextProjection(raw []float32) []float32 {
	mid := make([]float32, tw.TextProjFC1.Rows)
	tw.TextProjFC1.MatVec(mid, raw)
	for i := range mid {
		mid[i] = siluF32(mid[i])
	}
	out := make([]float32, tw.TalkerHiddenDim)
	tw.TextProjFC2.MatVec(out, mid)
	return out
}

func (tw *TalkerWeights) codecEmbed(id int32) ([]float32, error) {
	out := make([]float32, tw.TalkerHiddenDim)
	if err := tw.CodecEmbedding.LookupInto(out, id); err != nil {
		return nil, err
	}
	return out, nil
}

// sumCodecFrameEmbeds computes talker_codec_embed(code[0]) + sum_{g=1..G-1} cp_codec_embed[g-1](code[g]).
func (tw *TalkerWeights) sumCodecFrameEmbeds(codes []int32) ([]float32, error) {
	H := tw.TalkerHiddenDim
	out := make([]float32, H)
	if err := tw.CodecEmbedding.AddInto(out, codes[0]); err != nil {
		return nil, err
	}
	for g := 1; g < len(codes); g++ {
		if err := tw.CodePredictor.CodecEmbedding[g-1].AddInto(out, codes[g]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// BuildPrompt constructs the exact prefix, suffix, and trailing text embeddings
// matching Qwen3TTSForConditionalGeneration.generate (lines 2075-2235).
func BuildPrompt(cfg *Config, tw *TalkerWeights, tok Tokenizer, req PromptRequest) (*BuiltPrompt, error) {
	if tok == nil {
		return nil, fmt.Errorf("tokenizer is nil")
	}
	if req.Text == "" {
		return nil, fmt.Errorf("text is empty")
	}
	H := tw.TalkerHiddenDim
	tc := &cfg.Talker

	lang := strings.ToLower(strings.TrimSpace(req.Language))
	if lang == "" {
		lang = "auto"
	}
	speaker := strings.ToLower(strings.TrimSpace(req.Speaker))
	instruct := req.Instruct
	if !cfg.SupportsInstruct() {
		instruct = ""
	}

	langID, hasLangID, err := cfg.ResolveLanguageID(lang, speaker)
	if err != nil {
		return nil, err
	}

	var speakerEmbed []float32
	if len(req.RefSpeakerEmbedding) > 0 {
		if len(req.RefSpeakerEmbedding) != H {
			return nil, fmt.Errorf("ref_speaker_embedding length %d != talker hidden size %d", len(req.RefSpeakerEmbedding), H)
		}
		speakerEmbed = req.RefSpeakerEmbedding
	} else if speaker != "" {
		spkID, hasSpk, err := cfg.ResolveSpeakerID(speaker)
		if err != nil {
			return nil, err
		}
		if hasSpk {
			speakerEmbed, err = tw.codecEmbed(spkID)
			if err != nil {
				return nil, fmt.Errorf("speaker embedding id %d: %w", spkID, err)
			}
		}
	}

	// Tokenize assistant text: "<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
	assistantIDs := tok.Encode(BuildAssistantText(req.Text))
	if len(assistantIDs) < 8 {
		return nil, fmt.Errorf("tokenized assistant prompt too short (%d tokens); ensure <|im_start|> and <|im_end|> are added tokens", len(assistantIDs))
	}
	roleIDs := assistantIDs[:3]
	textIDs := assistantIDs[3 : len(assistantIDs)-5]

	ttsBOSEmbed, err := tw.ProjectTextToken(cfg.TTSBOSTokenID)
	if err != nil {
		return nil, fmt.Errorf("tts_bos embedding: %w", err)
	}
	ttsEOSEmbed, err := tw.ProjectTextToken(cfg.TTSEOSTokenID)
	if err != nil {
		return nil, fmt.Errorf("tts_eos embedding: %w", err)
	}
	ttsPadEmbed, err := tw.ProjectTextToken(cfg.TTSPadTokenID)
	if err != nil {
		return nil, fmt.Errorf("tts_pad embedding: %w", err)
	}

	codecPadEmbed, err := tw.codecEmbed(tc.CodecPadID)
	if err != nil {
		return nil, fmt.Errorf("codec_pad embedding: %w", err)
	}
	codecBOSEmbed, err := tw.codecEmbed(tc.CodecBOSID)
	if err != nil {
		return nil, fmt.Errorf("codec_bos embedding: %w", err)
	}

	// --- Cacheable Prefix: [instruct_embed?] + role_embed + (tts_pad*N + tts_bos) + codec_prefill[:-1] ---
	var prefix []float32
	if instruct != "" {
		instructIDs := tok.Encode(BuildInstructText(instruct))
		insEmbeds, err := tw.ProjectTextTokens(instructIDs)
		if err != nil {
			return nil, fmt.Errorf("instruct embeddings: %w", err)
		}
		prefix = append(prefix, insEmbeds...)
	}

	roleEmbeds, err := tw.ProjectTextTokens(roleIDs)
	if err != nil {
		return nil, fmt.Errorf("role embeddings: %w", err)
	}
	prefix = append(prefix, roleEmbeds...)

	var codecPrefillIDs []int32
	if !hasLangID {
		codecPrefillIDs = []int32{tc.CodecNoThinkID, tc.CodecThinkBOSID, tc.CodecThinkEOSID}
	} else {
		codecPrefillIDs = []int32{tc.CodecThinkID, tc.CodecThinkBOSID, langID, tc.CodecThinkEOSID}
	}
	var codecSeq [][]float32
	for _, id := range codecPrefillIDs {
		e, err := tw.codecEmbed(id)
		if err != nil {
			return nil, fmt.Errorf("codec prefill id %d: %w", id, err)
		}
		codecSeq = append(codecSeq, e)
	}
	if speakerEmbed != nil {
		codecSeq = append(codecSeq, speakerEmbed)
	}
	codecSeq = append(codecSeq, codecPadEmbed, codecBOSEmbed)

	// (tts_pad * (len(codecSeq) - 2) + tts_bos) + codecSeq[:-1]
	nPad := len(codecSeq) - 2
	for i := 0; i < len(codecSeq)-1; i++ {
		textSide := ttsPadEmbed
		if i == nPad {
			textSide = ttsBOSEmbed
		}
		for d := 0; d < H; d++ {
			prefix = append(prefix, textSide[d]+codecSeq[i][d])
		}
	}

	// --- Utterance-specific Suffix & Trailing Text Hidden ---
	var suffix []float32
	var trailing []float32

	iclMode := len(req.RefCode) > 0 && req.RefFrames > 0 && !req.XVectorOnly
	if iclMode {
		numGroups := tc.NumCodeGroups
		if len(req.RefCode) != req.RefFrames*numGroups {
			return nil, fmt.Errorf("ref_code length %d != ref_frames (%d) * num_code_groups (%d)",
				len(req.RefCode), req.RefFrames, numGroups)
		}
		if req.RefText == "" {
			return nil, fmt.Errorf("ref_text is required for ICL voice cloning mode")
		}
		refIDsAll := tok.Encode(BuildRefText(req.RefText))
		if len(refIDsAll) < 5 {
			return nil, fmt.Errorf("tokenized ref_text too short (%d tokens)", len(refIDsAll))
		}
		refIDs := refIDsAll[3 : len(refIDsAll)-2]
		combinedTextIDs := make([]int32, 0, len(refIDs)+len(textIDs))
		combinedTextIDs = append(combinedTextIDs, refIDs...)
		combinedTextIDs = append(combinedTextIDs, textIDs...)

		textEmbeds, err := tw.ProjectTextTokens(combinedTextIDs)
		if err != nil {
			return nil, fmt.Errorf("icl text embeddings: %w", err)
		}
		textEmbeds = append(textEmbeds, ttsEOSEmbed...)
		textLen := len(textEmbeds) / H

		// codec_embed = [codec_bos] + [sum_g embed_g(ref_code[t, g])]
		codecEmbeds := make([]float32, 0, (1+req.RefFrames)*H)
		codecEmbeds = append(codecEmbeds, codecBOSEmbed...)
		for t := 0; t < req.RefFrames; t++ {
			frame := req.RefCode[t*numGroups : (t+1)*numGroups]
			fe, err := tw.sumCodecFrameEmbeds(frame)
			if err != nil {
				return nil, fmt.Errorf("icl ref_code frame %d: %w", t, err)
			}
			codecEmbeds = append(codecEmbeds, fe...)
		}
		codecLen := len(codecEmbeds) / H

		if req.NonStreamingMode {
			// (text_embed + codec_pad) concat (codec_embed + tts_pad)
			for t := 0; t < textLen; t++ {
				for d := 0; d < H; d++ {
					suffix = append(suffix, textEmbeds[t*H+d]+codecPadEmbed[d])
				}
			}
			for t := 0; t < codecLen; t++ {
				for d := 0; d < H; d++ {
					suffix = append(suffix, codecEmbeds[t*H+d]+ttsPadEmbed[d])
				}
			}
			trailing = append(trailing, ttsPadEmbed...)
		} else {
			if textLen > codecLen {
				for t := 0; t < codecLen; t++ {
					for d := 0; d < H; d++ {
						suffix = append(suffix, textEmbeds[t*H+d]+codecEmbeds[t*H+d])
					}
				}
				trailing = append(trailing, textEmbeds[codecLen*H:]...)
			} else {
				for t := 0; t < codecLen; t++ {
					for d := 0; d < H; d++ {
						tv := ttsPadEmbed[d]
						if t < textLen {
							tv = textEmbeds[t*H+d]
						}
						suffix = append(suffix, tv+codecEmbeds[t*H+d])
					}
				}
				trailing = append(trailing, ttsPadEmbed...)
			}
		}
	} else {
		if req.NonStreamingMode {
			// (text_tokens + tts_eos) + codec_pad, followed by tts_pad + codec_bos
			textEmbeds, err := tw.ProjectTextTokens(textIDs)
			if err != nil {
				return nil, fmt.Errorf("text embeddings: %w", err)
			}
			textEmbeds = append(textEmbeds, ttsEOSEmbed...)
			textLen := len(textEmbeds) / H
			for t := 0; t < textLen; t++ {
				for d := 0; d < H; d++ {
					suffix = append(suffix, textEmbeds[t*H+d]+codecPadEmbed[d])
				}
			}
			for d := 0; d < H; d++ {
				suffix = append(suffix, ttsPadEmbed[d]+codecBOSEmbed[d])
			}
			trailing = append(trailing, ttsPadEmbed...)
		} else {
			// Streaming mode: first text token + codec_bos, remaining text tokens + tts_eos in trailing
			if len(textIDs) == 0 {
				for d := 0; d < H; d++ {
					suffix = append(suffix, ttsEOSEmbed[d]+codecBOSEmbed[d])
				}
				trailing = append(trailing, ttsPadEmbed...)
			} else {
				firstEmbed, err := tw.ProjectTextToken(textIDs[0])
				if err != nil {
					return nil, fmt.Errorf("first text token embedding: %w", err)
				}
				for d := 0; d < H; d++ {
					suffix = append(suffix, firstEmbed[d]+codecBOSEmbed[d])
				}
				if len(textIDs) > 1 {
					restEmbeds, err := tw.ProjectTextTokens(textIDs[1:])
					if err != nil {
						return nil, fmt.Errorf("trailing text embeddings: %w", err)
					}
					trailing = append(trailing, restEmbeds...)
				}
				trailing = append(trailing, ttsEOSEmbed...)
			}
		}
	}

	return &BuiltPrompt{
		PrefixKey: PromptPrefixKey{
			Speaker:   speaker,
			Language:  lang,
			Instruct:  instruct,
			HasRefSpk: len(req.RefSpeakerEmbedding) > 0,
		},
		PrefixEmbeds: prefix,
		PrefixTokens: len(prefix) / H,
		SuffixEmbeds: suffix,
		SuffixTokens: len(suffix) / H,
		TrailingText: trailing,
		TrailingLen:  len(trailing) / H,
		TTSPadEmbed:  ttsPadEmbed,
		TTSEOSEmbed:  ttsEOSEmbed,
	}, nil
}
