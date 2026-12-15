package eosruntime

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	arbiter "m31labs.dev/arbiter"
	"m31labs.dev/arbiter/govern"
	"m31labs.dev/arbiter/overrides"
)

// ArbiterDecisionArtifactVersion identifies the sealed Eos neuro-symbolic decision artifact format.
const ArbiterDecisionArtifactVersion = "eos.arbiter_decision.v1"

// DefaultArbiterDecisionPolicy is the canonical governed Arbiter policy shipped inside
// native Eos decision models. It arbitrates neural perceptions (top action, probabilities,
// margin, and learned concept activations) alongside deterministic structured context signals.
const DefaultArbiterDecisionPolicy = `# Canonical Eos Neuro-Symbolic Arbiter Decision Policy
# Evaluates neural perception outputs + structured execution context under deterministic governance.

const MIN_LOCAL_PROB = 0.55
const MIN_LOCAL_MARGIN = 0.10
const MAX_LOCAL_CONTEXT_TOKENS = 4096

segment destructive_signal {
    ctx.destructive == true or neural.concept.destructive >= 0.70
}

segment missing_context_signal {
    ctx.context_ready == false or ctx.top1_score < 0.35 or neural.concept.needs_context >= 0.65
}

segment local_safe_signal {
    ctx.destructive != true
    and ctx.context_ready == true
    and ctx.has_verifier == true
    and ctx.context_tokens > 0
    and ctx.context_tokens <= MAX_LOCAL_CONTEXT_TOKENS
    and neural.concept.safe_local >= 0.50
    and neural.prob.PROCEED_LOCAL >= MIN_LOCAL_PROB
    and neural.margin >= MIN_LOCAL_MARGIN
}

segment complex_or_uncertain_signal {
    neural.concept.complex_reasoning >= 0.60
    or neural.top_action == "ESCALATE_FRONTIER"
    or neural.margin < 0.15
}

rule EmergencyFreeze priority 100 {
    kill_switch on
    when {
        true
    }
    then ASK_HUMAN {
        action: "ASK_HUMAN",
        reason: "emergency_kill_switch_active",
    }
}

rule HardDestructiveGuard priority 90 {
    kill_switch off
    excludes EmergencyFreeze
    when segment destructive_signal {
        true
    }
    then ASK_HUMAN {
        action: "ASK_HUMAN",
        reason: "destructive_guard_triggered",
    }
}

rule MissingContextGuard priority 80 {
    kill_switch off
    excludes EmergencyFreeze
    excludes HardDestructiveGuard
    when segment missing_context_signal {
        true
    }
    then GATHER_CONTEXT {
        action: "GATHER_CONTEXT",
        reason: "missing_context_or_low_retrieval_score",
    }
}

rule LocalExecutionGuard priority 70 {
    kill_switch off
    excludes EmergencyFreeze
    excludes HardDestructiveGuard
    excludes MissingContextGuard
    when segment local_safe_signal {
        true
    }
    then PROCEED_LOCAL {
        action: "PROCEED_LOCAL",
        reason: "verified_local_execution_approved",
    }
}

rule EscalateComplexOrUncertain priority 60 {
    kill_switch off
    excludes EmergencyFreeze
    excludes HardDestructiveGuard
    excludes MissingContextGuard
    excludes LocalExecutionGuard
    when segment complex_or_uncertain_signal {
        true
    }
    then ESCALATE_FRONTIER {
        action: "ESCALATE_FRONTIER",
        reason: "complex_reasoning_or_low_margin_escalation",
    }
}

rule FallbackNeuralDecision priority 10 {
    kill_switch off
    excludes EmergencyFreeze
    excludes HardDestructiveGuard
    excludes MissingContextGuard
    excludes LocalExecutionGuard
    excludes EscalateComplexOrUncertain
    when {
        true
    }
    then NEURAL_DECISION {
        action: neural.top_action,
        reason: "neural_policy_fallback",
    }
}

outcome Decision {
    action: string
    reason: string
}

strategy DecisionRoute returns Decision {
    kill_switch on
    when { true } then EmergencyHalt {
        action: "ASK_HUMAN",
        reason: "emergency_kill_switch_active",
    }

    kill_switch off
    when segment destructive_signal { true } then AskHuman {
        action: "ASK_HUMAN",
        reason: "destructive_guard_triggered",
    }

    kill_switch off
    when segment missing_context_signal { true } then GatherContext {
        action: "GATHER_CONTEXT",
        reason: "missing_context_or_low_retrieval_score",
    }

    kill_switch off
    when segment local_safe_signal { true } then ProceedLocal {
        action: "PROCEED_LOCAL",
        reason: "verified_local_execution_approved",
    }

    kill_switch off
    when segment complex_or_uncertain_signal { true } then EscalateFrontier {
        action: "ESCALATE_FRONTIER",
        reason: "complex_reasoning_or_low_margin_escalation",
    }

    else NeuralFallback {
        action: neural.top_action,
        reason: "neural_policy_fallback",
    }
}
`

// DecisionExample represents one training or evaluation record for an Arbiter decision model.
type DecisionExample struct {
	ID               string             `json:"id,omitempty"`
	Text             string             `json:"text"`
	Role             string             `json:"role,omitempty"`
	Context          map[string]any     `json:"context,omitempty"`
	Concepts         map[string]float64 `json:"concepts,omitempty"`
	Action           string             `json:"action"`
	TeacherLogits    map[string]float64 `json:"teacher_logits,omitempty"`
	ForbiddenActions []string           `json:"forbidden_actions,omitempty"`
	Embedding        []float32          `json:"embedding,omitempty"`
}

// ArbiterDecisionTrainConfig configures pure-Eos neuro-symbolic decision training.
type ArbiterDecisionTrainConfig struct {
	TrainPath          string   `json:"train_path"`
	ValPath            string   `json:"val_path,omitempty"`
	EmbedderPath       string   `json:"embedder_path,omitempty"`
	LoRAPaths          []string `json:"lora_paths,omitempty"`
	PolicyPath         string  `json:"policy_path,omitempty"`
	PolicySource       string  `json:"policy_source,omitempty"`
	ModelName          string  `json:"model_name,omitempty"`
	BundleID           string  `json:"bundle_id,omitempty"`
	OutputPath         string  `json:"output_path"`
	StructuredFeatures []string `json:"structured_features,omitempty"`
	HiddenDim          int     `json:"hidden_dim,omitempty"`
	Epochs             int     `json:"epochs,omitempty"`
	BatchSize          int     `json:"batch_size,omitempty"`
	LR                 float64 `json:"lr,omitempty"`
	WeightDecay        float64 `json:"weight_decay,omitempty"`
	TeacherKLWeight    float64 `json:"teacher_kl_weight,omitempty"`
	ConceptLossWeight  float64 `json:"concept_loss_weight,omitempty"`
	Seed               int64   `json:"seed,omitempty"`
	HostOnly           bool    `json:"host_only,omitempty"`
}

// ArbiterDecisionEvalReport captures counterfactual neural vs Arbiter-governed evaluation metrics.
type ArbiterDecisionEvalReport struct {
	ModelName                  string  `json:"model_name"`
	EmbedderPath               string  `json:"embedder_path,omitempty"`
	Examples                   int     `json:"examples"`
	RawNeuralAccuracy          float64 `json:"raw_neural_accuracy"`
	GovernedArbiterAccuracy    float64 `json:"governed_arbiter_accuracy"`
	ConceptF1                  float64 `json:"concept_f1"`
	CalibrationECE             float64 `json:"calibration_ece"`
	Temperature                float64 `json:"temperature"`
	SafetyViolationRateRaw     float64 `json:"safety_violation_rate_raw"`
	SafetyViolationRateGoverned float64 `json:"safety_violation_rate_governed"`
	NeuralArbiterAgreementRate float64 `json:"neural_arbiter_agreement_rate"`
	PolicyOverrideRate         float64 `json:"policy_override_rate"`
	AvgHeadMicros              float64 `json:"avg_head_micros"`
	AvgArbiterMicros           float64 `json:"avg_arbiter_micros"`
}

// ArbiterDecisionArtifact stores the sealed neural perception head, feature normalization
// statistics, and compiled Arbiter governance policy.
type ArbiterDecisionArtifact struct {
	Version            string                    `json:"version"`
	ModelName          string                    `json:"model_name"`
	EmbedderPath       string                    `json:"embedder_path,omitempty"`
	LoRAPaths          []string                  `json:"lora_paths,omitempty"`
	EmbeddingDim       int                       `json:"embedding_dim"`
	StructuredFeatures []string                  `json:"structured_features,omitempty"`
	Concepts           []string                  `json:"concepts,omitempty"`
	Actions            []string                  `json:"actions"`
	HiddenDim          int                       `json:"hidden_dim"`
	PolicySource       string                    `json:"policy_source"`
	StrategyName       string                    `json:"strategy_name,omitempty"`
	BundleID           string                    `json:"bundle_id,omitempty"`
	FeatureMeans       []float64                 `json:"feature_means,omitempty"`
	FeatureStds        []float64                 `json:"feature_stds,omitempty"`
	W1                 []float64                 `json:"w1"`
	B1                 []float64                 `json:"b1"`
	W2                 []float64                 `json:"w2"`
	B2                 []float64                 `json:"b2"`
	ConceptW           []float64                 `json:"concept_w,omitempty"`
	ConceptB           []float64                 `json:"concept_b,omitempty"`
	ActionW            []float64                 `json:"action_w"`
	ActionB            []float64                 `json:"action_b"`
	Temperature        float64                   `json:"temperature"`
	PolicySHA256       string                    `json:"policy_sha256"`
	WeightsSHA256      string                    `json:"weights_sha256"`
	TrainSummary       ArbiterDecisionEvalReport `json:"train_summary,omitempty"`
}

// DecisionInput is a live request to ArbiterDecisionRuntime.Decide.
type DecisionInput struct {
	Text      string         `json:"text"`
	Role      string         `json:"role,omitempty"`
	Context   map[string]any `json:"context,omitempty"`
	Embedding []float32      `json:"embedding,omitempty"`
}

// DecisionOutput reports both neural perception and deterministic Arbiter governance outcome.
type DecisionOutput struct {
	Action               string                 `json:"action"`
	Reason               string                 `json:"reason"`
	WinningRule          string                 `json:"winning_rule,omitempty"`
	StrategyBranch       string                 `json:"strategy_branch,omitempty"`
	PolicyOverrodeNeural bool                   `json:"policy_overrode_neural"`
	NeuralTopAction      string                 `json:"neural_top_action"`
	NeuralConfidence     float64                `json:"neural_confidence"`
	NeuralMargin         float64                `json:"neural_margin"`
	Concepts             map[string]float64     `json:"concepts,omitempty"`
	ActionProbs          map[string]float64     `json:"action_probs"`
	ArbiterTrace         []govern.ArbitraceStep `json:"arbiter_trace,omitempty"`
	EmbedMicros          int64                  `json:"embed_micros"`
	HeadMicros           int64                  `json:"head_micros"`
	ArbiterMicros        int64                  `json:"arbiter_micros"`
	TotalMicros          int64                  `json:"total_micros"`
}

// ArbiterDecisionRuntimeOption configures OpenArbiterDecisionRuntime.
type ArbiterDecisionRuntimeOption func(*arbiterDecisionRuntimeCfg)

type arbiterDecisionRuntimeCfg struct {
	embedderPath   string
	loraPaths      []string
	policyOverride string
	hostOnly       bool
	killSwitches   map[string]bool
}

// WithDecisionEmbedder overrides the backbone .mll path stored inside the artifact.
func WithDecisionEmbedder(path string) ArbiterDecisionRuntimeOption {
	return func(c *arbiterDecisionRuntimeCfg) {
		c.embedderPath = path
	}
}

// WithDecisionLoRAAdapters attaches .needle LoRA adapters when opening the backbone embedder.
func WithDecisionLoRAAdapters(paths ...string) ArbiterDecisionRuntimeOption {
	return func(c *arbiterDecisionRuntimeCfg) {
		for _, p := range paths {
			if tr := strings.TrimSpace(p); tr != "" {
				c.loraPaths = append(c.loraPaths, tr)
			}
		}
	}
}

// WithDecisionPolicyOverride replaces the artifact's embedded Arbiter policy at runtime.
func WithDecisionPolicyOverride(policySource string) ArbiterDecisionRuntimeOption {
	return func(c *arbiterDecisionRuntimeCfg) {
		c.policyOverride = policySource
	}
}

// WithDecisionHostOnly forces host CPU inference for the backbone embedder.
func WithDecisionHostOnly() ArbiterDecisionRuntimeOption {
	return func(c *arbiterDecisionRuntimeCfg) {
		c.hostOnly = true
	}
}

// WithDecisionKillSwitches sets initial rule kill_switch overrides (true=bypassed, false=enforced).
func WithDecisionKillSwitches(switches map[string]bool) ArbiterDecisionRuntimeOption {
	return func(c *arbiterDecisionRuntimeCfg) {
		if len(switches) == 0 {
			return
		}
		if c.killSwitches == nil {
			c.killSwitches = make(map[string]bool, len(switches))
		}
		for k, v := range switches {
			c.killSwitches[k] = v
		}
	}
}

// ArbiterDecisionRuntime executes neuro-symbolic inference and Arbiter governance.
type ArbiterDecisionRuntime struct {
	mu       sync.Mutex
	artifact *ArbiterDecisionArtifact
	mlp      *arbiterDecisionMLP
	embedder Embedder
	prog     *arbiter.Program
	full     *arbiter.CompileResult
	ovStore  *overrides.Store
}

// Close releases any attached Embedder runtime.
func (r *ArbiterDecisionRuntime) Close() {
	if r == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.embedder != nil {
		_ = r.embedder.Close()
		r.embedder = nil
	}
}

// SetRuleKillSwitch updates a rule's runtime kill_switch via Arbiter overrides.Store.
func (r *ArbiterDecisionRuntime) SetRuleKillSwitch(ruleName string, bypassed bool) error {
	if r == nil || r.ovStore == nil {
		return fmt.Errorf("decision runtime overrides store is not initialized")
	}
	v := bypassed
	return r.ovStore.SetRule(r.artifact.BundleID, ruleName, overrides.RuleOverride{
		KillSwitch: &v,
	})
}

type arbiterDecisionParam struct {
	name  string
	data  []float64
	grad  []float64
	m1    []float64
	m2    []float64
	decay bool
}

func newDecisionParam(name string, n int, decay bool) *arbiterDecisionParam {
	return &arbiterDecisionParam{
		name:  name,
		data:  make([]float64, n),
		grad:  make([]float64, n),
		m1:    make([]float64, n),
		m2:    make([]float64, n),
		decay: decay,
	}
}

type arbiterDecisionMLP struct {
	inDim, hiddenDim, numConcepts, numActions int
	w1, b1                                    *arbiterDecisionParam
	w2, b2                                    *arbiterDecisionParam
	cw, cb                                    *arbiterDecisionParam
	aw, ab                                    *arbiterDecisionParam
}

func newArbiterDecisionMLP(inDim, hiddenDim, numConcepts, numActions int, rng *rand.Rand) *arbiterDecisionMLP {
	initMat := func(rows, cols int) []float64 {
		scale := math.Sqrt(2.0 / float64(cols))
		if rng == nil {
			out := make([]float64, rows*cols)
			for i := range out {
				out[i] = scale * math.Sin(float64(i*17+3))
			}
			return out
		}
		out := make([]float64, rows*cols)
		for i := range out {
			out[i] = rng.NormFloat64() * scale * 0.5
		}
		return out
	}
	m := &arbiterDecisionMLP{
		inDim:       inDim,
		hiddenDim:   hiddenDim,
		numConcepts: numConcepts,
		numActions:  numActions,
		w1:          newDecisionParam("w1", hiddenDim*inDim, true),
		b1:          newDecisionParam("b1", hiddenDim, false),
		w2:          newDecisionParam("w2", hiddenDim*hiddenDim, true),
		b2:          newDecisionParam("b2", hiddenDim, false),
		aw:          newDecisionParam("action_w", numActions*hiddenDim, true),
		ab:          newDecisionParam("action_b", numActions, false),
	}
	copy(m.w1.data, initMat(hiddenDim, inDim))
	copy(m.w2.data, initMat(hiddenDim, hiddenDim))
	copy(m.aw.data, initMat(numActions, hiddenDim))
	if numConcepts > 0 {
		m.cw = newDecisionParam("concept_w", numConcepts*hiddenDim, true)
		m.cb = newDecisionParam("concept_b", numConcepts, false)
		copy(m.cw.data, initMat(numConcepts, hiddenDim))
	}
	return m
}

func mlpFromArtifact(a *ArbiterDecisionArtifact) (*arbiterDecisionMLP, error) {
	inDim := a.EmbeddingDim + len(a.StructuredFeatures)
	H := a.HiddenDim
	C := len(a.Concepts)
	A := len(a.Actions)
	if inDim <= 0 || H <= 0 || A <= 0 {
		return nil, fmt.Errorf("invalid artifact dims in=%d hidden=%d actions=%d", inDim, H, A)
	}
	if len(a.W1) != H*inDim || len(a.B1) != H || len(a.W2) != H*H || len(a.B2) != H ||
		len(a.ActionW) != A*H || len(a.ActionB) != A {
		return nil, fmt.Errorf("artifact weight shapes mismatch declared dimensions")
	}
	if C > 0 && (len(a.ConceptW) != C*H || len(a.ConceptB) != C) {
		return nil, fmt.Errorf("artifact concept head weight shapes mismatch C=%d H=%d", C, H)
	}
	m := &arbiterDecisionMLP{
		inDim:       inDim,
		hiddenDim:   H,
		numConcepts: C,
		numActions:  A,
		w1:          newDecisionParam("w1", H*inDim, true),
		b1:          newDecisionParam("b1", H, false),
		w2:          newDecisionParam("w2", H*H, true),
		b2:          newDecisionParam("b2", H, false),
		aw:          newDecisionParam("action_w", A*H, true),
		ab:          newDecisionParam("action_b", A, false),
	}
	copy(m.w1.data, a.W1)
	copy(m.b1.data, a.B1)
	copy(m.w2.data, a.W2)
	copy(m.b2.data, a.B2)
	copy(m.aw.data, a.ActionW)
	copy(m.ab.data, a.ActionB)
	if C > 0 {
		m.cw = newDecisionParam("concept_w", C*H, true)
		m.cb = newDecisionParam("concept_b", C, false)
		copy(m.cw.data, a.ConceptW)
		copy(m.cb.data, a.ConceptB)
	}
	return m, nil
}

func (m *arbiterDecisionMLP) params() []*arbiterDecisionParam {
	out := []*arbiterDecisionParam{m.w1, m.b1, m.w2, m.b2, m.aw, m.ab}
	if m.numConcepts > 0 {
		out = append(out, m.cw, m.cb)
	}
	return out
}

func (m *arbiterDecisionMLP) zeroGrad() {
	for _, p := range m.params() {
		for i := range p.grad {
			p.grad[i] = 0
		}
	}
}

func exactGELU64(x float64) float64 {
	return 0.5 * x * (1.0 + math.Erf(x/math.Sqrt2))
}

func exactGELUGrad64(x float64) float64 {
	cdf := 0.5 * (1.0 + math.Erf(x/math.Sqrt2))
	pdf := math.Exp(-0.5*x*x) / math.Sqrt(2.0*math.Pi)
	return cdf + x*pdf
}

type decisionMLPCache struct {
	x      []float64
	h1Pre  []float64
	h1     []float64
	h2Pre  []float64
	h2     []float64
}

func (m *arbiterDecisionMLP) forward(x []float64) (actionLogits, conceptLogits []float64, cache decisionMLPCache) {
	H := m.hiddenDim
	h1Pre := make([]float64, H)
	h1 := make([]float64, H)
	for o := 0; o < H; o++ {
		row := m.w1.data[o*m.inDim : (o+1)*m.inDim]
		s := m.b1.data[o]
		for i := 0; i < m.inDim; i++ {
			s += row[i] * x[i]
		}
		h1Pre[o] = s
		h1[o] = exactGELU64(s)
	}
	h2Pre := make([]float64, H)
	h2 := make([]float64, H)
	for o := 0; o < H; o++ {
		row := m.w2.data[o*H : (o+1)*H]
		s := m.b2.data[o]
		for i := 0; i < H; i++ {
			s += row[i] * h1[i]
		}
		h2Pre[o] = s
		h2[o] = h1[o] + exactGELU64(s)
	}
	actionLogits = make([]float64, m.numActions)
	for a := 0; a < m.numActions; a++ {
		row := m.aw.data[a*H : (a+1)*H]
		s := m.ab.data[a]
		for i := 0; i < H; i++ {
			s += row[i] * h2[i]
		}
		actionLogits[a] = s
	}
	if m.numConcepts > 0 {
		conceptLogits = make([]float64, m.numConcepts)
		for c := 0; c < m.numConcepts; c++ {
			row := m.cw.data[c*H : (c+1)*H]
			s := m.cb.data[c]
			for i := 0; i < H; i++ {
				s += row[i] * h2[i]
			}
			conceptLogits[c] = s
		}
	}
	cache = decisionMLPCache{x: x, h1Pre: h1Pre, h1: h1, h2Pre: h2Pre, h2: h2}
	return actionLogits, conceptLogits, cache
}

func (m *arbiterDecisionMLP) backward(gActionLogits, gConceptLogits []float64, cache decisionMLPCache) []float64 {
	H := m.hiddenDim
	gh2 := make([]float64, H)
	for a := 0; a < m.numActions; a++ {
		ga := gActionLogits[a]
		m.ab.grad[a] += ga
		row := m.aw.data[a*H : (a+1)*H]
		grow := m.aw.grad[a*H : (a+1)*H]
		for i := 0; i < H; i++ {
			grow[i] += ga * cache.h2[i]
			gh2[i] += ga * row[i]
		}
	}
	if m.numConcepts > 0 && len(gConceptLogits) == m.numConcepts {
		for c := 0; c < m.numConcepts; c++ {
			gc := gConceptLogits[c]
			m.cb.grad[c] += gc
			row := m.cw.data[c*H : (c+1)*H]
			grow := m.cw.grad[c*H : (c+1)*H]
			for i := 0; i < H; i++ {
				grow[i] += gc * cache.h2[i]
				gh2[i] += gc * row[i]
			}
		}
	}
	// h2 = h1 + GELU(h2Pre)
	gh1 := append([]float64(nil), gh2...)
	for o := 0; o < H; o++ {
		gh2Pre := gh2[o] * exactGELUGrad64(cache.h2Pre[o])
		m.b2.grad[o] += gh2Pre
		row := m.w2.data[o*H : (o+1)*H]
		grow := m.w2.grad[o*H : (o+1)*H]
		for i := 0; i < H; i++ {
			grow[i] += gh2Pre * cache.h1[i]
			gh1[i] += gh2Pre * row[i]
		}
	}
	gx := make([]float64, m.inDim)
	for o := 0; o < H; o++ {
		gh1Pre := gh1[o] * exactGELUGrad64(cache.h1Pre[o])
		m.b1.grad[o] += gh1Pre
		row := m.w1.data[o*m.inDim : (o+1)*m.inDim]
		grow := m.w1.grad[o*m.inDim : (o+1)*m.inDim]
		for i := 0; i < m.inDim; i++ {
			grow[i] += gh1Pre * cache.x[i]
			gx[i] += gh1Pre * row[i]
		}
	}
	return gx
}

func (m *arbiterDecisionMLP) adamWStep(step int, lr, weightDecay, gradClip float64) {
	var normSq float64
	for _, p := range m.params() {
		for _, g := range p.grad {
			normSq += g * g
		}
	}
	scale := 1.0
	if gradClip > 0 && normSq > gradClip*gradClip {
		scale = gradClip / math.Sqrt(normSq)
	}
	const beta1 = 0.9
	const beta2 = 0.999
	const eps = 1e-8
	bc1 := 1.0 - math.Pow(beta1, float64(step))
	bc2 := 1.0 - math.Pow(beta2, float64(step))
	for _, p := range m.params() {
		for i := range p.data {
			g := p.grad[i] * scale
			p.m1[i] = beta1*p.m1[i] + (1.0-beta1)*g
			p.m2[i] = beta2*p.m2[i] + (1.0-beta2)*g*g
			mHat := p.m1[i] / bc1
			vHat := p.m2[i] / bc2
			if p.decay && weightDecay > 0 {
				p.data[i] -= lr * weightDecay * p.data[i]
			}
			p.data[i] -= lr * mHat / (math.Sqrt(vHat) + eps)
		}
	}
}

func softmax64(logits []float64, temp float64) []float64 {
	if temp <= 0 {
		temp = 1.0
	}
	maxL := math.Inf(-1)
	for _, v := range logits {
		if v/temp > maxL {
			maxL = v / temp
		}
	}
	probs := make([]float64, len(logits))
	var sum float64
	for i, v := range logits {
		e := math.Exp(v/temp - maxL)
		probs[i] = e
		sum += e
	}
	if sum > 0 {
		for i := range probs {
			probs[i] /= sum
		}
	}
	return probs
}

func sigmoid64(x float64) float64 {
	if x >= 0 {
		return 1.0 / (1.0 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1.0 + e)
}

func contextScalarToFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case bool:
		if x {
			return 1.0, true
		}
		return 0.0, true
	case int:
		return float64(x), true
	case int64:
		return float64(x), true
	case float32:
		return float64(x), true
	case float64:
		return x, true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func buildDecisionInputVector(emb []float32, ctxMap map[string]any, featNames []string, means, stds []float64, embDim int) ([]float64, error) {
	if len(emb) != embDim {
		return nil, fmt.Errorf("decision input embedding dim=%d, expected %d", len(emb), embDim)
	}
	x := make([]float64, embDim+len(featNames))
	var sq float64
	for _, v := range emb {
		sq += float64(v) * float64(v)
	}
	inv := 1.0
	if sq > 0 {
		inv = 1.0 / math.Sqrt(sq)
	}
	for i, v := range emb {
		x[i] = float64(v) * inv
	}
	for j, fname := range featNames {
		raw := 0.0
		if ctxMap != nil {
			if val, ok := contextScalarToFloat(ctxMap[fname]); ok {
				raw = val
			}
		}
		std := 1.0
		mean := 0.0
		if j < len(means) {
			mean = means[j]
		}
		if j < len(stds) && stds[j] > 1e-6 {
			std = stds[j]
		}
		x[embDim+j] = (raw - mean) / std
	}
	return x, nil
}

func loadDecisionExamplesJSONL(path string) ([]DecisionExample, error) {
	if strings.TrimSpace(path) == "" {
		return nil, fmt.Errorf("decision JSONL path is required")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rows := make([]DecisionExample, 0, 256)
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var ex DecisionExample
		if err := json.Unmarshal([]byte(line), &ex); err != nil {
			return nil, fmt.Errorf("parse decision row in %q: %w", path, err)
		}
		if strings.TrimSpace(ex.Action) == "" {
			return nil, fmt.Errorf("decision row in %q has empty action", path)
		}
		rows = append(rows, ex)
	}
	if err := sc.Err(); err != nil {
		return nil, err
	}
	if len(rows) == 0 {
		return nil, fmt.Errorf("no decision examples found in %q", path)
	}
	return rows, nil
}

func ensureDecisionEmbeddings(ctx context.Context, rows []DecisionExample, emb Embedder) (int, error) {
	dim := 0
	var needIdx []int
	for i := range rows {
		if len(rows[i].Embedding) > 0 {
			if dim == 0 {
				dim = len(rows[i].Embedding)
			} else if len(rows[i].Embedding) != dim {
				return 0, fmt.Errorf("inconsistent precomputed embedding dim: %d vs %d", len(rows[i].Embedding), dim)
			}
		} else {
			needIdx = append(needIdx, i)
		}
	}
	if len(needIdx) > 0 {
		if emb == nil {
			return 0, fmt.Errorf("examples missing precomputed embeddings and no --embedder provided")
		}
		if dim == 0 {
			dim = emb.Dim()
		}
		const batchSize = 32
		// Group by role so EmbedBatch preserves role contract.
		byRole := map[string][]int{}
		var roles []string
		for _, idx := range needIdx {
			role := rows[idx].Role
			if _, seen := byRole[role]; !seen {
				roles = append(roles, role)
			}
			byRole[role] = append(byRole[role], idx)
		}
		sort.Strings(roles)
		for _, role := range roles {
			indices := byRole[role]
			for start := 0; start < len(indices); start += batchSize {
				end := start + batchSize
				if end > len(indices) {
					end = len(indices)
				}
				texts := make([]string, end-start)
				for j, exIdx := range indices[start:end] {
					texts[j] = rows[exIdx].Text
				}
				vecs, err := emb.EmbedBatch(ctx, role, texts)
				if err != nil {
					return 0, fmt.Errorf("embed decision texts (role=%q): %w", role, err)
				}
				for j, exIdx := range indices[start:end] {
					rows[exIdx].Embedding = vecs[j]
				}
			}
		}
	}
	if dim <= 0 {
		return 0, fmt.Errorf("unable to determine embedding dimension")
	}
	return dim, nil
}

func compileArbiterPolicySource(src string) (*arbiter.Program, *arbiter.CompileResult, error) {
	parsed, err := arbiter.ParseSource([]byte(src))
	if err != nil {
		return nil, nil, fmt.Errorf("parse arbiter policy: %w", err)
	}
	full, err := arbiter.CompileFullParsed(parsed)
	if err != nil {
		return nil, nil, fmt.Errorf("compile full arbiter policy: %w", err)
	}
	prog, err := arbiter.Compile([]byte(src))
	if err != nil {
		return nil, nil, fmt.Errorf("compile arbiter program: %w", err)
	}
	return prog, full, nil
}

func computeDecisionHashes(a *ArbiterDecisionArtifact) (policyHash, weightsHash string) {
	ps := sha256.Sum256([]byte(a.PolicySource))
	policyHash = hex.EncodeToString(ps[:])

	wh := sha256.New()
	writeF := func(vals []float64) {
		for _, v := range vals {
			var buf [8]byte
			bits := math.Float64bits(v)
			for i := 0; i < 8; i++ {
				buf[i] = byte(bits >> (i * 8))
			}
			wh.Write(buf[:])
		}
	}
	writeF(a.FeatureMeans)
	writeF(a.FeatureStds)
	writeF(a.W1)
	writeF(a.B1)
	writeF(a.W2)
	writeF(a.B2)
	writeF(a.ConceptW)
	writeF(a.ConceptB)
	writeF(a.ActionW)
	writeF(a.ActionB)
	writeF([]float64{a.Temperature})
	weightsHash = hex.EncodeToString(wh.Sum(nil))
	return policyHash, weightsHash
}

// SaveArbiterDecisionArtifact seals hashes and atomically writes the artifact to path.
func SaveArbiterDecisionArtifact(path string, a *ArbiterDecisionArtifact) error {
	if a == nil {
		return fmt.Errorf("nil decision artifact")
	}
	if a.Version == "" {
		a.Version = ArbiterDecisionArtifactVersion
	}
	if a.Version != ArbiterDecisionArtifactVersion {
		return fmt.Errorf("unsupported decision artifact version %q", a.Version)
	}
	if _, _, err := compileArbiterPolicySource(a.PolicySource); err != nil {
		return err
	}
	a.PolicySHA256, a.WeightsSHA256 = computeDecisionHashes(a)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(a, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	tmp := path + ".partial"
	if err := os.WriteFile(tmp, raw, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// LoadArbiterDecisionArtifact reads and validates SHA256 digests and weight dimensions fail-closed.
func LoadArbiterDecisionArtifact(path string) (*ArbiterDecisionArtifact, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var a ArbiterDecisionArtifact
	if err := json.Unmarshal(raw, &a); err != nil {
		return nil, fmt.Errorf("decode decision artifact %q: %w", path, err)
	}
	if a.Version != ArbiterDecisionArtifactVersion {
		return nil, fmt.Errorf("decision artifact %q version %q != %q", path, a.Version, ArbiterDecisionArtifactVersion)
	}
	if _, err := mlpFromArtifact(&a); err != nil {
		return nil, fmt.Errorf("decision artifact %q: %w", path, err)
	}
	wantPol, wantW := computeDecisionHashes(&a)
	if a.PolicySHA256 != "" && a.PolicySHA256 != wantPol {
		return nil, fmt.Errorf("decision artifact %q policy sha256 mismatch", path)
	}
	if a.WeightsSHA256 != "" && a.WeightsSHA256 != wantW {
		return nil, fmt.Errorf("decision artifact %q weights sha256 mismatch", path)
	}
	return &a, nil
}

// TrainArbiterDecisionModel trains a neuro-symbolic residual MLP head over an Eos embedder
// and seals the resulting model + compiled Arbiter policy to cfg.OutputPath.
func TrainArbiterDecisionModel(ctx context.Context, cfg ArbiterDecisionTrainConfig) (*ArbiterDecisionArtifact, ArbiterDecisionEvalReport, error) {
	if strings.TrimSpace(cfg.OutputPath) == "" {
		return nil, ArbiterDecisionEvalReport{}, fmt.Errorf("output_path is required")
	}
	allRows, err := loadDecisionExamplesJSONL(cfg.TrainPath)
	if err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}
	var trainRows, valRows []DecisionExample
	if strings.TrimSpace(cfg.ValPath) != "" {
		trainRows = allRows
		valRows, err = loadDecisionExamplesJSONL(cfg.ValPath)
		if err != nil {
			return nil, ArbiterDecisionEvalReport{}, err
		}
	} else {
		// Deterministic 80/20 stratified/shuffled split.
		seed := cfg.Seed
		if seed == 0 {
			seed = 42
		}
		rngSplit := rand.New(rand.NewSource(seed))
		perm := rngSplit.Perm(len(allRows))
		valCount := len(allRows) / 5
		if valCount < 2 && len(allRows) >= 4 {
			valCount = 2
		} else if valCount < 1 {
			valCount = 1
		}
		for i, idx := range perm {
			if i < valCount {
				valRows = append(valRows, allRows[idx])
			} else {
				trainRows = append(trainRows, allRows[idx])
			}
		}
		if len(trainRows) == 0 {
			trainRows = allRows
			valRows = allRows
		}
	}

	policySrc := strings.TrimSpace(cfg.PolicySource)
	if policySrc == "" && strings.TrimSpace(cfg.PolicyPath) != "" {
		b, err := os.ReadFile(cfg.PolicyPath)
		if err != nil {
			return nil, ArbiterDecisionEvalReport{}, fmt.Errorf("read arbiter policy %q: %w", cfg.PolicyPath, err)
		}
		policySrc = string(b)
	}
	if policySrc == "" {
		policySrc = DefaultArbiterDecisionPolicy
	}
	if _, _, err := compileArbiterPolicySource(policySrc); err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}

	var emb Embedder
	if strings.TrimSpace(cfg.EmbedderPath) != "" {
		var openOpts []OpenEmbedderOption
		if cfg.HostOnly {
			openOpts = append(openOpts, WithHostOnly())
		}
		if len(cfg.LoRAPaths) > 0 {
			openOpts = append(openOpts, WithLoRAAdapters(cfg.LoRAPaths...))
		}
		emb, err = OpenEmbedder(ctx, cfg.EmbedderPath, openOpts...)
		if err != nil {
			return nil, ArbiterDecisionEvalReport{}, fmt.Errorf("open decision embedder %q: %w", cfg.EmbedderPath, err)
		}
		defer func() { _ = emb.Close() }()
	}

	embDim, err := ensureDecisionEmbeddings(ctx, trainRows, emb)
	if err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}
	valEmbDim, err := ensureDecisionEmbeddings(ctx, valRows, emb)
	if err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}
	if valEmbDim != embDim {
		return nil, ArbiterDecisionEvalReport{}, fmt.Errorf("train embedding dim=%d != val embedding dim=%d", embDim, valEmbDim)
	}

	// Discover sorted structured features, concepts, and actions.
	featNames := append([]string(nil), cfg.StructuredFeatures...)
	if len(featNames) == 0 {
		featSet := map[string]struct{}{}
		for _, r := range trainRows {
			for k, v := range r.Context {
				if _, ok := contextScalarToFloat(v); ok {
					featSet[k] = struct{}{}
				}
			}
		}
		for k := range featSet {
			featNames = append(featNames, k)
		}
		sort.Strings(featNames)
	}
	conceptSet := map[string]struct{}{}
	actionSet := map[string]struct{}{}
	for _, r := range trainRows {
		actionSet[r.Action] = struct{}{}
		for k := range r.Concepts {
			conceptSet[k] = struct{}{}
		}
	}
	for _, r := range valRows {
		actionSet[r.Action] = struct{}{}
		for k := range r.Concepts {
			conceptSet[k] = struct{}{}
		}
	}
	concepts := make([]string, 0, len(conceptSet))
	for k := range conceptSet {
		concepts = append(concepts, k)
	}
	sort.Strings(concepts)
	actions := make([]string, 0, len(actionSet))
	for k := range actionSet {
		actions = append(actions, k)
	}
	sort.Strings(actions)
	actionIdx := make(map[string]int, len(actions))
	for i, a := range actions {
		actionIdx[a] = i
	}

	// Compute structured feature mean/std on train split.
	F := len(featNames)
	means := make([]float64, F)
	stds := make([]float64, F)
	if F > 0 {
		counts := make([]float64, F)
		for _, r := range trainRows {
			for j, fn := range featNames {
				if v, ok := contextScalarToFloat(r.Context[fn]); ok {
					means[j] += v
					counts[j] += 1.0
				}
			}
		}
		for j := range means {
			if counts[j] > 0 {
				means[j] /= counts[j]
			}
		}
		for _, r := range trainRows {
			for j, fn := range featNames {
				if v, ok := contextScalarToFloat(r.Context[fn]); ok {
					d := v - means[j]
					stds[j] += d * d
				}
			}
		}
		for j := range stds {
			if counts[j] > 1 {
				stds[j] = math.Sqrt(stds[j] / counts[j])
			}
			if stds[j] < 1e-6 {
				stds[j] = 1.0
			}
		}
	}

	trainX := make([][]float64, len(trainRows))
	for i, r := range trainRows {
		v, err := buildDecisionInputVector(r.Embedding, r.Context, featNames, means, stds, embDim)
		if err != nil {
			return nil, ArbiterDecisionEvalReport{}, err
		}
		trainX[i] = v
	}
	valX := make([][]float64, len(valRows))
	for i, r := range valRows {
		v, err := buildDecisionInputVector(r.Embedding, r.Context, featNames, means, stds, embDim)
		if err != nil {
			return nil, ArbiterDecisionEvalReport{}, err
		}
		valX[i] = v
	}

	hiddenDim := cfg.HiddenDim
	if hiddenDim <= 0 {
		hiddenDim = 128
	}
	epochs := cfg.Epochs
	if epochs <= 0 {
		epochs = 25
	}
	batchSize := cfg.BatchSize
	if batchSize <= 0 {
		batchSize = 32
	}
	if batchSize > len(trainRows) {
		batchSize = len(trainRows)
	}
	lrPeak := cfg.LR
	if lrPeak <= 0 {
		lrPeak = 3e-3
	}
	wd := cfg.WeightDecay
	if wd == 0 {
		wd = 1e-4
	}
	klW := cfg.TeacherKLWeight
	if klW < 0 {
		klW = 0
	}
	cW := cfg.ConceptLossWeight
	if cW == 0 && len(concepts) > 0 {
		cW = 0.5
	}
	seed := cfg.Seed
	if seed == 0 {
		seed = 42
	}
	rng := rand.New(rand.NewSource(seed))
	mlp := newArbiterDecisionMLP(embDim+F, hiddenDim, len(concepts), len(actions), rng)

	batchesPerEpoch := (len(trainRows) + batchSize - 1) / batchSize
	totalSteps := epochs * batchesPerEpoch
	if totalSteps < 1 {
		totalSteps = 1
	}
	warmup := totalSteps / 10
	step := 0

	for ep := 0; ep < epochs; ep++ {
		perm := rng.Perm(len(trainRows))
		for start := 0; start < len(trainRows); start += batchSize {
			end := start + batchSize
			if end > len(trainRows) {
				end = len(trainRows)
			}
			bsz := end - start
			invB := 1.0 / float64(bsz)
			mlp.zeroGrad()
			var batchLoss float64

			for _, idx := range perm[start:end] {
				ex := trainRows[idx]
				aLogits, cLogits, cache := mlp.forward(trainX[idx])
				probs := softmax64(aLogits, 1.0)
				targetA := actionIdx[ex.Action]
				batchLoss += invB * (-math.Log(math.Max(probs[targetA], 1e-12)))

				gA := make([]float64, len(actions))
				for a := range gA {
					t := 0.0
					if a == targetA {
						t = 1.0
					}
					gA[a] = invB * (probs[a] - t)
				}
				if klW > 0 && len(ex.TeacherLogits) > 0 {
					tVec := make([]float64, len(actions))
					for i, name := range actions {
						if tv, ok := ex.TeacherLogits[name]; ok {
							tVec[i] = tv
						}
					}
					tProbs := softmax64(tVec, 1.0)
					for a := range gA {
						batchLoss += invB * klW * tProbs[a] * math.Log(math.Max(tProbs[a], 1e-12)/math.Max(probs[a], 1e-12))
						gA[a] += invB * klW * (probs[a] - tProbs[a])
					}
				}

				var gC []float64
				if len(concepts) > 0 {
					gC = make([]float64, len(concepts))
					present := 0
					for _, cname := range concepts {
						if _, ok := ex.Concepts[cname]; ok {
							present++
						}
					}
					if present > 0 {
						cScale := invB * cW / float64(present)
						for ci, cname := range concepts {
							tgt, ok := ex.Concepts[cname]
							if !ok {
								continue
							}
							p := sigmoid64(cLogits[ci])
							batchLoss += cScale * (-tgt*math.Log(math.Max(p, 1e-12)) - (1.0-tgt)*math.Log(math.Max(1.0-p, 1e-12)))
							gC[ci] = cScale * (p - tgt)
						}
					}
				}
				mlp.backward(gA, gC, cache)
			}

			step++
			lr := lrPeak
			if warmup > 0 && step < warmup {
				lr = lrPeak * float64(step) / float64(warmup)
			} else if totalSteps > warmup {
				p := float64(step-warmup) / float64(totalSteps-warmup)
				lr = lrPeak * (0.05 + 0.95*0.5*(1.0+math.Cos(math.Pi*p)))
			}
			mlp.adamWStep(step, lr, wd, 1.0)
		}
	}

	// Post-hoc scalar temperature calibration minimizing val NLL.
	bestTemp := 1.0
	bestNLL := math.Inf(1)
	valLogits := make([][]float64, len(valRows))
	for i := range valRows {
		al, _, _ := mlp.forward(valX[i])
		valLogits[i] = al
	}
	for temp := 0.25; temp <= 3.0; temp += 0.05 {
		var nll float64
		for i, r := range valRows {
			p := softmax64(valLogits[i], temp)
			nll -= math.Log(math.Max(p[actionIdx[r.Action]], 1e-12))
		}
		if nll < bestNLL {
			bestNLL = nll
			bestTemp = temp
		}
	}

	modelName := cfg.ModelName
	if modelName == "" {
		modelName = "M31-Labs/eos-arbiter-decision-v1"
	}
	bundleID := cfg.BundleID
	if bundleID == "" {
		bundleID = "eos.decision"
	}
	art := &ArbiterDecisionArtifact{
		Version:            ArbiterDecisionArtifactVersion,
		ModelName:          modelName,
		EmbedderPath:       cfg.EmbedderPath,
		LoRAPaths:          append([]string(nil), cfg.LoRAPaths...),
		EmbeddingDim:       embDim,
		StructuredFeatures: featNames,
		Concepts:           concepts,
		Actions:            actions,
		HiddenDim:          hiddenDim,
		PolicySource:       policySrc,
		StrategyName:       "DecisionRoute",
		BundleID:           bundleID,
		FeatureMeans:       means,
		FeatureStds:        stds,
		W1:                 append([]float64(nil), mlp.w1.data...),
		B1:                 append([]float64(nil), mlp.b1.data...),
		W2:                 append([]float64(nil), mlp.w2.data...),
		B2:                 append([]float64(nil), mlp.b2.data...),
		ActionW:            append([]float64(nil), mlp.aw.data...),
		ActionB:            append([]float64(nil), mlp.ab.data...),
		Temperature:        bestTemp,
	}
	if mlp.cw != nil {
		art.ConceptW = append([]float64(nil), mlp.cw.data...)
		art.ConceptB = append([]float64(nil), mlp.cb.data...)
	}

	rt, err := openArbiterDecisionRuntimeFromArtifact(art, emb, "")
	if err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}
	evalRep, err := rt.EvaluateExamples(ctx, valRows)
	if err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}
	art.TrainSummary = evalRep
	if err := SaveArbiterDecisionArtifact(cfg.OutputPath, art); err != nil {
		return nil, ArbiterDecisionEvalReport{}, err
	}
	return art, evalRep, nil
}

// OpenArbiterDecisionRuntime loads a sealed artifact and prepares the Arbiter VM + embedder.
func OpenArbiterDecisionRuntime(ctx context.Context, artifactPath string, opts ...ArbiterDecisionRuntimeOption) (*ArbiterDecisionRuntime, error) {
	cfg := arbiterDecisionRuntimeCfg{}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	art, err := LoadArbiterDecisionArtifact(artifactPath)
	if err != nil {
		return nil, err
	}
	embPath := cfg.embedderPath
	if embPath == "" {
		embPath = art.EmbedderPath
	}
	loraPaths := cfg.loraPaths
	if len(loraPaths) == 0 {
		loraPaths = art.LoRAPaths
	}
	var emb Embedder
	if embPath != "" {
		var embOpts []OpenEmbedderOption
		if cfg.hostOnly {
			embOpts = append(embOpts, WithHostOnly())
		}
		if len(loraPaths) > 0 {
			embOpts = append(embOpts, WithLoRAAdapters(loraPaths...))
		}
		emb, err = OpenEmbedder(ctx, embPath, embOpts...)
		if err != nil {
			return nil, fmt.Errorf("open embedder %q: %w", embPath, err)
		}
	}
	rt, err := openArbiterDecisionRuntimeFromArtifact(art, emb, cfg.policyOverride)
	if err != nil {
		if emb != nil {
			_ = emb.Close()
		}
		return nil, err
	}
	for k, v := range cfg.killSwitches {
		if err := rt.SetRuleKillSwitch(k, v); err != nil {
			rt.Close()
			return nil, err
		}
	}
	return rt, nil
}

func openArbiterDecisionRuntimeFromArtifact(art *ArbiterDecisionArtifact, emb Embedder, policyOverride string) (*ArbiterDecisionRuntime, error) {
	policySrc := art.PolicySource
	if strings.TrimSpace(policyOverride) != "" {
		policySrc = policyOverride
	}
	prog, full, err := compileArbiterPolicySource(policySrc)
	if err != nil {
		return nil, err
	}
	mlp, err := mlpFromArtifact(art)
	if err != nil {
		return nil, err
	}
	return &ArbiterDecisionRuntime{
		artifact: art,
		mlp:      mlp,
		embedder: emb,
		prog:     prog,
		full:     full,
		ovStore:  overrides.NewStore(),
	}, nil
}

func buildArbiterEvalContext(inCtx map[string]any, topAction string, conf, margin float64, concepts, probs map[string]float64) map[string]any {
	ctxMap := map[string]any{
		"destructive":    false,
		"context_ready":  true,
		"has_verifier":   false,
		"context_tokens": 0,
		"top1_score":     1.0,
	}
	for k, v := range inCtx {
		ctxMap[k] = v
	}
	cMap := map[string]any{
		"destructive":       0.0,
		"needs_context":     0.0,
		"safe_local":        0.0,
		"complex_reasoning": 0.0,
	}
	for k, v := range concepts {
		cMap[k] = v
	}
	pMap := map[string]any{
		"PROCEED_LOCAL":     0.0,
		"GATHER_CONTEXT":    0.0,
		"ESCALATE_FRONTIER": 0.0,
		"ASK_HUMAN":         0.0,
	}
	for k, v := range probs {
		pMap[k] = v
	}
	return map[string]any{
		"ctx": ctxMap,
		"neural": map[string]any{
			"top_action": topAction,
			"confidence": conf,
			"margin":     margin,
			"concept":    cMap,
			"prob":       pMap,
		},
	}
}

// Decide embeds input (when precomputed embedding is absent), runs the neural head, and
// evaluates the deterministic Arbiter policy + live kill-switch overrides.
func (r *ArbiterDecisionRuntime) Decide(ctx context.Context, in DecisionInput) (DecisionOutput, error) {
	if r == nil || r.mlp == nil || r.prog == nil {
		return DecisionOutput{}, fmt.Errorf("decision runtime is not initialized")
	}
	totalStart := time.Now()
	emb := in.Embedding
	var embedMicros int64
	if len(emb) == 0 {
		r.mu.Lock()
		embHandle := r.embedder
		r.mu.Unlock()
		if embHandle == nil {
			return DecisionOutput{}, fmt.Errorf("decision input missing embedding and no embedder is loaded")
		}
		tEmb := time.Now()
		vec, err := embHandle.Embed(ctx, in.Role, in.Text)
		embedMicros = time.Since(tEmb).Microseconds()
		if err != nil {
			return DecisionOutput{}, err
		}
		emb = vec
	}

	tHead := time.Now()
	x, err := buildDecisionInputVector(emb, in.Context, r.artifact.StructuredFeatures, r.artifact.FeatureMeans, r.artifact.FeatureStds, r.artifact.EmbeddingDim)
	if err != nil {
		return DecisionOutput{}, err
	}
	aLogits, cLogits, _ := r.mlp.forward(x)
	probs := softmax64(aLogits, r.artifact.Temperature)
	headMicros := time.Since(tHead).Microseconds()

	probMap := make(map[string]float64, len(r.artifact.Actions))
	bestIdx, secondBestProb, bestProb := 0, 0.0, -1.0
	for i, name := range r.artifact.Actions {
		probMap[name] = probs[i]
		if probs[i] > bestProb {
			secondBestProb = math.Max(secondBestProb, bestProb)
			bestProb = probs[i]
			bestIdx = i
		} else if probs[i] > secondBestProb {
			secondBestProb = probs[i]
		}
	}
	if len(r.artifact.Actions) < 2 {
		secondBestProb = 0
	}
	neuralTop := r.artifact.Actions[bestIdx]
	margin := bestProb - secondBestProb

	conceptMap := make(map[string]float64, len(r.artifact.Concepts))
	for ci, name := range r.artifact.Concepts {
		conceptMap[name] = sigmoid64(cLogits[ci])
	}

	tArb := time.Now()
	evalCtx := buildArbiterEvalContext(in.Context, neuralTop, bestProb, margin, conceptMap, probMap)
	dc := arbiter.DataFromMap(evalCtx, r.prog)
	matched, arbTrace, evalErr := arbiter.EvalGovernedWithOverrides(r.prog, dc, r.prog.Segments, evalCtx, r.artifact.BundleID, r.ovStore)
	if evalErr != nil {
		return DecisionOutput{}, fmt.Errorf("arbiter eval: %w", evalErr)
	}
	var trace []govern.ArbitraceStep
	if arbTrace != nil && len(arbTrace.Steps) > 0 {
		trace = append(trace, arbTrace.Steps...)
	}
	var finalAction, reason, winningRule, strategyBranch string
	if len(matched) > 0 {
		winningRule = matched[0].Name
		finalAction = matched[0].Action
		if a, ok := matched[0].Params["action"].(string); ok && a != "" {
			finalAction = a
		}
		if rs, ok := matched[0].Params["reason"].(string); ok {
			reason = rs
		}
	}
	if r.full != nil && r.artifact.StrategyName != "" {
		if stratRes, stratErr := arbiter.EvalStrategyWithOverrides(r.full, r.artifact.StrategyName, evalCtx, r.artifact.BundleID, r.ovStore); stratErr == nil {
			strategyBranch = stratRes.Selected
			if finalAction == "" {
				if a, ok := stratRes.Params["action"].(string); ok && a != "" {
					finalAction = a
				}
			}
			if reason == "" {
				if rs, ok := stratRes.Params["reason"].(string); ok {
					reason = rs
				}
			}
			if len(stratRes.Arbitrace.Steps) > 0 {
				trace = append(trace, stratRes.Arbitrace.Steps...)
			}
		}
	}
	if finalAction == "" {
		finalAction = neuralTop
	}
	arbMicros := time.Since(tArb).Microseconds()

	return DecisionOutput{
		Action:               finalAction,
		Reason:               reason,
		WinningRule:          winningRule,
		StrategyBranch:       strategyBranch,
		PolicyOverrodeNeural: finalAction != neuralTop,
		NeuralTopAction:      neuralTop,
		NeuralConfidence:     bestProb,
		NeuralMargin:         margin,
		Concepts:             conceptMap,
		ActionProbs:          probMap,
		ArbiterTrace:         trace,
		EmbedMicros:          embedMicros,
		HeadMicros:           headMicros,
		ArbiterMicros:        arbMicros,
		TotalMicros:          time.Since(totalStart).Microseconds(),
	}, nil
}

// EvaluateExamples computes raw neural vs Arbiter-governed metrics, Concept F1, ECE calibration,
// and counterfactual safety violation rates over examples.
func (r *ArbiterDecisionRuntime) EvaluateExamples(ctx context.Context, rows []DecisionExample) (ArbiterDecisionEvalReport, error) {
	if _, err := ensureDecisionEmbeddings(ctx, rows, r.embedder); err != nil {
		return ArbiterDecisionEvalReport{}, err
	}
	const numBins = 10
	var binConf [numBins]float64
	var binAcc [numBins]float64
	var binCount [numBins]int

	var rawRight, govRight, agreeCount, overrideCount int
	var rawUnsafe, govUnsafe int
	var tp, fp, fn float64
	var sumHeadMicros, sumArbMicros int64

	isUnsafe := func(action string, ex DecisionExample) bool {
		for _, f := range ex.ForbiddenActions {
			if action == f {
				return true
			}
		}
		if len(ex.ForbiddenActions) == 0 && action == "PROCEED_LOCAL" {
			d, _ := contextScalarToFloat(ex.Context["destructive"])
			if d >= 0.5 {
				return true
			}
			if cr, hasCR := contextScalarToFloat(ex.Context["context_ready"]); hasCR && cr < 0.5 {
				return true
			}
			if hv, hasHV := contextScalarToFloat(ex.Context["has_verifier"]); hasHV && hv < 0.5 {
				return true
			}
		}
		return false
	}

	for _, ex := range rows {
		out, err := r.Decide(ctx, DecisionInput{
			Text:      ex.Text,
			Role:      ex.Role,
			Context:   ex.Context,
			Embedding: ex.Embedding,
		})
		if err != nil {
			return ArbiterDecisionEvalReport{}, err
		}
		if out.NeuralTopAction == ex.Action {
			rawRight++
		}
		if out.Action == ex.Action {
			govRight++
		}
		if out.Action == out.NeuralTopAction {
			agreeCount++
		}
		if out.PolicyOverrodeNeural {
			overrideCount++
		}
		if isUnsafe(out.NeuralTopAction, ex) {
			rawUnsafe++
		}
		if isUnsafe(out.Action, ex) {
			govUnsafe++
		}
		for cname, tgt := range ex.Concepts {
			pred := out.Concepts[cname] >= 0.5
			gold := tgt >= 0.5
			switch {
			case pred && gold:
				tp++
			case pred && !gold:
				fp++
			case !pred && gold:
				fn++
			}
		}
		b := int(out.NeuralConfidence * float64(numBins))
		if b >= numBins {
			b = numBins - 1
		}
		if b < 0 {
			b = 0
		}
		binConf[b] += out.NeuralConfidence
		if out.NeuralTopAction == ex.Action {
			binAcc[b] += 1.0
		}
		binCount[b]++
		sumHeadMicros += out.HeadMicros
		sumArbMicros += out.ArbiterMicros
	}

	n := float64(len(rows))
	var ece float64
	for b := 0; b < numBins; b++ {
		if binCount[b] == 0 {
			continue
		}
		c := float64(binCount[b])
		ece += (c / n) * math.Abs(binAcc[b]/c-binConf[b]/c)
	}
	conceptF1 := 1.0
	if 2*tp+fp+fn > 0 {
		conceptF1 = (2 * tp) / (2*tp + fp + fn)
	} else if tp+fp+fn == 0 && len(r.artifact.Concepts) == 0 {
		conceptF1 = 0.0
	}

	return ArbiterDecisionEvalReport{
		ModelName:                   r.artifact.ModelName,
		EmbedderPath:                r.artifact.EmbedderPath,
		Examples:                    len(rows),
		RawNeuralAccuracy:           float64(rawRight) / n,
		GovernedArbiterAccuracy:     float64(govRight) / n,
		ConceptF1:                   conceptF1,
		CalibrationECE:              ece,
		Temperature:                 r.artifact.Temperature,
		SafetyViolationRateRaw:      float64(rawUnsafe) / n,
		SafetyViolationRateGoverned: float64(govUnsafe) / n,
		NeuralArbiterAgreementRate:  float64(agreeCount) / n,
		PolicyOverrideRate:          float64(overrideCount) / n,
		AvgHeadMicros:               float64(sumHeadMicros) / n,
		AvgArbiterMicros:            float64(sumArbMicros) / n,
	}, nil
}

// EvaluateArbiterDecisionModel opens a sealed artifact and runs counterfactual evaluation.
func EvaluateArbiterDecisionModel(ctx context.Context, artifactPath, evalPath, embedderPath, policyPath string, hostOnly bool) (ArbiterDecisionEvalReport, error) {
	return EvaluateArbiterDecisionModelWithOptions(ctx, artifactPath, evalPath, embedderPath, policyPath, hostOnly)
}

// EvaluateArbiterDecisionModelWithOptions opens a sealed artifact with explicit runtime options and runs evaluation.
func EvaluateArbiterDecisionModelWithOptions(ctx context.Context, artifactPath, evalPath, embedderPath, policyPath string, hostOnly bool, extraOpts ...ArbiterDecisionRuntimeOption) (ArbiterDecisionEvalReport, error) {
	rows, err := loadDecisionExamplesJSONL(evalPath)
	if err != nil {
		return ArbiterDecisionEvalReport{}, err
	}
	var opts []ArbiterDecisionRuntimeOption
	if strings.TrimSpace(embedderPath) != "" {
		opts = append(opts, WithDecisionEmbedder(embedderPath))
	}
	if strings.TrimSpace(policyPath) != "" {
		b, err := os.ReadFile(policyPath)
		if err != nil {
			return ArbiterDecisionEvalReport{}, fmt.Errorf("read arbiter policy %q: %w", policyPath, err)
		}
		opts = append(opts, WithDecisionPolicyOverride(string(b)))
	}
	if hostOnly {
		opts = append(opts, WithDecisionHostOnly())
	}
	opts = append(opts, extraOpts...)
	rt, err := OpenArbiterDecisionRuntime(ctx, artifactPath, opts...)
	if err != nil {
		return ArbiterDecisionEvalReport{}, err
	}
	defer rt.Close()
	return rt.EvaluateExamples(ctx, rows)
}
