package eosruntime

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/structpb"
	arbiter "m31labs.dev/arbiter"
	arbiterv1 "m31labs.dev/arbiter/api/arbiter/v1"
	"m31labs.dev/arbiter/expert"
	"m31labs.dev/arbiter/flags"
	"m31labs.dev/arbiter/govern"
	"m31labs.dev/arbiter/overrides"
)

const (
	// Governed factory actions shared across HTTP, MCP, and continuous Arbiter workflows.
	FactoryActionProceedLocal     = "PROCEED_LOCAL"
	FactoryActionGatherContext    = "GATHER_CONTEXT"
	FactoryActionEscalateFrontier = "ESCALATE_FRONTIER"
	FactoryActionAskHuman         = "ASK_HUMAN"

	defaultArbiterPluginName        = "eos-arbiter-plugin"
	defaultArbiterPluginVersion     = "1.0.0"
	defaultFoundryClusterThreshold  = 3
	defaultFrontierTeacherModelName = "frontier-teacher"
)

const canonicalSoftwareFactoryPolicy = `# Canonical Governed Software Factory Policy
#
# Governs one-call synchronous delegation (PROCEED_LOCAL, GATHER_CONTEXT,
# ESCALATE_FRONTIER, ASK_HUMAN) as well as continuous multi-stage execution
# across Eos needle routing, AST-verified local delegation, frontier teacher
# escalation, and Foundry cluster distillation.
#
# Validate:
#   arbiter check examples/factory/software_factory.arb
#   arbiter test examples/factory/software_factory.test.arb --coverage

const MIN_LOCAL_SCORE = 0.55
const MIN_ROUTE_MARGIN = 0.05
const MAX_LOCAL_CONTEXT_TOKENS = 4096

# ── Reusable Governed Segments ───────────────────────────────────────────────

segment destructive_task {
    task.destructive == true
}

segment missing_context {
    task.destructive == false
    and (task.context_ready == false or route.context_tokens <= 0)
}

segment local_eligible {
    task.destructive == false
    and task.context_ready == true
    and task.has_verifier == true
    and attempt.verifier_failed != true
    and route.top1_score >= MIN_LOCAL_SCORE
    and route.margin >= MIN_ROUTE_MARGIN
    and route.context_tokens > 0
    and route.context_tokens <= MAX_LOCAL_CONTEXT_TOKENS
}

# ── Per-Needle Progressive Rollout Flag ──────────────────────────────────────

flag needle_release_tier type multivariate default "standard" {
    variant "canary" {
        max_candidates: 4
    }
    variant "disabled" {
        max_candidates: 0
    }

    when { route.top_needle starts_with "disabled-" } then "disabled"
    rollout percent 50 by task.key namespace "factory:flag:canary_needle" when { route.top_needle starts_with "canary-" } then "canary"
}

# ── Stateless Governed Rules (HTTP /v1/factory/decide & MCP) ─────────────────

rule EmergencyFactoryFreeze priority 100 {
    kill_switch on
    when {
        true
    }
    then ASK_HUMAN {
        action: "ASK_HUMAN",
        reason: "emergency_kill_switch_active",
    }
}

rule AskHumanDestructive priority 90 {
    kill_switch off
    excludes EmergencyFactoryFreeze
    when segment destructive_task {
        true
    }
    then ASK_HUMAN {
        action: "ASK_HUMAN",
        reason: "destructive_task_requires_human_approval",
    }
}

rule GatherContextMissing priority 80 {
    kill_switch off
    excludes EmergencyFactoryFreeze
    excludes AskHumanDestructive
    when segment missing_context {
        true
    }
    then GATHER_CONTEXT {
        action: "GATHER_CONTEXT",
        reason: "missing_repo_or_file_context",
    }
}

rule ProceedCanaryNeedle priority 75 {
    kill_switch off
    excludes EmergencyFactoryFreeze
    excludes AskHumanDestructive
    excludes GatherContextMissing
    rollout percent 50 by task.key namespace "factory:needle:canary"
    when segment local_eligible {
        route.top_needle starts_with "canary-"
    }
    then PROCEED_LOCAL {
        action: "PROCEED_LOCAL",
        mode: "canary",
        needle: route.top_needle,
        reason: "canary_needle_rollout_admitted",
    }
}

rule ProceedLocalStandard priority 70 {
    kill_switch off
    excludes EmergencyFactoryFreeze
    excludes AskHumanDestructive
    excludes GatherContextMissing
    excludes ProceedCanaryNeedle
    rollout percent 100 by task.key namespace "factory:needle:standard"
    when segment local_eligible {
        not (route.top_needle starts_with "canary-")
        and not (route.top_needle starts_with "disabled-")
    }
    then PROCEED_LOCAL {
        action: "PROCEED_LOCAL",
        mode: "standard",
        needle: route.top_needle,
        reason: "high_confidence_verifiable_local_needle",
    }
}

rule EscalateFrontierFallback priority 10 {
    kill_switch off
    excludes EmergencyFactoryFreeze
    excludes AskHumanDestructive
    excludes GatherContextMissing
    excludes ProceedCanaryNeedle
    excludes ProceedLocalStandard
    when {
        true
    }
    then ESCALATE_FRONTIER {
        action: "ESCALATE_FRONTIER",
        reason: "low_confidence_or_rollout_holdback_or_failed_verifier",
    }
}

# ── Governed Strategy Surface ────────────────────────────────────────────────

outcome FactoryDirective {
    action: string
    reason: string
    needle: string
}

strategy FactoryDecision returns FactoryDirective {
    kill_switch on
    when { true } then EmergencyHalt {
        action: "ASK_HUMAN",
        reason: "emergency_kill_switch_active",
        needle: "",
    }

    kill_switch off
    when segment destructive_task { true } then AskHuman {
        action: "ASK_HUMAN",
        reason: "destructive_task_requires_human_approval",
        needle: "",
    }

    kill_switch off
    when segment missing_context { true } then GatherContext {
        action: "GATHER_CONTEXT",
        reason: "missing_repo_or_file_context",
        needle: "",
    }

    kill_switch off
    rollout percent 50 by task.key namespace "factory:strategy:canary"
    when segment local_eligible { route.top_needle starts_with "canary-" } then ProceedCanary {
        action: "PROCEED_LOCAL",
        reason: "canary_needle_rollout_admitted",
        needle: route.top_needle,
    }

    kill_switch off
    when segment local_eligible { not (route.top_needle starts_with "canary-") and not (route.top_needle starts_with "disabled-") } then ProceedLocal {
        action: "PROCEED_LOCAL",
        reason: "high_confidence_verifiable_local_needle",
        needle: route.top_needle,
    }

    else EscalateFrontier {
        action: "ESCALATE_FRONTIER",
        reason: "low_confidence_or_rollout_holdback_or_failed_verifier",
        needle: "",
    }
}

# ── Continuous Expert Schemas (Facts & Outcomes) ─────────────────────────────

fact TaskEvent {
    task: string
    language: string
    destructive: bool
    has_verifier: bool
    context_ready: bool
    file_path?: string
    repo_root?: string
    prefix?: string
    target?: string
    suffix?: string
    verify_command?: string
    cluster_key?: string
}

fact RepoSignal {
    repo_root: string
    language: string
    has_git: bool
    dirty_files: number
    has_verifier: bool
    indexed?: bool
}

fact RouteSignal {
    top_needle: string
    top1_score: number
    margin: number
    context_tokens: number
}

fact AttemptOutcome {
    status: string
    ast_valid: bool
    verifier_passed: bool
    patch: string
    diagnostics: string
}

fact EscalationReceipt {
    status: string
    cluster_key: string
    teacher_model: string
    patch: string
    ast_valid: bool
    ledger_path: string
}

outcome HumanGate {
    key: string
    action: string
    task: string
    reason: string
}

outcome GatherContext {
    key: string
    action: string
    task: string
    language: string
    reason: string
}

outcome RouteRequest {
    key: string
    task: string
    language: string
    file_path?: string
    repo_root?: string
    prefix?: string
    target?: string
    suffix?: string
}

outcome ProceedLocal {
    key: string
    action: string
    task: string
    language: string
    top_needle: string
    top1_score: number
    margin: number
    file_path?: string
    repo_root?: string
    prefix?: string
    target?: string
    suffix?: string
    verify_command?: string
}

outcome LocalVerified {
    key: string
    status: string
    top_needle: string
    patch: string
}

outcome FrontierEscalate {
    key: string
    action: string
    task: string
    language: string
    reason: string
    top_needle?: string
    failed_patch?: string
    diagnostics?: string
    file_path?: string
    repo_root?: string
    prefix?: string
    target?: string
    suffix?: string
    verify_command?: string
    cluster_key?: string
}

outcome FoundryQueueItem {
    key: string
    cluster_key: string
    patch: string
    ledger_path: string
}

# ── Capability Workers & Continuous Arbiter ──────────────────────────────────

worker eos_router {
    input RouteRequest
    output RouteSignal
    eos_router "eos://router"
}

worker eos_delegate {
    input ProceedLocal
    output AttemptOutcome
    eos_delegate "eos://delegate"
}

worker frontier_escalate {
    input FrontierEscalate
    output EscalationReceipt
    frontier_escalate "eos://frontier"
}

arbiter software_factory {
    poll 1s
    source eos-facts://tasks
    source worker://eos_router
    source worker://eos_delegate
    source worker://frontier_escalate

    on RouteRequest worker eos_router
    on ProceedLocal worker eos_delegate
    on FrontierEscalate worker frontier_escalate
    on FoundryQueueItem foundry "foundry://queue"
    on HumanGate foundry "foundry://human-gate"
}

# ── Forward-Chaining Expert Rules ────────────────────────────────────────────

expert rule EmergencyPipelineHalt priority 110 {
    kill_switch on
    when {
        any task in facts.TaskEvent {
            true
        }
    }
    then emit HumanGate {
        key: "emergency",
        action: "ASK_HUMAN",
        task: "pipeline_halt",
        reason: "emergency_kill_switch_active",
    }
}

expert rule StampRepoIndexed priority 105 {
    no_loop
    when {
        any repo in facts.RepoSignal {
            repo.key == "primary"
            and repo.has_git == true
        }
    }
    then modify RepoSignal {
        key: "primary"
        set {
            indexed: true,
        }
    }
}

expert rule GateDestructiveTask priority 100 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            task.destructive == true
        }
    }
    then emit HumanGate {
        key: task.key,
        action: "ASK_HUMAN",
        task: task.task,
        reason: "destructive_task_requires_human_approval",
    }
}

expert rule GatherMissingTaskContext priority 95 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            task.destructive == false
            and task.context_ready == false
        }
    }
    then emit GatherContext {
        key: task.key,
        action: "GATHER_CONTEXT",
        task: task.task,
        language: task.language,
        reason: "missing_repo_or_file_context",
    }
}

expert rule RequestNeedleRouting priority 90 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            task.destructive == false
            and task.context_ready == true
            and none route in facts.RouteSignal {
                route.key == task.key
            }
        }
    }
    then emit RouteRequest {
        key: task.key,
        task: task.task,
        language: task.language,
        file_path: task.file_path,
        repo_root: task.repo_root,
        prefix: task.prefix,
        target: task.target,
        suffix: task.suffix,
    }
}

expert rule ProceedCanaryNeedleExpert priority 85 per_fact {
    kill_switch off
    rollout percent 50 by session.subject namespace "factory:expert:canary"
    when {
        any task in facts.TaskEvent {
            task.destructive == false
            and task.context_ready == true
            and task.has_verifier == true
            and any route in facts.RouteSignal {
                route.key == task.key
                and (route.top_needle starts_with "canary-")
                and route.top1_score >= MIN_LOCAL_SCORE
                and route.margin >= MIN_ROUTE_MARGIN
                and route.context_tokens > 0
                and route.context_tokens <= MAX_LOCAL_CONTEXT_TOKENS
            }
            and none attempt in facts.AttemptOutcome {
                attempt.key == task.key
            }
        }
    }
    then emit ProceedLocal {
        key: task.key,
        action: "PROCEED_LOCAL",
        task: task.task,
        language: task.language,
        top_needle: route.top_needle,
        top1_score: route.top1_score,
        margin: route.margin,
        file_path: task.file_path,
        repo_root: task.repo_root,
        prefix: task.prefix,
        target: task.target,
        suffix: task.suffix,
        verify_command: task.verify_command,
    }
}

expert rule ProceedLocalHighConfidence priority 80 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            task.destructive == false
            and task.context_ready == true
            and task.has_verifier == true
            and any route in facts.RouteSignal {
                route.key == task.key
                and not (route.top_needle starts_with "canary-")
                and not (route.top_needle starts_with "disabled-")
                and route.top1_score >= MIN_LOCAL_SCORE
                and route.margin >= MIN_ROUTE_MARGIN
                and route.context_tokens > 0
                and route.context_tokens <= MAX_LOCAL_CONTEXT_TOKENS
            }
            and none attempt in facts.AttemptOutcome {
                attempt.key == task.key
            }
        }
    }
    then emit ProceedLocal {
        key: task.key,
        action: "PROCEED_LOCAL",
        task: task.task,
        language: task.language,
        top_needle: route.top_needle,
        top1_score: route.top1_score,
        margin: route.margin,
        file_path: task.file_path,
        repo_root: task.repo_root,
        prefix: task.prefix,
        target: task.target,
        suffix: task.suffix,
        verify_command: task.verify_command,
    }
}

expert rule EscalateLowConfidenceTask priority 75 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            task.destructive == false
            and task.context_ready == true
            and any route in facts.RouteSignal {
                route.key == task.key
                and (
                    route.top1_score < MIN_LOCAL_SCORE
                    or route.margin < MIN_ROUTE_MARGIN
                    or route.context_tokens <= 0
                    or route.context_tokens > MAX_LOCAL_CONTEXT_TOKENS
                    or task.has_verifier == false
                    or (route.top_needle starts_with "disabled-")
                )
            }
            and none attempt in facts.AttemptOutcome {
                attempt.key == task.key
            }
            and none esc in facts.EscalationReceipt {
                esc.key == task.key
            }
        }
    }
    then emit FrontierEscalate {
        key: task.key,
        action: "ESCALATE_FRONTIER",
        task: task.task,
        language: task.language,
        reason: "low_route_confidence_or_unverifiable",
        top_needle: route.top_needle,
        file_path: task.file_path,
        repo_root: task.repo_root,
        prefix: task.prefix,
        target: task.target,
        suffix: task.suffix,
        verify_command: task.verify_command,
        cluster_key: task.cluster_key,
    }
}

expert rule ConfirmLocalAttemptVerified priority 70 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            any route in facts.RouteSignal {
                route.key == task.key
            }
            and any attempt in facts.AttemptOutcome {
                attempt.key == task.key
                and attempt.verifier_passed == true
                and attempt.ast_valid == true
            }
        }
    }
    then emit LocalVerified {
        key: task.key,
        status: attempt.status,
        top_needle: route.top_needle,
        patch: attempt.patch,
    }
}

expert rule EscalateFailedLocalAttempt priority 65 per_fact {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            any route in facts.RouteSignal {
                route.key == task.key
            }
            and any attempt in facts.AttemptOutcome {
                attempt.key == task.key
                and attempt.verifier_passed == false
            }
            and none esc in facts.EscalationReceipt {
                esc.key == task.key
            }
        }
    }
    then emit FrontierEscalate {
        key: task.key,
        action: "ESCALATE_FRONTIER",
        task: task.task,
        language: task.language,
        reason: "local_verifier_failed",
        top_needle: route.top_needle,
        failed_patch: attempt.patch,
        diagnostics: attempt.diagnostics,
        file_path: task.file_path,
        repo_root: task.repo_root,
        prefix: task.prefix,
        target: task.target,
        suffix: task.suffix,
        verify_command: task.verify_command,
        cluster_key: task.cluster_key,
    }
}

expert rule EscalateStaleLocalAttempt priority 60 cooldown 5m {
    kill_switch off
    when {
        any task in facts.TaskEvent {
            task.destructive == false
            and task.context_ready == true
            and any route in facts.RouteSignal {
                route.key == task.key
            }
            and none attempt in facts.AttemptOutcome {
                attempt.key == task.key
            }
            and none esc in facts.EscalationReceipt {
                esc.key == task.key
            }
        }
    } for 2m
    then emit FrontierEscalate {
        key: task.key,
        action: "ESCALATE_FRONTIER",
        task: task.task,
        language: task.language,
        reason: "stale_local_attempt_timeout",
        file_path: task.file_path,
        repo_root: task.repo_root,
        prefix: task.prefix,
        target: task.target,
        suffix: task.suffix,
        verify_command: task.verify_command,
        cluster_key: task.cluster_key,
    }
}

expert rule EnqueueFoundryFromEscalation priority 50 per_fact {
    kill_switch off
    when {
        any esc in facts.EscalationReceipt {
            esc.ast_valid == true
        }
    }
    then emit FoundryQueueItem {
        key: esc.key,
        cluster_key: esc.cluster_key,
        patch: esc.patch,
        ledger_path: esc.ledger_path,
    }
}
`

// DefaultSoftwareFactoryPolicySource returns the canonical governed software_factory.arb source.
func DefaultSoftwareFactoryPolicySource() []byte {
	return []byte(canonicalSoftwareFactoryPolicy)
}

// FactoryTaskFact represents one typed TaskEvent fact emitted by eos-facts://.
type FactoryTaskFact struct {
	Key           string `json:"key"`
	Task          string `json:"task"`
	Language      string `json:"language"`
	Destructive   bool   `json:"destructive"`
	HasVerifier   bool   `json:"has_verifier"`
	ContextReady  bool   `json:"context_ready"`
	FilePath      string `json:"file_path,omitempty"`
	RepoRoot      string `json:"repo_root,omitempty"`
	Prefix        string `json:"prefix,omitempty"`
	Target        string `json:"target,omitempty"`
	Suffix        string `json:"suffix,omitempty"`
	VerifyCommand string `json:"verify_command,omitempty"`
	ClusterKey    string `json:"cluster_key,omitempty"`
}

// FactoryRepoSignalFact represents one typed RepoSignal fact emitted by eos-facts://.
type FactoryRepoSignalFact struct {
	Key         string `json:"key"`
	RepoRoot    string `json:"repo_root"`
	Language    string `json:"language"`
	HasGit      bool   `json:"has_git"`
	DirtyFiles  int    `json:"dirty_files"`
	HasVerifier bool   `json:"has_verifier"`
	Indexed     *bool  `json:"indexed,omitempty"`
}

// FactoryRouteSignal represents the RouteSignal returned by worker eos_router.
type FactoryRouteSignal struct {
	Key             string         `json:"key"`
	TopNeedle       string         `json:"top_needle"`
	Top1Score       float64        `json:"top1_score"`
	Margin          float64        `json:"margin"`
	ContextTokens   int            `json:"context_tokens"`
	SelectedNeedles []RoutedNeedle `json:"selected_needles,omitempty"`
}

// FactoryAttemptOutcome represents the AttemptOutcome returned by worker eos_delegate.
type FactoryAttemptOutcome struct {
	Key            string `json:"key"`
	Status         string `json:"status"`
	ASTValid       bool   `json:"ast_valid"`
	VerifierPassed bool   `json:"verifier_passed"`
	Patch          string `json:"patch"`
	Diagnostics    string `json:"diagnostics"`
}

// FrontierEscalationPacket is sent to the pluggable frontier handler or OpenAI-compatible teacher.
type FrontierEscalationPacket struct {
	Key            string                 `json:"key"`
	Arbiter        string                 `json:"arbiter,omitempty"`
	Rule           string                 `json:"rule,omitempty"`
	Reason         string                 `json:"reason,omitempty"`
	Task           string                 `json:"task"`
	Language       string                 `json:"language,omitempty"`
	FilePath       string                 `json:"file_path,omitempty"`
	RepoRoot       string                 `json:"repo_root,omitempty"`
	RepoCtx        string                 `json:"repo_ctx,omitempty"`
	Prefix         string                 `json:"prefix,omitempty"`
	Target         string                 `json:"target,omitempty"`
	Suffix         string                 `json:"suffix,omitempty"`
	VerifyCommand  string                 `json:"verify_command,omitempty"`
	TopNeedle      string                 `json:"top_needle,omitempty"`
	FailedPatch    string                 `json:"failed_patch,omitempty"`
	Diagnostics    string                 `json:"diagnostics,omitempty"`
	ASTDiagnostics []ASTDiagnostic        `json:"ast_diagnostics,omitempty"`
	Arbitrace      []govern.ArbitraceStep `json:"arbitrace"`
	ClusterKey     string                 `json:"cluster_key"`
}

// FrontierEscalationResult is returned by a FrontierEscalateHandler.
type FrontierEscalationResult struct {
	Patch        string `json:"patch"`
	TeacherModel string `json:"teacher_model,omitempty"`
}

// FrontierEscalateHandler handles escalated tasks using a frontier model or custom teacher callback.
type FrontierEscalateHandler func(ctx context.Context, packet FrontierEscalationPacket) (FrontierEscalationResult, error)

// EscalationLedgerRecord is persisted to JSONL and is directly compatible with both
// CorkscrewDB (id, text, vector, metadata) and `eos foundry-mint` (fim_prefix/suffix/middle, before/task/edit).
type EscalationLedgerRecord struct {
	ID             string                 `json:"id"`
	Key            string                 `json:"key"`
	Text           string                 `json:"text"`
	Vector         []float32              `json:"vector,omitempty"`
	Metadata       map[string]string      `json:"metadata"`
	Prompt         string                 `json:"prompt,omitempty"`
	Completion     string                 `json:"completion"`
	Patch          string                 `json:"patch"`
	Language       string                 `json:"language,omitempty"`
	Repo           string                 `json:"repo,omitempty"`
	File           string                 `json:"file,omitempty"`
	RepoCtx        string                 `json:"repo_ctx,omitempty"`
	FIMPrefix      string                 `json:"fim_prefix,omitempty"`
	FIMSuffix      string                 `json:"fim_suffix,omitempty"`
	FIMMiddle      string                 `json:"fim_middle,omitempty"`
	Before         string                 `json:"before,omitempty"`
	Task           string                 `json:"task,omitempty"`
	Edit           string                 `json:"edit,omitempty"`
	TeacherModel   string                 `json:"teacher_model"`
	ASTValid       bool                   `json:"ast_valid"`
	VerifierPassed bool                   `json:"verifier_passed"`
	ClusterKey     string                 `json:"cluster_key"`
	Reason         string                 `json:"reason,omitempty"`
	FailedPatch    string                 `json:"failed_patch,omitempty"`
	Diagnostics    string                 `json:"diagnostics,omitempty"`
	Arbitrace      []govern.ArbitraceStep `json:"arbitrace,omitempty"`
	SHA256         string                 `json:"sha256"`
	CreatedAt      string                 `json:"created_at"`
}

// FactoryEscalationResponse summarizes a completed frontier escalation attempt.
type FactoryEscalationResponse struct {
	Key            string                 `json:"key"`
	Status         string                 `json:"status"`
	ClusterKey     string                 `json:"cluster_key"`
	TeacherModel   string                 `json:"teacher_model"`
	Patch          string                 `json:"patch"`
	ASTValid       bool                   `json:"ast_valid"`
	VerifierPassed bool                   `json:"verifier_passed"`
	LedgerPath     string                 `json:"ledger_path,omitempty"`
	Diagnostics    string                 `json:"diagnostics,omitempty"`
	Arbitrace      []govern.ArbitraceStep `json:"arbitrace,omitempty"`
}

// EmittedFoundryBlueprint records one FoundryBlueprint emitted when a cluster reaches threshold.
type EmittedFoundryBlueprint struct {
	ClusterKey    string           `json:"cluster_key"`
	NeedleID      string           `json:"needle_id"`
	RecordCount   int              `json:"record_count"`
	DatasetPath   string           `json:"dataset_path"`
	BlueprintPath string           `json:"blueprint_path"`
	Blueprint     FoundryBlueprint `json:"blueprint"`
}

// HumanGateDelivery records one HumanGate outcome delivered by Arbiter.
type HumanGateDelivery struct {
	DeliveryID string         `json:"delivery_id"`
	Arbiter    string         `json:"arbiter"`
	Key        string         `json:"key"`
	Action     string         `json:"action"`
	Task       string         `json:"task"`
	Reason     string         `json:"reason"`
	Params     map[string]any `json:"params,omitempty"`
}

// FactoryDecideRequest is the universal one-call governed request accepted by HTTP /v1/factory/decide and MCP factory_decide_or_delegate.
type FactoryDecideRequest struct {
	Key              string   `json:"key,omitempty"`
	Task             string   `json:"task"`
	Language         string   `json:"language,omitempty"`
	FilePath         string   `json:"file_path,omitempty"`
	RepoRoot         string   `json:"repo_root,omitempty"`
	RepoCtx          string   `json:"repo_ctx,omitempty"`
	Prefix           string   `json:"prefix,omitempty"`
	Target           string   `json:"target,omitempty"`
	Suffix           string   `json:"suffix,omitempty"`
	PromptFormat     string   `json:"prompt_format,omitempty"`
	NeedleIDs        []string `json:"needle_ids,omitempty"`
	MaxNeedles       int      `json:"max_needles,omitempty"`
	Candidates       int      `json:"candidates,omitempty"`
	MaxNewTokens     int      `json:"max_new_tokens,omitempty"`
	ASTLookaheadK    int      `json:"ast_lookahead_k,omitempty"`
	VerifyCommand    string   `json:"verify_command,omitempty"`
	VerifyWorkDir    string   `json:"verify_work_dir,omitempty"`
	VerifyTimeoutSec int      `json:"verify_timeout_sec,omitempty"`
	Destructive      *bool    `json:"destructive,omitempty"`
	HasVerifier      *bool    `json:"has_verifier,omitempty"`
	ContextReady     *bool    `json:"context_ready,omitempty"`
	Execute          *bool    `json:"execute,omitempty"`
	ClusterKey       string   `json:"cluster_key,omitempty"`
}

// FactoryDecideResponse is returned by HTTP /v1/factory/decide and MCP factory_decide_or_delegate.
type FactoryDecideResponse struct {
	Key              string                     `json:"key"`
	Action           string                     `json:"action"`
	Status           string                     `json:"status"`
	Reason           string                     `json:"reason"`
	Rule             string                     `json:"rule,omitempty"`
	StrategySelected string                     `json:"strategy_selected,omitempty"`
	NeedleTier       string                     `json:"needle_tier,omitempty"`
	Route            FactoryRouteSignal         `json:"route"`
	Patch            string                     `json:"patch,omitempty"`
	LocalAttempt     *DelegateResponse          `json:"local_attempt,omitempty"`
	Escalation       *FactoryEscalationResponse `json:"escalation,omitempty"`
	Blueprint        *EmittedFoundryBlueprint   `json:"blueprint,omitempty"`
	Arbitrace        []govern.ArbitraceStep     `json:"arbitrace"`
	LatencyMs        float64                    `json:"latency_ms"`
}

// FactoryGatewayConfig configures governed Arbiter evaluation, routing, delegation, escalation, and Foundry clustering.
type FactoryGatewayConfig struct {
	PolicyPath           string
	PolicySource         []byte
	BundleID             string
	Overrides            overrides.View
	Delegate             *DelegateEngine
	Registry             *NeedleIndex
	Embedder             Embedder
	Tokenizer            *HFBPETokenizer
	RepoContextProvider  RepoContextProvider
	CorkscrewEndpoint    string
	CorkscrewCollection  string
	CorkscrewToken       string
	FrontierHandler      FrontierEscalateHandler
	FrontierEndpoint     string
	FrontierEndpointMode string
	FrontierAPIKey       string
	FrontierModel        string
	FrontierHTTPClient   *http.Client
	EscalationLedgerPath string
	FoundryDir           string
	ClusterThreshold     int
}

// FactoryGateway evaluates the canonical Arbiter software factory policy and orchestrates
// local needle routing/delegation, frontier escalation with arbitrace, and Foundry cluster blueprints.
type FactoryGateway struct {
	policySource []byte
	prog         *arbiter.Program
	full         *arbiter.CompileResult
	flagSet      *flags.Flags
	expertProg   *expert.Program
	bundleID     string
	overrides    overrides.View

	delegate        *DelegateEngine
	regMu           sync.RWMutex
	registry        *NeedleIndex
	embedder        Embedder
	tokenizer       *HFBPETokenizer
	repoCtxProvider RepoContextProvider

	frontierHandler      FrontierEscalateHandler
	frontierEndpoint     string
	frontierEndpointMode string
	frontierAPIKey       string
	frontierModel        string
	frontierHTTPClient   *http.Client

	ledgerPath       string
	foundryDir       string
	clusterThreshold int

	reqSeq sync.Mutex
	seqNum uint64

	ledgerMu      sync.Mutex
	ledgerRecords map[string]EscalationLedgerRecord

	clusterMu         sync.Mutex
	clusterKeysSeen   map[string]map[string]EscalationLedgerRecord
	clusterMintedSize map[string]int
	emittedBlueprints []EmittedFoundryBlueprint
}

// NewFactoryGateway compiles the governed Arbiter software factory policy and initializes a FactoryGateway.
func NewFactoryGateway(cfg FactoryGatewayConfig) (*FactoryGateway, error) {
	src := cfg.PolicySource
	if len(src) == 0 && strings.TrimSpace(cfg.PolicyPath) != "" {
		raw, err := os.ReadFile(strings.TrimSpace(cfg.PolicyPath))
		if err != nil {
			return nil, fmt.Errorf("read arbiter factory policy %q: %w", cfg.PolicyPath, err)
		}
		src = raw
	}
	if len(src) == 0 {
		src = DefaultSoftwareFactoryPolicySource()
	}

	parsed, err := arbiter.ParseSource(src)
	if err != nil {
		return nil, fmt.Errorf("parse arbiter factory policy: %w", err)
	}
	full, err := arbiter.CompileFullParsed(parsed)
	if err != nil {
		return nil, fmt.Errorf("compile arbiter factory policy: %w", err)
	}
	prog, err := arbiter.Compile(src)
	if err != nil {
		return nil, fmt.Errorf("compile arbiter governed program: %w", err)
	}
	flagSet, err := flags.LoadParsed(parsed, full)
	if err != nil {
		return nil, fmt.Errorf("compile arbiter factory flags: %w", err)
	}
	expertProg, err := expert.CompileParsed(parsed, full)
	if err != nil {
		return nil, fmt.Errorf("compile arbiter expert program: %w", err)
	}

	reg := cfg.Registry
	if reg == nil && cfg.Delegate != nil {
		reg = cfg.Delegate.Registry()
	}
	emb := cfg.Embedder
	if emb == nil && cfg.Delegate != nil {
		emb = cfg.Delegate.Embedder()
	}
	tok := cfg.Tokenizer
	if tok == nil && cfg.Delegate != nil {
		tok = cfg.Delegate.tokenizer
	}

	apiKey := strings.TrimSpace(cfg.FrontierAPIKey)
	if apiKey == "" {
		apiKey = firstNonEmpty(strings.TrimSpace(os.Getenv("EOS_TEACHER_API_KEY")), strings.TrimSpace(os.Getenv("OPENAI_API_KEY")))
	}
	teacherModel := strings.TrimSpace(cfg.FrontierModel)
	if teacherModel == "" {
		teacherModel = defaultFrontierTeacherModelName
	}

	foundryDir := strings.TrimSpace(cfg.FoundryDir)
	ledgerPath := strings.TrimSpace(cfg.EscalationLedgerPath)
	if ledgerPath == "" && foundryDir != "" {
		ledgerPath = filepath.Join(foundryDir, "escalations.jsonl")
	}

	threshold := cfg.ClusterThreshold
	if threshold <= 0 {
		threshold = defaultFoundryClusterThreshold
	}

	repoCtxProvider := cfg.RepoContextProvider
	if repoCtxProvider == nil && strings.TrimSpace(cfg.CorkscrewEndpoint) != "" {
		repoCtxProvider = NewCorkscrewHTTPContextProvider(CorkscrewHTTPContextProviderConfig{
			Endpoint:   strings.TrimSpace(cfg.CorkscrewEndpoint),
			Collection: strings.TrimSpace(cfg.CorkscrewCollection),
			Token:      strings.TrimSpace(cfg.CorkscrewToken),
		})
	}

	return &FactoryGateway{
		policySource:         append([]byte(nil), src...),
		prog:                 prog,
		full:                 full,
		flagSet:              flagSet,
		expertProg:           expertProg,
		bundleID:             strings.TrimSpace(cfg.BundleID),
		overrides:            cfg.Overrides,
		delegate:             cfg.Delegate,
		registry:             reg,
		embedder:             emb,
		tokenizer:            tok,
		repoCtxProvider:      repoCtxProvider,
		frontierHandler:      cfg.FrontierHandler,
		frontierEndpoint:     strings.TrimSpace(cfg.FrontierEndpoint),
		frontierEndpointMode: strings.TrimSpace(cfg.FrontierEndpointMode),
		frontierAPIKey:       apiKey,
		frontierModel:        teacherModel,
		frontierHTTPClient:   cfg.FrontierHTTPClient,
		ledgerPath:           ledgerPath,
		foundryDir:           foundryDir,
		clusterThreshold:     threshold,
		ledgerRecords:        make(map[string]EscalationLedgerRecord),
		clusterKeysSeen:      make(map[string]map[string]EscalationLedgerRecord),
		clusterMintedSize:    make(map[string]int),
	}, nil
}

// CurrentRegistry returns the active NeedleIndex used by FactoryGateway.
func (g *FactoryGateway) CurrentRegistry() *NeedleIndex {
	if g == nil {
		return nil
	}
	g.regMu.RLock()
	defer g.regMu.RUnlock()
	return g.registry
}

// ReloadRegistry hot-swaps the active NeedleIndex on both FactoryGateway and its DelegateEngine.
func (g *FactoryGateway) ReloadRegistry(idx *NeedleIndex) {
	if g == nil || idx == nil {
		return
	}
	g.regMu.Lock()
	g.registry = idx
	g.regMu.Unlock()
	if g.delegate != nil {
		g.delegate.ReloadRegistry(idx)
	}
}

func (g *FactoryGateway) resolveRepoContext(
	ctx context.Context,
	task, lang, filePath, repoRoot, explicitRepoCtx, prefix, target, suffix string,
) string {
	if strings.TrimSpace(explicitRepoCtx) != "" {
		return explicitRepoCtx
	}
	if g != nil && g.repoCtxProvider != nil {
		if retrieved, err := g.repoCtxProvider.RetrieveContext(ctx, RepoContextRequest{
			Task:     task,
			Language: lang,
			FilePath: filePath,
			RepoRoot: repoRoot,
			Prefix:   prefix,
			Target:   target,
			Suffix:   suffix,
			TopK:     5,
		}); err == nil && strings.TrimSpace(retrieved) != "" {
			if len(retrieved) > maxRepoContextBytes {
				return retrieved[:maxRepoContextBytes]
			}
			return retrieved
		}
	}
	return buildCompactRepoContext(repoRoot, filePath, lang)
}

// PolicySource returns a copy of the compiled .arb policy source.
func (g *FactoryGateway) PolicySource() []byte {
	if g == nil {
		return nil
	}
	return append([]byte(nil), g.policySource...)
}

// EmittedBlueprints returns all FoundryBlueprints emitted so far when clusters hit threshold.
func (g *FactoryGateway) EmittedBlueprints() []EmittedFoundryBlueprint {
	if g == nil {
		return nil
	}
	g.clusterMu.Lock()
	defer g.clusterMu.Unlock()
	out := make([]EmittedFoundryBlueprint, len(g.emittedBlueprints))
	copy(out, g.emittedBlueprints)
	return out
}

func (g *FactoryGateway) nextKey() string {
	g.reqSeq.Lock()
	defer g.reqSeq.Unlock()
	g.seqNum++
	return fmt.Sprintf("task-%06d", g.seqNum)
}

// ScoreRoute scores a surgical task against the Eos Embedder + NeedleIndex and computes context token length.
func (g *FactoryGateway) ScoreRoute(ctx context.Context, key string, q NeedleRouteQuery, prefix, target, suffix, filePath, repoRoot string) (FactoryRouteSignal, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	lang := strings.TrimSpace(q.Language)
	if lang == "" {
		lang = NormalizeASTLanguage("", filePath)
	}
	repoCtx := g.resolveRepoContext(ctx, q.Task, lang, filePath, repoRoot, q.RepoCtx, prefix, target, suffix)

	topK := q.TopK
	if topK < 5 {
		topK = 5
	}

	var matches []RoutedNeedle
	if reg := g.CurrentRegistry(); reg != nil {
		var err error
		matches, err = reg.Route(ctx, g.embedder, NeedleRouteQuery{
			Task:        q.Task,
			Language:    lang,
			ASTKinds:    q.ASTKinds,
			RepoCtx:     repoCtx,
			TopK:        topK,
			MinScore:    q.MinScore,
			Temperature: q.Temperature,
		})
		if err != nil {
			return FactoryRouteSignal{}, err
		}
	}

	sig := FactoryRouteSignal{
		Key:             key,
		SelectedNeedles: matches,
	}
	if len(matches) > 0 {
		sig.TopNeedle = matches[0].Entry.Spec.ID
		sig.Top1Score = matches[0].Score
		if len(matches) >= 2 {
			sig.Margin = matches[0].Score - matches[1].Score
		} else {
			sig.Margin = matches[0].Score
		}
	}

	hasContextMaterial := strings.TrimSpace(prefix) != "" ||
		strings.TrimSpace(target) != "" ||
		strings.TrimSpace(suffix) != "" ||
		strings.TrimSpace(filePath) != "" ||
		strings.TrimSpace(repoCtx) != ""

	if hasContextMaterial {
		if g != nil && g.tokenizer != nil {
			prompt := FormatSurgicalPrompt(g.tokenizer, "", q.Task, lang, repoCtx, prefix, target, suffix)
			sig.ContextTokens = len(g.tokenizer.Encode(prompt))
		} else {
			sig.ContextTokens = estimateTokenCount([]string{q.Task, repoCtx, prefix, target, suffix})
		}
		if sig.ContextTokens <= 0 {
			sig.ContextTokens = 1
		}
	}
	return sig, nil
}

func inferDestructiveTask(task, target, verifyCmd string) bool {
	combined := strings.ToLower(task + "\n" + target + "\n" + verifyCmd)
	markers := []string{
		"rm -rf",
		"drop table",
		"drop database",
		"truncate table",
		"git push --force",
		"git reset --hard",
		"kubectl delete",
		"terraform destroy",
		"delete production",
		"wipe database",
	}
	for _, m := range markers {
		if strings.Contains(combined, m) {
			return true
		}
	}
	return false
}

func (g *FactoryGateway) evaluateGovernedContext(evalCtx map[string]any) (action, reason, ruleName, strategySelected, needleTier string, trace []govern.ArbitraceStep, err error) {
	dc := arbiter.DataFromMap(evalCtx, g.prog)
	matched, arbTrace, evalErr := arbiter.EvalGovernedWithOverrides(g.prog, dc, g.prog.Segments, evalCtx, g.bundleID, g.overrides)
	if evalErr != nil {
		return "", "", "", "", "", nil, evalErr
	}
	if arbTrace != nil && len(arbTrace.Steps) > 0 {
		trace = append(trace, arbTrace.Steps...)
	}

	if len(matched) > 0 {
		ruleName = matched[0].Name
		action = matched[0].Action
		if a := scalarAnyString(matched[0].Params["action"]); a != "" {
			action = a
		}
		reason = scalarAnyString(matched[0].Params["reason"])
	}

	if stratRes, stratErr := arbiter.EvalStrategyWithOverrides(g.full, "FactoryDecision", evalCtx, g.bundleID, g.overrides); stratErr == nil {
		strategySelected = stratRes.Selected
		if action == "" {
			action = scalarAnyString(stratRes.Params["action"])
		}
		if reason == "" {
			reason = scalarAnyString(stratRes.Params["reason"])
		}
		if len(stratRes.Arbitrace.Steps) > 0 {
			trace = append(trace, stratRes.Arbitrace.Steps...)
		}
	}

	if g.flagSet != nil {
		needleTier = g.flagSet.VariantName("needle_release_tier", evalCtx)
	}
	if action == "" {
		action = FactoryActionEscalateFrontier
	}
	return action, reason, ruleName, strategySelected, needleTier, trace, nil
}

// BuildExpertArbitrace runs a deterministic one-shot expert session over the task/route/attempt facts
// and combines governed rule/strategy arbitrace with expert activation traces.
func (g *FactoryGateway) BuildExpertArbitrace(
	task FactoryTaskFact,
	route *FactoryRouteSignal,
	attempt *FactoryAttemptOutcome,
) []govern.ArbitraceStep {
	if g == nil {
		return nil
	}
	evalCtx := map[string]any{
		"task": map[string]any{
			"key":           task.Key,
			"task":          task.Task,
			"language":      task.Language,
			"destructive":   task.Destructive,
			"has_verifier":  task.HasVerifier,
			"context_ready": task.ContextReady,
		},
		"route": map[string]any{
			"top_needle":     "",
			"top1_score":     0.0,
			"margin":         0.0,
			"context_tokens": 0.0,
		},
		"attempt": map[string]any{
			"verifier_failed": attempt != nil && !attempt.VerifierPassed,
		},
	}
	if route != nil {
		evalCtx["route"] = map[string]any{
			"top_needle":     route.TopNeedle,
			"top1_score":     route.Top1Score,
			"margin":         route.Margin,
			"context_tokens": float64(route.ContextTokens),
		}
	}

	_, _, _, _, _, steps, _ := g.evaluateGovernedContext(evalCtx)

	if g.expertProg != nil && task.Key != "" {
		var facts []expert.Fact
		taskFields := map[string]any{
			"task":          task.Task,
			"language":      firstNonEmpty(task.Language, "unknown"),
			"destructive":   task.Destructive,
			"has_verifier":  task.HasVerifier,
			"context_ready": task.ContextReady,
		}
		setOptionalString(taskFields, "file_path", task.FilePath)
		setOptionalString(taskFields, "repo_root", task.RepoRoot)
		setOptionalString(taskFields, "prefix", task.Prefix)
		setOptionalString(taskFields, "target", task.Target)
		setOptionalString(taskFields, "suffix", task.Suffix)
		setOptionalString(taskFields, "verify_command", task.VerifyCommand)
		setOptionalString(taskFields, "cluster_key", task.ClusterKey)
		facts = append(facts, expert.Fact{Type: "TaskEvent", Key: task.Key, Fields: taskFields})

		if route != nil {
			facts = append(facts, expert.Fact{
				Type: "RouteSignal",
				Key:  task.Key,
				Fields: map[string]any{
					"top_needle":     route.TopNeedle,
					"top1_score":     route.Top1Score,
					"margin":         route.Margin,
					"context_tokens": float64(route.ContextTokens),
				},
			})
		}
		if attempt != nil {
			facts = append(facts, expert.Fact{
				Type: "AttemptOutcome",
				Key:  task.Key,
				Fields: map[string]any{
					"status":          attempt.Status,
					"ast_valid":       attempt.ASTValid,
					"verifier_passed": attempt.VerifierPassed,
					"patch":           attempt.Patch,
					"diagnostics":     attempt.Diagnostics,
				},
			})
		}

		sess := expert.NewSession(g.expertProg, nil, facts, expert.Options{
			BundleID:  g.bundleID,
			Overrides: g.overrides,
		})
		if res, err := sess.Run(context.Background()); err == nil {
			for _, act := range res.Activations {
				steps = append(steps, act.Arbitrace...)
			}
		}
	}
	return steps
}

// Decide evaluates the governed software factory policy on req and optionally executes local delegation or frontier escalation.
func (g *FactoryGateway) Decide(ctx context.Context, req FactoryDecideRequest) (FactoryDecideResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if g == nil {
		return FactoryDecideResponse{}, fmt.Errorf("factory gateway is not initialized")
	}
	if strings.TrimSpace(req.Task) == "" && strings.TrimSpace(req.Prefix) == "" && strings.TrimSpace(req.Target) == "" {
		return FactoryDecideResponse{}, fmt.Errorf("factory decide requires task, prefix, or target")
	}

	started := time.Now()
	finish := func(resp FactoryDecideResponse) FactoryDecideResponse {
		resp.LatencyMs = float64(time.Since(started).Microseconds()) / 1000.0
		if resp.Arbitrace == nil {
			resp.Arbitrace = []govern.ArbitraceStep{}
		}
		return resp
	}

	key := strings.TrimSpace(req.Key)
	if key == "" {
		key = g.nextKey()
	}
	lang := strings.TrimSpace(req.Language)
	if lang == "" {
		lang = NormalizeASTLanguage("", req.FilePath)
	}

	destructive := false
	if req.Destructive != nil {
		destructive = *req.Destructive
	} else {
		destructive = inferDestructiveTask(req.Task, req.Target, req.VerifyCommand)
	}

	repoCtx := g.resolveRepoContext(ctx, req.Task, lang, req.FilePath, req.RepoRoot, req.RepoCtx, req.Prefix, req.Target, req.Suffix)

	contextReady := false
	if req.ContextReady != nil {
		contextReady = *req.ContextReady
	} else {
		contextReady = strings.TrimSpace(req.Prefix) != "" ||
			strings.TrimSpace(req.Target) != "" ||
			strings.TrimSpace(req.Suffix) != "" ||
			strings.TrimSpace(req.FilePath) != "" ||
			strings.TrimSpace(req.RepoRoot) != "" ||
			strings.TrimSpace(repoCtx) != ""
	}

	routeSig, err := g.ScoreRoute(ctx, key, NeedleRouteQuery{
		Task:     req.Task,
		Language: lang,
		RepoCtx:  repoCtx,
		TopK:     max(5, req.MaxNeedles),
	}, req.Prefix, req.Target, req.Suffix, req.FilePath, req.RepoRoot)
	if err != nil {
		return FactoryDecideResponse{}, fmt.Errorf("score needle route: %w", err)
	}
	if len(req.NeedleIDs) > 0 && strings.TrimSpace(req.NeedleIDs[0]) != "" {
		routeSig.TopNeedle = strings.TrimSpace(req.NeedleIDs[0])
		if routeSig.Top1Score == 0 {
			routeSig.Top1Score = 1.0
			routeSig.Margin = 1.0
		}
	}
	if !contextReady {
		routeSig.ContextTokens = 0
	}

	hasVerifier := false
	if req.HasVerifier != nil {
		hasVerifier = *req.HasVerifier
	} else {
		hasVerifier = strings.TrimSpace(req.VerifyCommand) != "" ||
			NormalizeASTLanguage(lang, req.FilePath) != ""
		if !hasVerifier && len(routeSig.SelectedNeedles) > 0 {
			v := routeSig.SelectedNeedles[0].Entry.Spec.Verifier
			hasVerifier = v.VerifyAST || v.Command != "" || len(v.RequiredSubstrings) > 0
		}
	}

	evalCtx := map[string]any{
		"task": map[string]any{
			"key":           key,
			"task":          req.Task,
			"language":      lang,
			"destructive":   destructive,
			"has_verifier":  hasVerifier,
			"context_ready": contextReady,
		},
		"route": map[string]any{
			"top_needle":     routeSig.TopNeedle,
			"top1_score":     routeSig.Top1Score,
			"margin":         routeSig.Margin,
			"context_tokens": float64(routeSig.ContextTokens),
		},
		"attempt": map[string]any{
			"verifier_failed": false,
		},
	}

	action, reason, ruleName, stratSelected, needleTier, trace, err := g.evaluateGovernedContext(evalCtx)
	if err != nil {
		return FactoryDecideResponse{}, err
	}

	execute := true
	if req.Execute != nil {
		execute = *req.Execute
	}

	resp := FactoryDecideResponse{
		Key:              key,
		Action:           action,
		Status:           "decided",
		Reason:           reason,
		Rule:             ruleName,
		StrategySelected: stratSelected,
		NeedleTier:       needleTier,
		Route:            routeSig,
		Arbitrace:        trace,
	}

	if !execute || action == FactoryActionAskHuman || action == FactoryActionGatherContext {
		return finish(resp), nil
	}

	var failedPatch string
	var failedDiags string
	var astDiags []ASTDiagnostic

	if action == FactoryActionProceedLocal {
		if g.delegate == nil {
			resp.Status = "delegate_unavailable"
			return finish(resp), nil
		}
		requireVerify := true
		delResp, delErr := g.delegate.Delegate(ctx, DelegateRequest{
			Task:             req.Task,
			Language:         lang,
			FilePath:         req.FilePath,
			RepoRoot:         req.RepoRoot,
			RepoCtx:          repoCtx,
			Prefix:           req.Prefix,
			Target:           req.Target,
			Suffix:           req.Suffix,
			PromptFormat:     req.PromptFormat,
			NeedleIDs:        req.NeedleIDs,
			MaxNeedles:       req.MaxNeedles,
			Candidates:       req.Candidates,
			MaxNewTokens:     req.MaxNewTokens,
			ASTLookaheadK:    req.ASTLookaheadK,
			VerifyCommand:    req.VerifyCommand,
			VerifyWorkDir:    req.VerifyWorkDir,
			VerifyTimeoutSec: req.VerifyTimeoutSec,
			RequireVerify:    &requireVerify,
		})
		if delErr != nil {
			return FactoryDecideResponse{}, delErr
		}
		resp.LocalAttempt = &delResp
		if delResp.VerifierPassed {
			resp.Status = "verified"
			resp.Patch = delResp.Patch
			return finish(resp), nil
		}

		// Local verification failed: re-evaluate governed policy with verifier_failed=true so
		// escalation governance and full arbitrace are recorded deterministically.
		failedPatch = delResp.Patch
		failedDiags = formatDelegateDiagnostics(delResp)
		astDiags = delResp.Diagnostics

		evalCtx["attempt"] = map[string]any{"verifier_failed": true}
		escAction, escReason, escRule, escStrat, _, escTrace, escErr := g.evaluateGovernedContext(evalCtx)
		if escErr == nil {
			action = escAction
			resp.Action = escAction
			resp.Reason = firstNonEmpty(failedDiags, escReason)
			resp.Rule = escRule
			resp.StrategySelected = escStrat
			resp.Arbitrace = append(resp.Arbitrace, escTrace...)
		} else {
			action = FactoryActionEscalateFrontier
			resp.Action = FactoryActionEscalateFrontier
		}
	}

	if action == FactoryActionEscalateFrontier {
		if !g.hasFrontierBackend() {
			resp.Status = "escalate_required"
			return finish(resp), nil
		}
		clusterKey := deriveClusterKey(req.ClusterKey, lang, routeSig.TopNeedle)
		escResp, bp, escErr := g.EscalateAndTrack(ctx, FrontierEscalationPacket{
			Key:            key,
			Rule:           resp.Rule,
			Reason:         resp.Reason,
			Task:           req.Task,
			Language:       lang,
			FilePath:       req.FilePath,
			RepoRoot:       req.RepoRoot,
			RepoCtx:        repoCtx,
			Prefix:         req.Prefix,
			Target:         req.Target,
			Suffix:         req.Suffix,
			VerifyCommand:  req.VerifyCommand,
			TopNeedle:      routeSig.TopNeedle,
			FailedPatch:    failedPatch,
			Diagnostics:    failedDiags,
			ASTDiagnostics: astDiags,
			Arbitrace:      resp.Arbitrace,
			ClusterKey:     clusterKey,
		})
		if escErr != nil {
			return FactoryDecideResponse{}, escErr
		}
		resp.Escalation = &escResp
		resp.Blueprint = bp
		resp.Status = escResp.Status
		resp.Patch = escResp.Patch
	}

	return finish(resp), nil
}

func (g *FactoryGateway) hasFrontierBackend() bool {
	return g != nil && (g.frontierHandler != nil || g.frontierEndpoint != "")
}

// EscalateFrontier executes the frontier handler or OpenAI-compatible teacher endpoint with arbitrace + diagnostics,
// validates the returned patch, and appends passing patches to the JSONL/CorkscrewDB ledger.
func (g *FactoryGateway) EscalateFrontier(ctx context.Context, packet FrontierEscalationPacket) (FactoryEscalationResponse, *EscalationLedgerRecord, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if g == nil {
		return FactoryEscalationResponse{}, nil, fmt.Errorf("nil factory gateway")
	}
	lang := strings.TrimSpace(packet.Language)
	if lang == "" {
		lang = NormalizeASTLanguage("", packet.FilePath)
	}
	packet.Language = lang
	if packet.RepoCtx == "" {
		packet.RepoCtx = g.resolveRepoContext(ctx, packet.Task, lang, packet.FilePath, packet.RepoRoot, "", packet.Prefix, packet.Target, packet.Suffix)
	}
	packet.ClusterKey = deriveClusterKey(packet.ClusterKey, lang, packet.TopNeedle)
	if packet.Arbitrace == nil {
		packet.Arbitrace = []govern.ArbitraceStep{}
	}

	var res FrontierEscalationResult
	var err error
	switch {
	case g.frontierHandler != nil:
		res, err = g.frontierHandler(ctx, packet)
	case g.frontierEndpoint != "":
		res, err = g.callOpenAIFrontier(ctx, packet)
	default:
		return FactoryEscalationResponse{}, nil, fmt.Errorf("frontier escalation requires FrontierHandler or FrontierEndpoint")
	}
	if err != nil {
		return FactoryEscalationResponse{}, nil, err
	}

	patch := cleanTeacherCodeCompletion(res.Patch)
	teacherModel := firstNonEmpty(strings.TrimSpace(res.TeacherModel), g.frontierModel, defaultFrontierTeacherModelName)

	astEntry := resolveTreeSitterLanguage(lang, packet.FilePath)
	astValid, astOK, diags, astReason := verifyCandidateAST(astEntry, packet.Prefix, patch, packet.Suffix, nil)
	if astEntry == nil && strings.TrimSpace(patch) != "" {
		// When no tree-sitter grammar exists for a domain language, non-empty completion counts as syntactically acceptable.
		astValid = true
	}

	cmdOK := true
	var cmdReason string
	if astOK && strings.TrimSpace(packet.VerifyCommand) != "" {
		cmdOK, _, cmdReason = runFrontierCandidateVerifier(ctx, packet, patch, defaultDelegateVerifyTimeout)
	}

	passed := astOK && cmdOK && strings.TrimSpace(patch) != ""
	diagSummary := firstNonEmpty(astReason, cmdReason)
	if !astOK && len(diags) > 0 {
		diagSummary = formatASTDiagnosticsList(diags)
	}

	statusStr := "rejected"
	var rec *EscalationLedgerRecord
	if passed {
		statusStr = "resolved"
		built, appendErr := g.appendEscalationLedger(ctx, packet, patch, teacherModel, astValid)
		if appendErr != nil {
			return FactoryEscalationResponse{}, nil, appendErr
		}
		rec = &built
	}

	return FactoryEscalationResponse{
		Key:            packet.Key,
		Status:         statusStr,
		ClusterKey:     packet.ClusterKey,
		TeacherModel:   teacherModel,
		Patch:          patch,
		ASTValid:       astValid && passed,
		VerifierPassed: passed,
		LedgerPath:     g.ledgerPath,
		Diagnostics:    diagSummary,
		Arbitrace:      packet.Arbitrace,
	}, rec, nil
}

// EscalateAndTrack runs EscalateFrontier and, if verified, feeds the cluster tracker for FoundryBlueprint generation.
func (g *FactoryGateway) EscalateAndTrack(ctx context.Context, packet FrontierEscalationPacket) (FactoryEscalationResponse, *EmittedFoundryBlueprint, error) {
	escResp, rec, err := g.EscalateFrontier(ctx, packet)
	if err != nil {
		return FactoryEscalationResponse{}, nil, err
	}
	var bp *EmittedFoundryBlueprint
	if rec != nil {
		bp, err = g.RecordClusterEscalation(*rec)
		if err != nil {
			return escResp, nil, err
		}
	}
	return escResp, bp, nil
}

func (g *FactoryGateway) callOpenAIFrontier(ctx context.Context, packet FrontierEscalationPacket) (FrontierEscalationResult, error) {
	resolvedURL, resolvedMode, err := resolveOpenAIEndpoint(g.frontierEndpoint, g.frontierEndpointMode, DistillModeInstruct)
	if err != nil {
		return FrontierEscalationResult{}, err
	}

	sysPrompt := "You are a frontier software factory teacher repairing an escalated surgical code task. Output ONLY the exact replacement/completion code to insert between <PREFIX> and <SUFFIX> with no markdown fences or explanation."
	var userBuf strings.Builder
	if packet.Language != "" {
		fmt.Fprintf(&userBuf, "Language: %s\n", packet.Language)
	}
	if packet.Task != "" {
		fmt.Fprintf(&userBuf, "Task: %s\n", packet.Task)
	}
	if packet.Reason != "" {
		fmt.Fprintf(&userBuf, "Escalation Reason: %s\n", packet.Reason)
	}
	if packet.Diagnostics != "" {
		fmt.Fprintf(&userBuf, "Local Verifier Diagnostics:\n%s\n", packet.Diagnostics)
	}
	if packet.FailedPatch != "" {
		fmt.Fprintf(&userBuf, "Failed Local Candidate:\n%s\n", packet.FailedPatch)
	}
	if len(packet.Arbitrace) > 0 {
		traceBytes, _ := json.Marshal(packet.Arbitrace)
		fmt.Fprintf(&userBuf, "Arbitrace: %s\n", string(traceBytes))
	}
	if packet.RepoCtx != "" {
		fmt.Fprintf(&userBuf, "Repo Context:\n%s\n", packet.RepoCtx)
	}
	fmt.Fprintf(&userBuf, "<PREFIX>\n%s</PREFIX>\n<FILL_HERE>\n<SUFFIX>\n%s</SUFFIX>\n", packet.Prefix, packet.Suffix)

	client := g.frontierHTTPClient
	if client == nil {
		client = &http.Client{Timeout: 60 * time.Second}
	}

	cfg := DistillCollectConfig{
		Endpoint:     resolvedURL,
		EndpointMode: resolvedMode,
		APIKey:       g.frontierAPIKey,
		Model:        g.frontierModel,
		Mode:         DistillModeInstruct,
		SystemPrompt: sysPrompt,
		MaxTokens:    512,
		Temperature:  0,
	}
	completion, _, reqErr := queryTeacherWithRetries(ctx, client, cfg, distillPromptItem{
		Prompt: userBuf.String(),
	})
	if reqErr != nil {
		return FrontierEscalationResult{}, reqErr
	}
	return FrontierEscalationResult{
		Patch:        completion,
		TeacherModel: g.frontierModel,
	}, nil
}

func (g *FactoryGateway) appendEscalationLedger(
	ctx context.Context,
	packet FrontierEscalationPacket,
	patch string,
	teacherModel string,
	astValid bool,
) (EscalationLedgerRecord, error) {
	promptText := FormatSurgicalPrompt(g.tokenizer, "fim", packet.Task, packet.Language, packet.RepoCtx, packet.Prefix, packet.Target, packet.Suffix)
	fullText := promptText + patch + "<|endoftext|>"
	sum := sha256.Sum256([]byte(fullText))
	digest := hex.EncodeToString(sum[:])

	var vec []float32
	if g.embedder != nil {
		embedInput := strings.TrimSpace(packet.Task + "\n" + packet.Diagnostics + "\n" + patch)
		if embedInput != "" {
			if v, err := g.embedder.Embed(ctx, EmbeddingRoleDocument, embedInput); err == nil && len(v) > 0 {
				vec = append([]float32(nil), v...)
			}
		}
	}

	meta := map[string]string{
		"source":        "arbiter_frontier_escalation",
		"cluster_key":   packet.ClusterKey,
		"teacher_model": teacherModel,
	}
	if packet.Language != "" {
		meta["language"] = packet.Language
	}
	if packet.TopNeedle != "" {
		meta["top_needle"] = packet.TopNeedle
	}
	if packet.Reason != "" {
		meta["reason"] = packet.Reason
	}
	if packet.FilePath != "" {
		meta["file_path"] = packet.FilePath
	}

	rec := EscalationLedgerRecord{
		ID:             firstNonEmpty(packet.Key, digest[:16]),
		Key:            firstNonEmpty(packet.Key, digest[:16]),
		Text:           fullText,
		Vector:         vec,
		Metadata:       meta,
		Prompt:         promptText,
		Completion:     patch,
		Patch:          patch,
		Language:       packet.Language,
		Repo:           packet.RepoRoot,
		File:           packet.FilePath,
		RepoCtx:        packet.RepoCtx,
		FIMPrefix:      packet.Prefix,
		FIMSuffix:      packet.Suffix,
		FIMMiddle:      patch,
		Before:         packet.Target,
		Task:           packet.Task,
		Edit:           patch,
		TeacherModel:   teacherModel,
		ASTValid:       astValid,
		VerifierPassed: true,
		ClusterKey:     packet.ClusterKey,
		Reason:         packet.Reason,
		FailedPatch:    packet.FailedPatch,
		Diagnostics:    packet.Diagnostics,
		Arbitrace:      append([]govern.ArbitraceStep(nil), packet.Arbitrace...),
		SHA256:         digest,
		CreatedAt:      time.Now().UTC().Format(time.RFC3339),
	}

	g.ledgerMu.Lock()
	g.ledgerRecords[rec.Key] = rec
	ledgerPath := g.ledgerPath
	if ledgerPath != "" {
		if err := os.MkdirAll(filepath.Dir(ledgerPath), 0o755); err != nil {
			g.ledgerMu.Unlock()
			return EscalationLedgerRecord{}, fmt.Errorf("create escalation ledger dir: %w", err)
		}
		line, err := json.Marshal(rec)
		if err != nil {
			g.ledgerMu.Unlock()
			return EscalationLedgerRecord{}, fmt.Errorf("marshal escalation ledger record: %w", err)
		}
		f, err := os.OpenFile(ledgerPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
		if err != nil {
			g.ledgerMu.Unlock()
			return EscalationLedgerRecord{}, fmt.Errorf("open escalation ledger %q: %w", ledgerPath, err)
		}
		_, wErr := f.Write(append(line, '\n'))
		cErr := f.Close()
		if wErr != nil {
			g.ledgerMu.Unlock()
			return EscalationLedgerRecord{}, fmt.Errorf("write escalation ledger %q: %w", ledgerPath, wErr)
		}
		if cErr != nil {
			g.ledgerMu.Unlock()
			return EscalationLedgerRecord{}, fmt.Errorf("close escalation ledger %q: %w", ledgerPath, cErr)
		}
	}
	g.ledgerMu.Unlock()

	return rec, nil
}

func (g *FactoryGateway) lookupLedgerRecord(key string) (EscalationLedgerRecord, bool) {
	g.ledgerMu.Lock()
	defer g.ledgerMu.Unlock()
	rec, ok := g.ledgerRecords[key]
	return rec, ok
}

// RecordClusterEscalation adds a verified escalation record to its cluster in foundry://queue
// and emits a ready FoundryBlueprint JSON file when the cluster reaches ClusterThreshold.
func (g *FactoryGateway) RecordClusterEscalation(rec EscalationLedgerRecord) (*EmittedFoundryBlueprint, error) {
	if g == nil {
		return nil, fmt.Errorf("nil factory gateway")
	}
	clusterKey := deriveClusterKey(rec.ClusterKey, rec.Language, rec.Metadata["top_needle"])
	rec.ClusterKey = clusterKey
	recordKey := firstNonEmpty(rec.Key, rec.ID, rec.SHA256)

	g.clusterMu.Lock()
	defer g.clusterMu.Unlock()

	byKey := g.clusterKeysSeen[clusterKey]
	if byKey == nil {
		byKey = make(map[string]EscalationLedgerRecord)
		g.clusterKeysSeen[clusterKey] = byKey
	}
	byKey[recordKey] = rec

	count := len(byKey)
	if count < g.clusterThreshold || count-g.clusterMintedSize[clusterKey] < g.clusterThreshold {
		return nil, nil
	}

	keys := make([]string, 0, count)
	for k := range byKey {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	records := make([]EscalationLedgerRecord, 0, count)
	langSet := make(map[string]struct{})
	var langs []string
	teacherModel := g.frontierModel
	for _, k := range keys {
		item := byKey[k]
		records = append(records, item)
		if l := strings.ToLower(strings.TrimSpace(item.Language)); l != "" {
			if _, seen := langSet[l]; !seen {
				langSet[l] = struct{}{}
				langs = append(langs, l)
			}
		}
		if item.TeacherModel != "" {
			teacherModel = item.TeacherModel
		}
	}
	sort.Strings(langs)

	needleID := sanitizeNeedleID("foundry-" + clusterKey)
	if needleID == "" {
		needleID = "foundry-cluster"
	}

	var datasetPath string
	var blueprintPath string
	if g.foundryDir != "" {
		datasetsDir := filepath.Join(g.foundryDir, "datasets")
		blueprintsDir := filepath.Join(g.foundryDir, "blueprints")
		if err := os.MkdirAll(datasetsDir, 0o755); err != nil {
			return nil, fmt.Errorf("create foundry datasets dir: %w", err)
		}
		if err := os.MkdirAll(blueprintsDir, 0o755); err != nil {
			return nil, fmt.Errorf("create foundry blueprints dir: %w", err)
		}
		datasetPath = filepath.Join(datasetsDir, needleID+".jsonl")
		var buf bytes.Buffer
		for _, item := range records {
			line, err := json.Marshal(item)
			if err != nil {
				return nil, fmt.Errorf("marshal cluster dataset item: %w", err)
			}
			buf.Write(line)
			buf.WriteByte('\n')
		}
		if err := os.WriteFile(datasetPath, buf.Bytes(), 0o644); err != nil {
			return nil, fmt.Errorf("write cluster dataset %q: %w", datasetPath, err)
		}
		blueprintPath = filepath.Join(blueprintsDir, needleID+".blueprint.json")
	}

	tags := []string{"foundry", "escalated"}
	for _, part := range strings.FieldsFunc(clusterKey, func(r rune) bool { return r == ':' || r == '-' || r == '/' || r == '_' }) {
		if p := strings.ToLower(strings.TrimSpace(part)); p != "" {
			tags = append(tags, p)
		}
	}

	bp := FoundryBlueprint{
		Name:         "foundry-" + needleID,
		TeacherModel: teacherModel,
		Jobs: []FoundryNeedleJob{{
			Spec: NeedleSpec{
				ID:          needleID,
				Name:        needleID,
				Description: fmt.Sprintf("Distilled surgical LoRA needle for escalation cluster %s (%d verified examples)", clusterKey, count),
				Category:    "foundry-distilled",
				Languages:   langs,
				Tags:        tags,
				Rank:        8,
				Alpha:       16,
				Metrics: NeedleMetrics{
					TeacherModel: teacherModel,
				},
				Verifier: NeedleVerifierSpec{
					VerifyAST: true,
				},
			},
			DatasetPath: datasetPath,
			Steps:       50,
		}},
	}

	if blueprintPath != "" {
		rawBP, err := json.MarshalIndent(bp, "", "  ")
		if err != nil {
			return nil, fmt.Errorf("marshal FoundryBlueprint: %w", err)
		}
		if err := os.WriteFile(blueprintPath, append(rawBP, '\n'), 0o644); err != nil {
			return nil, fmt.Errorf("write FoundryBlueprint %q: %w", blueprintPath, err)
		}
	}

	g.clusterMintedSize[clusterKey] = count
	emitted := EmittedFoundryBlueprint{
		ClusterKey:    clusterKey,
		NeedleID:      needleID,
		RecordCount:   count,
		DatasetPath:   datasetPath,
		BlueprintPath: blueprintPath,
		Blueprint:     bp,
	}
	g.emittedBlueprints = append(g.emittedBlueprints, emitted)
	return &emitted, nil
}

// ── Arbiter CapabilityService gRPC Plugin Server ─────────────────────────────

// ArbiterPluginConfig configures an ArbiterPluginServer implementing arbiter.v1.CapabilityService.
type ArbiterPluginConfig struct {
	Name       string
	Version    string
	Gateway    *FactoryGateway
	GatewayCfg *FactoryGatewayConfig
	FactsPath  string
	RepoRoot   string
}

// ArbiterPluginServer implements arbiter.v1.CapabilityServiceServer for `eos arbiter-plugin`.
type ArbiterPluginServer struct {
	arbiterv1.UnimplementedCapabilityServiceServer

	name      string
	version   string
	gateway   *FactoryGateway
	factsPath string
	repoRoot  string

	mu                  sync.RWMutex
	tasks               map[string]FactoryTaskFact
	repoSignals         map[string]FactoryRepoSignalFact
	routedSignals       map[string]*arbiterv1.ExpertFact
	attemptOutcomes     map[string]*arbiterv1.ExpertFact
	escalationReceipts  map[string]*arbiterv1.ExpertFact
	escalationPackets   []FrontierEscalationPacket
	humanGateDeliveries []HumanGateDelivery

	routeCalls    atomic.Int64
	delegateCalls atomic.Int64
	escalateCalls atomic.Int64
	sinkCalls     atomic.Int64
}

// NewArbiterPluginServer constructs a live CapabilityService gRPC server backed by Eos + FactoryGateway.
func NewArbiterPluginServer(cfg ArbiterPluginConfig) (*ArbiterPluginServer, error) {
	gw := cfg.Gateway
	if gw == nil {
		gwCfg := FactoryGatewayConfig{}
		if cfg.GatewayCfg != nil {
			gwCfg = *cfg.GatewayCfg
		}
		var err error
		gw, err = NewFactoryGateway(gwCfg)
		if err != nil {
			return nil, err
		}
	}
	name := strings.TrimSpace(cfg.Name)
	if name == "" {
		name = defaultArbiterPluginName
	}
	ver := strings.TrimSpace(cfg.Version)
	if ver == "" {
		ver = defaultArbiterPluginVersion
	}
	return &ArbiterPluginServer{
		name:               name,
		version:            ver,
		gateway:            gw,
		factsPath:          strings.TrimSpace(cfg.FactsPath),
		repoRoot:           strings.TrimSpace(cfg.RepoRoot),
		tasks:              make(map[string]FactoryTaskFact),
		repoSignals:        make(map[string]FactoryRepoSignalFact),
		routedSignals:      make(map[string]*arbiterv1.ExpertFact),
		attemptOutcomes:    make(map[string]*arbiterv1.ExpertFact),
		escalationReceipts: make(map[string]*arbiterv1.ExpertFact),
	}, nil
}

// Gateway returns the underlying FactoryGateway.
func (s *ArbiterPluginServer) Gateway() *FactoryGateway {
	if s == nil {
		return nil
	}
	return s.gateway
}

// SetTasks replaces the in-memory TaskEvent snapshot served by eos-facts:// and prunes stale worker outputs for removed keys.
func (s *ArbiterPluginServer) SetTasks(tasks []FactoryTaskFact) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := make(map[string]FactoryTaskFact, len(tasks))
	for _, t := range tasks {
		k := strings.TrimSpace(t.Key)
		if k == "" {
			continue
		}
		t.Key = k
		next[k] = t
	}
	for oldKey := range s.tasks {
		if _, keep := next[oldKey]; !keep {
			delete(s.routedSignals, oldKey)
			delete(s.attemptOutcomes, oldKey)
			delete(s.escalationReceipts, oldKey)
		}
	}
	s.tasks = next
}

// UpsertTask inserts or updates a single TaskEvent in eos-facts:// and resets cached worker facts for that key.
func (s *ArbiterPluginServer) UpsertTask(task FactoryTaskFact) {
	k := strings.TrimSpace(task.Key)
	if k == "" {
		return
	}
	task.Key = k
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tasks[k] = task
	delete(s.routedSignals, k)
	delete(s.attemptOutcomes, k)
	delete(s.escalationReceipts, k)
}

// SetRepoSignals replaces the in-memory RepoSignal snapshot served by eos-facts://.
func (s *ArbiterPluginServer) SetRepoSignals(signals []FactoryRepoSignalFact) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := make(map[string]FactoryRepoSignalFact, len(signals))
	for _, sig := range signals {
		k := strings.TrimSpace(sig.Key)
		if k == "" {
			k = "primary"
		}
		sig.Key = k
		next[k] = sig
	}
	s.repoSignals = next
}

// EscalationPackets returns a snapshot of all FrontierEscalationPackets processed by frontier_escalate.
func (s *ArbiterPluginServer) EscalationPackets() []FrontierEscalationPacket {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]FrontierEscalationPacket, len(s.escalationPackets))
	copy(out, s.escalationPackets)
	return out
}

// HumanGateDeliveries returns all HumanGate outcomes delivered to the plugin sink.
func (s *ArbiterPluginServer) HumanGateDeliveries() []HumanGateDelivery {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]HumanGateDelivery, len(s.humanGateDeliveries))
	copy(out, s.humanGateDeliveries)
	return out
}

// EmittedBlueprints returns all FoundryBlueprints emitted by foundry://queue.
func (s *ArbiterPluginServer) EmittedBlueprints() []EmittedFoundryBlueprint {
	if s == nil || s.gateway == nil {
		return nil
	}
	return s.gateway.EmittedBlueprints()
}

// GetCapabilities implements arbiter.v1.CapabilityService.GetCapabilities.
func (s *ArbiterPluginServer) GetCapabilities(context.Context, *arbiterv1.GetCapabilitiesRequest) (*arbiterv1.GetCapabilitiesResponse, error) {
	return &arbiterv1.GetCapabilitiesResponse{
		Name:    s.name,
		Version: s.version,
		Sources: []*arbiterv1.SourceCapability{
			{
				Scheme:      "eos-facts",
				Description: "Eos software factory TaskEvent and RepoSignal fact source (eos-facts://...)",
			},
		},
		Sinks: []*arbiterv1.SinkCapability{
			{
				Kind:        "foundry",
				Description: "Foundry escalation cluster queue emitting FoundryBlueprint JSON at threshold (foundry://queue)",
			},
		},
		Workers: []*arbiterv1.WorkerCapability{
			{
				Kind:        "eos_router",
				Description: "Score surgical tasks via Eos Embedder + NeedleIndex -> RouteSignal",
			},
			{
				Kind:        "eos_delegate",
				Description: "Execute AST-guided local LoRA delegation via Eos DelegateEngine -> AttemptOutcome",
			},
			{
				Kind:        "frontier_escalate",
				Description: "Escalate tasks to frontier teacher with arbitrace + diagnostics and record JSONL ledger -> EscalationReceipt",
			},
		},
	}, nil
}

// LoadSource implements arbiter.v1.CapabilityService.LoadSource for `eos-facts://`.
func (s *ArbiterPluginServer) LoadSource(ctx context.Context, req *arbiterv1.LoadSourceRequest) (*arbiterv1.LoadSourceResponse, error) {
	target := strings.TrimSpace(req.GetTarget())
	if !strings.HasPrefix(strings.ToLower(target), "eos-facts://") {
		return nil, status.Errorf(codes.InvalidArgument, "unsupported source scheme in %q (want eos-facts://)", target)
	}

	s.mu.RLock()
	taskKeys := make([]string, 0, len(s.tasks))
	for k := range s.tasks {
		taskKeys = append(taskKeys, k)
	}
	sort.Strings(taskKeys)
	tasks := make([]FactoryTaskFact, 0, len(taskKeys))
	for _, k := range taskKeys {
		tasks = append(tasks, s.tasks[k])
	}

	repoKeys := make([]string, 0, len(s.repoSignals))
	for k := range s.repoSignals {
		repoKeys = append(repoKeys, k)
	}
	sort.Strings(repoKeys)
	repos := make([]FactoryRepoSignalFact, 0, len(repoKeys))
	for _, k := range repoKeys {
		repos = append(repos, s.repoSignals[k])
	}
	s.mu.RUnlock()

	// Optionally load facts from JSONL/JSON file if configured or encoded in target path.
	filePath := s.factsPath
	if filePath == "" {
		suffix := strings.TrimPrefix(target, "eos-facts://")
		if suffix != "" && suffix != "tasks" && suffix != "default" {
			if _, statErr := os.Stat(suffix); statErr == nil {
				filePath = suffix
			}
		}
	}
	if filePath != "" {
		fileTasks, fileRepos, err := loadFactsFromJSONL(filePath)
		if err != nil {
			return nil, status.Errorf(codes.Internal, "load eos-facts file %q: %v", filePath, err)
		}
		tasks = append(tasks, fileTasks...)
		repos = append(repos, fileRepos...)
	}

	if len(repos) == 0 && s.repoRoot != "" {
		repos = append(repos, inspectLiveRepoSignal(ctx, s.repoRoot))
	}

	out := make([]*arbiterv1.ExpertFact, 0, len(tasks)+len(repos))
	for _, t := range tasks {
		fact, err := taskFactToProto(t)
		if err != nil {
			return nil, status.Errorf(codes.Internal, "encode TaskEvent %q: %v", t.Key, err)
		}
		out = append(out, fact)
	}
	for _, r := range repos {
		fact, err := repoSignalToProto(r)
		if err != nil {
			return nil, status.Errorf(codes.Internal, "encode RepoSignal %q: %v", r.Key, err)
		}
		out = append(out, fact)
	}

	return &arbiterv1.LoadSourceResponse{Facts: out}, nil
}

// ExecuteWorker implements arbiter.v1.CapabilityService.ExecuteWorker for eos_router, eos_delegate, and frontier_escalate.
func (s *ArbiterPluginServer) ExecuteWorker(ctx context.Context, req *arbiterv1.ExecuteWorkerRequest) (*arbiterv1.ExecuteWorkerResponse, error) {
	if req.GetWorker() == nil || req.GetDelivery() == nil || req.GetDelivery().GetOutcome() == nil {
		return nil, status.Error(codes.InvalidArgument, "worker spec and delivery outcome are required")
	}

	workerKind := strings.TrimSpace(req.GetWorker().GetKind())
	workerName := strings.TrimSpace(req.GetWorker().GetName())
	dispatchKey := workerKind
	if dispatchKey == "" || dispatchKey == "eos" {
		dispatchKey = workerName
	}

	params := map[string]any{}
	if req.GetDelivery().GetOutcome().GetParams() != nil {
		params = req.GetDelivery().GetOutcome().GetParams().AsMap()
	}

	switch dispatchKey {
	case "eos_router":
		return s.executeRouterWorker(ctx, params)
	case "eos_delegate":
		return s.executeDelegateWorker(ctx, params)
	case "frontier_escalate":
		return s.executeFrontierWorker(ctx, req.GetDelivery(), params)
	default:
		return nil, status.Errorf(codes.InvalidArgument, "unsupported worker kind %q (name=%q)", workerKind, workerName)
	}
}

func (s *ArbiterPluginServer) executeRouterWorker(ctx context.Context, params map[string]any) (*arbiterv1.ExecuteWorkerResponse, error) {
	s.routeCalls.Add(1)
	key := scalarAnyString(params["key"])
	if key == "" {
		return nil, status.Error(codes.InvalidArgument, "eos_router requires outcome param key")
	}

	taskText := scalarAnyString(params["task"])
	lang := scalarAnyString(params["language"])
	filePath := scalarAnyString(params["file_path"])
	repoRoot := scalarAnyString(params["repo_root"])
	prefix := scalarAnyString(params["prefix"])
	target := scalarAnyString(params["target"])
	suffix := scalarAnyString(params["suffix"])

	if taskFact, ok := s.lookupTask(key); ok {
		taskText = firstNonEmpty(taskText, taskFact.Task)
		lang = firstNonEmpty(lang, taskFact.Language)
		filePath = firstNonEmpty(filePath, taskFact.FilePath)
		repoRoot = firstNonEmpty(repoRoot, taskFact.RepoRoot)
		prefix = firstNonEmpty(prefix, taskFact.Prefix)
		target = firstNonEmpty(target, taskFact.Target)
		suffix = firstNonEmpty(suffix, taskFact.Suffix)
	}

	sig, err := s.gateway.ScoreRoute(ctx, key, NeedleRouteQuery{
		Task:     taskText,
		Language: lang,
		TopK:     5,
	}, prefix, target, suffix, filePath, repoRoot)
	if err != nil {
		return nil, status.Errorf(codes.Internal, "eos_router score %q: %v", key, err)
	}
	if sig.ContextTokens <= 0 {
		// Ensure context_ready TaskEvents that have a task description still report positive context tokens.
		sig.ContextTokens = max(1, estimateTokenCount([]string{taskText}))
	}

	fields, err := structpb.NewStruct(map[string]any{
		"top_needle":     sig.TopNeedle,
		"top1_score":     sig.Top1Score,
		"margin":         sig.Margin,
		"context_tokens": float64(sig.ContextTokens),
	})
	if err != nil {
		return nil, status.Errorf(codes.Internal, "marshal RouteSignal fields: %v", err)
	}

	fact := &arbiterv1.ExpertFact{
		Type:   "RouteSignal",
		Key:    key,
		Fields: fields,
	}

	s.mu.Lock()
	s.routedSignals[key] = fact
	facts := sortedProtoFactMap(s.routedSignals)
	s.mu.Unlock()

	return &arbiterv1.ExecuteWorkerResponse{Facts: facts}, nil
}

func (s *ArbiterPluginServer) executeDelegateWorker(ctx context.Context, params map[string]any) (*arbiterv1.ExecuteWorkerResponse, error) {
	s.delegateCalls.Add(1)
	key := scalarAnyString(params["key"])
	if key == "" {
		return nil, status.Error(codes.InvalidArgument, "eos_delegate requires outcome param key")
	}
	if s.gateway == nil || s.gateway.delegate == nil {
		return nil, status.Error(codes.FailedPrecondition, "eos_delegate requires a configured DelegateEngine")
	}

	taskText := scalarAnyString(params["task"])
	lang := scalarAnyString(params["language"])
	topNeedle := scalarAnyString(params["top_needle"])
	filePath := scalarAnyString(params["file_path"])
	repoRoot := scalarAnyString(params["repo_root"])
	prefix := scalarAnyString(params["prefix"])
	target := scalarAnyString(params["target"])
	suffix := scalarAnyString(params["suffix"])
	verifyCmd := scalarAnyString(params["verify_command"])

	if taskFact, ok := s.lookupTask(key); ok {
		taskText = firstNonEmpty(taskText, taskFact.Task)
		lang = firstNonEmpty(lang, taskFact.Language)
		filePath = firstNonEmpty(filePath, taskFact.FilePath)
		repoRoot = firstNonEmpty(repoRoot, taskFact.RepoRoot)
		prefix = firstNonEmpty(prefix, taskFact.Prefix)
		target = firstNonEmpty(target, taskFact.Target)
		suffix = firstNonEmpty(suffix, taskFact.Suffix)
		verifyCmd = firstNonEmpty(verifyCmd, taskFact.VerifyCommand)
	}

	var needleIDs []string
	if topNeedle != "" {
		needleIDs = []string{topNeedle}
	}
	requireVerify := true
	repoCtx := s.gateway.resolveRepoContext(ctx, taskText, lang, filePath, repoRoot, "", prefix, target, suffix)
	delResp, err := s.gateway.delegate.Delegate(ctx, DelegateRequest{
		Task:          taskText,
		Language:      lang,
		FilePath:      filePath,
		RepoRoot:      repoRoot,
		RepoCtx:       repoCtx,
		Prefix:        prefix,
		Target:        target,
		Suffix:        suffix,
		NeedleIDs:     needleIDs,
		VerifyCommand: verifyCmd,
		RequireVerify: &requireVerify,
	})
	if err != nil {
		return nil, status.Errorf(codes.Internal, "eos_delegate %q: %v", key, err)
	}

	diags := ""
	if !delResp.VerifierPassed {
		diags = formatDelegateDiagnostics(delResp)
	}

	fields, err := structpb.NewStruct(map[string]any{
		"status":          delResp.Status,
		"ast_valid":       delResp.ASTValid,
		"verifier_passed": delResp.VerifierPassed,
		"patch":           delResp.Patch,
		"diagnostics":     diags,
	})
	if err != nil {
		return nil, status.Errorf(codes.Internal, "marshal AttemptOutcome fields: %v", err)
	}

	fact := &arbiterv1.ExpertFact{
		Type:   "AttemptOutcome",
		Key:    key,
		Fields: fields,
	}

	s.mu.Lock()
	s.attemptOutcomes[key] = fact
	facts := sortedProtoFactMap(s.attemptOutcomes)
	s.mu.Unlock()

	return &arbiterv1.ExecuteWorkerResponse{Facts: facts}, nil
}

func (s *ArbiterPluginServer) executeFrontierWorker(
	ctx context.Context,
	delivery *arbiterv1.DeliveryContext,
	params map[string]any,
) (*arbiterv1.ExecuteWorkerResponse, error) {
	s.escalateCalls.Add(1)
	key := scalarAnyString(params["key"])
	if key == "" {
		return nil, status.Error(codes.InvalidArgument, "frontier_escalate requires outcome param key")
	}

	taskFact, hasTask := s.lookupTask(key)
	taskText := firstNonEmpty(scalarAnyString(params["task"]), taskFact.Task)
	lang := firstNonEmpty(scalarAnyString(params["language"]), taskFact.Language)
	reason := scalarAnyString(params["reason"])
	topNeedle := scalarAnyString(params["top_needle"])
	failedPatch := scalarAnyString(params["failed_patch"])
	diagnostics := scalarAnyString(params["diagnostics"])
	filePath := firstNonEmpty(scalarAnyString(params["file_path"]), taskFact.FilePath)
	repoRoot := firstNonEmpty(scalarAnyString(params["repo_root"]), taskFact.RepoRoot)
	prefix := firstNonEmpty(scalarAnyString(params["prefix"]), taskFact.Prefix)
	target := firstNonEmpty(scalarAnyString(params["target"]), taskFact.Target)
	suffix := firstNonEmpty(scalarAnyString(params["suffix"]), taskFact.Suffix)
	verifyCmd := firstNonEmpty(scalarAnyString(params["verify_command"]), taskFact.VerifyCommand)
	clusterKey := deriveClusterKey(firstNonEmpty(scalarAnyString(params["cluster_key"]), taskFact.ClusterKey), lang, topNeedle)

	if !hasTask {
		taskFact = FactoryTaskFact{
			Key:           key,
			Task:          taskText,
			Language:      lang,
			Destructive:   false,
			HasVerifier:   true,
			ContextReady:  true,
			FilePath:      filePath,
			RepoRoot:      repoRoot,
			Prefix:        prefix,
			Target:        target,
			Suffix:        suffix,
			VerifyCommand: verifyCmd,
			ClusterKey:    clusterKey,
		}
	}

	routeSnapshot, attemptSnapshot := s.lookupWorkerSnapshots(key)
	if topNeedle == "" && routeSnapshot != nil {
		topNeedle = routeSnapshot.TopNeedle
	}
	if failedPatch == "" && attemptSnapshot != nil {
		failedPatch = attemptSnapshot.Patch
	}
	if diagnostics == "" && attemptSnapshot != nil {
		diagnostics = attemptSnapshot.Diagnostics
	}

	trace := s.gateway.BuildExpertArbitrace(taskFact, routeSnapshot, attemptSnapshot)

	packet := FrontierEscalationPacket{
		Key:           key,
		Arbiter:       delivery.GetArbiterName(),
		Rule:          delivery.GetOutcome().GetRule(),
		Reason:        reason,
		Task:          taskText,
		Language:      lang,
		FilePath:      filePath,
		RepoRoot:      repoRoot,
		Prefix:        prefix,
		Target:        target,
		Suffix:        suffix,
		VerifyCommand: verifyCmd,
		TopNeedle:     topNeedle,
		FailedPatch:   failedPatch,
		Diagnostics:   diagnostics,
		Arbitrace:     trace,
		ClusterKey:    clusterKey,
	}

	s.mu.Lock()
	s.escalationPackets = append(s.escalationPackets, packet)
	s.mu.Unlock()

	escResp, err := func() (FactoryEscalationResponse, error) {
		r, _, e := s.gateway.EscalateFrontier(ctx, packet)
		return r, e
	}()
	if err != nil {
		return nil, status.Errorf(codes.Internal, "frontier_escalate %q: %v", key, err)
	}

	fields, err := structpb.NewStruct(map[string]any{
		"status":        escResp.Status,
		"cluster_key":   escResp.ClusterKey,
		"teacher_model": escResp.TeacherModel,
		"patch":         escResp.Patch,
		"ast_valid":     escResp.ASTValid,
		"ledger_path":   escResp.LedgerPath,
	})
	if err != nil {
		return nil, status.Errorf(codes.Internal, "marshal EscalationReceipt fields: %v", err)
	}

	fact := &arbiterv1.ExpertFact{
		Type:   "EscalationReceipt",
		Key:    key,
		Fields: fields,
	}

	s.mu.Lock()
	s.escalationReceipts[key] = fact
	facts := sortedProtoFactMap(s.escalationReceipts)
	s.mu.Unlock()

	return &arbiterv1.ExecuteWorkerResponse{Facts: facts}, nil
}

// DeliverOutcome implements arbiter.v1.CapabilityService.DeliverOutcome for `foundry://queue` and `foundry://human-gate`.
func (s *ArbiterPluginServer) DeliverOutcome(_ context.Context, req *arbiterv1.DeliverOutcomeRequest) (*arbiterv1.DeliverOutcomeResponse, error) {
	s.sinkCalls.Add(1)
	del := req.GetDelivery()
	if del == nil || del.GetOutcome() == nil {
		return nil, status.Error(codes.InvalidArgument, "delivery and outcome are required")
	}
	target := strings.TrimSpace(del.GetHandlerTarget())
	params := map[string]any{}
	if del.GetOutcome().GetParams() != nil {
		params = del.GetOutcome().GetParams().AsMap()
	}

	switch {
	case strings.EqualFold(target, "foundry://human-gate") || del.GetOutcome().GetName() == "HumanGate":
		item := HumanGateDelivery{
			DeliveryID: del.GetDeliveryId(),
			Arbiter:    del.GetArbiterName(),
			Key:        scalarAnyString(params["key"]),
			Action:     firstNonEmpty(scalarAnyString(params["action"]), FactoryActionAskHuman),
			Task:       scalarAnyString(params["task"]),
			Reason:     scalarAnyString(params["reason"]),
			Params:     params,
		}
		s.mu.Lock()
		s.humanGateDeliveries = append(s.humanGateDeliveries, item)
		s.mu.Unlock()
		return &arbiterv1.DeliverOutcomeResponse{}, nil

	case strings.HasPrefix(strings.ToLower(target), "foundry://"):
		key := scalarAnyString(params["key"])
		clusterKey := scalarAnyString(params["cluster_key"])
		patch := scalarAnyString(params["patch"])

		rec, ok := s.gateway.lookupLedgerRecord(key)
		if !ok {
			taskFact, _ := s.lookupTask(key)
			lang := firstNonEmpty(scalarAnyString(params["language"]), taskFact.Language)
			clusterKey = deriveClusterKey(firstNonEmpty(clusterKey, taskFact.ClusterKey), lang, scalarAnyString(params["top_needle"]))
			promptText := FormatSurgicalPrompt(s.gateway.tokenizer, "fim", taskFact.Task, lang, "", taskFact.Prefix, taskFact.Target, taskFact.Suffix)
			fullText := promptText + patch + "<|endoftext|>"
			sum := sha256.Sum256([]byte(fullText + ":" + key))
			digest := hex.EncodeToString(sum[:])
			rec = EscalationLedgerRecord{
				ID:             firstNonEmpty(key, digest[:16]),
				Key:            firstNonEmpty(key, digest[:16]),
				Text:           fullText,
				Metadata:       map[string]string{"cluster_key": clusterKey, "language": lang},
				Prompt:         promptText,
				Completion:     patch,
				Patch:          patch,
				Language:       lang,
				FIMPrefix:      taskFact.Prefix,
				FIMSuffix:      taskFact.Suffix,
				FIMMiddle:      patch,
				Before:         taskFact.Target,
				Task:           firstNonEmpty(scalarAnyString(params["task"]), taskFact.Task),
				Edit:           patch,
				TeacherModel:   s.gateway.frontierModel,
				ASTValid:       true,
				VerifierPassed: true,
				ClusterKey:     clusterKey,
				SHA256:         digest,
				CreatedAt:      time.Now().UTC().Format(time.RFC3339),
			}
		}
		if clusterKey != "" {
			rec.ClusterKey = clusterKey
		}
		if _, err := s.gateway.RecordClusterEscalation(rec); err != nil {
			return nil, status.Errorf(codes.Internal, "record foundry cluster %q: %v", rec.ClusterKey, err)
		}
		return &arbiterv1.DeliverOutcomeResponse{}, nil

	default:
		return nil, status.Errorf(codes.InvalidArgument, "unsupported foundry sink target %q", target)
	}
}

func (s *ArbiterPluginServer) lookupTask(key string) (FactoryTaskFact, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	t, ok := s.tasks[key]
	return t, ok
}

func (s *ArbiterPluginServer) lookupWorkerSnapshots(key string) (*FactoryRouteSignal, *FactoryAttemptOutcome) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	var route *FactoryRouteSignal
	if rf, ok := s.routedSignals[key]; ok && rf.GetFields() != nil {
		m := rf.GetFields().AsMap()
		route = &FactoryRouteSignal{
			Key:           key,
			TopNeedle:     scalarAnyString(m["top_needle"]),
			Top1Score:     scalarAnyFloat(m["top1_score"]),
			Margin:        scalarAnyFloat(m["margin"]),
			ContextTokens: int(scalarAnyFloat(m["context_tokens"])),
		}
	}

	var attempt *FactoryAttemptOutcome
	if af, ok := s.attemptOutcomes[key]; ok && af.GetFields() != nil {
		m := af.GetFields().AsMap()
		attempt = &FactoryAttemptOutcome{
			Key:            key,
			Status:         scalarAnyString(m["status"]),
			ASTValid:       scalarAnyBool(m["ast_valid"]),
			VerifierPassed: scalarAnyBool(m["verifier_passed"]),
			Patch:          scalarAnyString(m["patch"]),
			Diagnostics:    scalarAnyString(m["diagnostics"]),
		}
	}
	return route, attempt
}

// ── Helpers ──────────────────────────────────────────────────────────────────

func taskFactToProto(t FactoryTaskFact) (*arbiterv1.ExpertFact, error) {
	fields := map[string]any{
		"task":          t.Task,
		"language":      firstNonEmpty(t.Language, "unknown"),
		"destructive":   t.Destructive,
		"has_verifier":  t.HasVerifier,
		"context_ready": t.ContextReady,
	}
	setOptionalString(fields, "file_path", t.FilePath)
	setOptionalString(fields, "repo_root", t.RepoRoot)
	setOptionalString(fields, "prefix", t.Prefix)
	setOptionalString(fields, "target", t.Target)
	setOptionalString(fields, "suffix", t.Suffix)
	setOptionalString(fields, "verify_command", t.VerifyCommand)
	setOptionalString(fields, "cluster_key", t.ClusterKey)

	st, err := structpb.NewStruct(fields)
	if err != nil {
		return nil, err
	}
	return &arbiterv1.ExpertFact{
		Type:   "TaskEvent",
		Key:    t.Key,
		Fields: st,
	}, nil
}

func repoSignalToProto(r FactoryRepoSignalFact) (*arbiterv1.ExpertFact, error) {
	fields := map[string]any{
		"repo_root":    r.RepoRoot,
		"language":     firstNonEmpty(r.Language, "go"),
		"has_git":      r.HasGit,
		"dirty_files":  float64(r.DirtyFiles),
		"has_verifier": r.HasVerifier,
	}
	if r.Indexed != nil {
		fields["indexed"] = *r.Indexed
	}
	st, err := structpb.NewStruct(fields)
	if err != nil {
		return nil, err
	}
	return &arbiterv1.ExpertFact{
		Type:   "RepoSignal",
		Key:    firstNonEmpty(r.Key, "primary"),
		Fields: st,
	}, nil
}

func setOptionalString(dst map[string]any, key, val string) {
	if val != "" {
		dst[key] = val
	}
}

func sortedProtoFactMap(m map[string]*arbiterv1.ExpertFact) []*arbiterv1.ExpertFact {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]*arbiterv1.ExpertFact, 0, len(keys))
	for _, k := range keys {
		out = append(out, m[k])
	}
	return out
}

func runFrontierCandidateVerifier(
	ctx context.Context,
	packet FrontierEscalationPacket,
	patch string,
	timeoutSec int,
) (bool, string, string) {
	cmdStr := strings.TrimSpace(packet.VerifyCommand)
	if cmdStr == "" {
		return true, "", ""
	}
	if timeoutSec <= 0 {
		timeoutSec = defaultDelegateVerifyTimeout
	}

	ext := filepath.Ext(packet.FilePath)
	if ext == "" && packet.Language != "" {
		ext = "." + strings.ToLower(strings.TrimSpace(packet.Language))
	}
	tmpFile, err := os.CreateTemp("", "eos-frontier-verify-*"+ext)
	if err != nil {
		return false, "", fmt.Sprintf("create frontier verifier temp file: %v", err)
	}
	tmpPath := tmpFile.Name()
	defer os.Remove(tmpPath)

	fullCandidate := packet.Prefix + patch + packet.Suffix
	if _, err := tmpFile.WriteString(fullCandidate); err != nil {
		_ = tmpFile.Close()
		return false, "", fmt.Sprintf("write frontier verifier temp file: %v", err)
	}
	_ = tmpFile.Close()

	expanded := strings.ReplaceAll(cmdStr, "{file}", tmpPath)
	cmdCtx, cancel := context.WithTimeout(ctx, time.Duration(timeoutSec)*time.Second)
	defer cancel()

	cmd := exec.CommandContext(cmdCtx, "sh", "-c", expanded)
	if rr := strings.TrimSpace(packet.RepoRoot); rr != "" {
		cmd.Dir = rr
	}
	cmd.Env = append(os.Environ(), "EOS_CANDIDATE_FILE="+tmpPath)
	outBytes, err := cmd.CombinedOutput()
	out := strings.TrimSpace(string(outBytes))
	if err != nil {
		if cmdCtx.Err() == context.DeadlineExceeded {
			return false, out, fmt.Sprintf("verifier command timed out after %ds", timeoutSec)
		}
		return false, out, fmt.Sprintf("verifier command failed: %v", err)
	}
	return true, out, ""
}

func formatDelegateDiagnostics(resp DelegateResponse) string {
	var parts []string
	if r := strings.TrimSpace(resp.Reason); r != "" {
		parts = append(parts, r)
	}
	if out := strings.TrimSpace(resp.VerifierOutput); out != "" {
		parts = append(parts, out)
	}
	if astStr := formatASTDiagnosticsList(resp.Diagnostics); astStr != "" {
		parts = append(parts, astStr)
	}
	if len(parts) == 0 {
		return "local verification failed"
	}
	return strings.Join(parts, "; ")
}

func formatASTDiagnosticsList(diags []ASTDiagnostic) string {
	if len(diags) == 0 {
		return ""
	}
	msgs := make([]string, 0, min(len(diags), 4))
	for i := 0; i < len(diags) && i < 4; i++ {
		d := diags[i]
		if d.Row > 0 || d.Column > 0 {
			msgs = append(msgs, fmt.Sprintf("L%d:%d %s", d.Row+1, d.Column+1, d.Message))
		} else if d.Message != "" {
			msgs = append(msgs, d.Message)
		}
	}
	return strings.Join(msgs, ", ")
}

func deriveClusterKey(explicit, lang, topNeedle string) string {
	if c := strings.TrimSpace(explicit); c != "" {
		return c
	}
	l := strings.ToLower(strings.TrimSpace(lang))
	if l == "" {
		l = "general"
	}
	n := strings.TrimSpace(topNeedle)
	if n == "" {
		n = "unrouted"
	}
	return l + ":" + n
}

func loadFactsFromJSONL(path string) ([]FactoryTaskFact, []FactoryRepoSignalFact, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	var tasks []FactoryTaskFact
	var repos []FactoryRepoSignalFact
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var probe struct {
			Type string `json:"type"`
		}
		_ = json.Unmarshal([]byte(line), &probe)
		if strings.EqualFold(probe.Type, "RepoSignal") {
			var r FactoryRepoSignalFact
			if err := json.Unmarshal([]byte(line), &r); err != nil {
				return nil, nil, err
			}
			repos = append(repos, r)
			continue
		}
		var t FactoryTaskFact
		if err := json.Unmarshal([]byte(line), &t); err != nil {
			return nil, nil, err
		}
		if t.Key != "" {
			tasks = append(tasks, t)
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, nil, err
	}
	return tasks, repos, nil
}

func inspectLiveRepoSignal(ctx context.Context, repoRoot string) FactoryRepoSignalFact {
	clean := filepath.Clean(repoRoot)
	hasGit := false
	if _, err := os.Stat(filepath.Join(clean, ".git")); err == nil {
		hasGit = true
	}
	dirty := 0
	if hasGit {
		cmdCtx, cancel := context.WithTimeout(ctx, 2*time.Second)
		cmd := exec.CommandContext(cmdCtx, "git", "-C", clean, "status", "--porcelain")
		if out, err := cmd.Output(); err == nil {
			for _, line := range strings.Split(strings.TrimSpace(string(out)), "\n") {
				if strings.TrimSpace(line) != "" {
					dirty++
				}
			}
		}
		cancel()
	}
	hasVerifier := false
	for _, marker := range []string{"go.mod", "Cargo.toml", "package.json", "pyproject.toml", "Makefile"} {
		if _, err := os.Stat(filepath.Join(clean, marker)); err == nil {
			hasVerifier = true
			break
		}
	}
	indexed := false
	return FactoryRepoSignalFact{
		Key:         "primary",
		RepoRoot:    clean,
		Language:    "go",
		HasGit:      hasGit,
		DirtyFiles:  dirty,
		HasVerifier: hasVerifier,
		Indexed:     &indexed,
	}
}

func scalarAnyString(v any) string {
	switch val := v.(type) {
	case nil:
		return ""
	case string:
		return val
	default:
		return fmt.Sprint(val)
	}
}

func scalarAnyFloat(v any) float64 {
	switch val := v.(type) {
	case float64:
		return val
	case float32:
		return float64(val)
	case int:
		return float64(val)
	case int64:
		return float64(val)
	default:
		return 0
	}
}

func scalarAnyBool(v any) bool {
	b, _ := v.(bool)
	return b
}

// ── Semantic Repo Context Provider (CorkscrewDB Adapter Contract) ────────────

// RepoContextRequest describes a surgical task lookup sent to a RepoContextProvider.
type RepoContextRequest struct {
	Task     string `json:"task"`
	Language string `json:"language,omitempty"`
	FilePath string `json:"file_path,omitempty"`
	RepoRoot string `json:"repo_root,omitempty"`
	Prefix   string `json:"prefix,omitempty"`
	Target   string `json:"target,omitempty"`
	Suffix   string `json:"suffix,omitempty"`
	TopK     int    `json:"top_k,omitempty"`
}

// RepoContextProvider retrieves compact <|repo_ctx|> text for a surgical task
// without introducing a direct Go package cycle from eos -> corkscrewdb.
type RepoContextProvider interface {
	RetrieveContext(ctx context.Context, req RepoContextRequest) (string, error)
}

// CorkscrewHTTPContextProviderConfig configures HTTP retrieval from CorkscrewDB's
// GET /memories/search endpoint.
type CorkscrewHTTPContextProviderConfig struct {
	Endpoint         string
	Collection       string
	Token            string
	AgentID          string
	Mode             string // "", "hybrid", "dense", "bm25" (defaults to "hybrid")
	TopK             int
	FilterByLanguage bool
	MaxBytes         int
	HTTPClient       *http.Client
}

// CorkscrewHTTPContextProvider queries CorkscrewDB over HTTP (/memories/search)
// to populate semantic <|repo_ctx|> for Arbiter routing, delegation, and escalation.
type CorkscrewHTTPContextProvider struct {
	endpoint         string
	collection       string
	token            string
	agentID          string
	mode             string
	topK             int
	filterByLanguage bool
	maxBytes         int
	client           *http.Client
}

// NewCorkscrewHTTPContextProvider constructs a CorkscrewHTTPContextProvider.
func NewCorkscrewHTTPContextProvider(cfg CorkscrewHTTPContextProviderConfig) *CorkscrewHTTPContextProvider {
	topK := cfg.TopK
	if topK <= 0 {
		topK = 5
	}
	maxBytes := cfg.MaxBytes
	if maxBytes <= 0 {
		maxBytes = maxRepoContextBytes
	}
	collection := strings.TrimSpace(cfg.Collection)
	if collection == "" {
		collection = "repo_context"
	}
	mode := strings.ToLower(strings.TrimSpace(cfg.Mode))
	if mode == "" {
		mode = "hybrid"
	}
	agentID := strings.TrimSpace(cfg.AgentID)
	if agentID == "" {
		agentID = "eos-factory"
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	return &CorkscrewHTTPContextProvider{
		endpoint:         strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/"),
		collection:       collection,
		token:            strings.TrimSpace(cfg.Token),
		agentID:          agentID,
		mode:             mode,
		topK:             topK,
		filterByLanguage: cfg.FilterByLanguage,
		maxBytes:         maxBytes,
		client:           client,
	}
}

func buildRepoContextSearchQuery(req RepoContextRequest) string {
	var parts []string
	if t := strings.TrimSpace(req.Task); t != "" {
		parts = append(parts, t)
	}
	if fp := strings.TrimSpace(req.FilePath); fp != "" {
		parts = append(parts, filepath.Base(fp))
	}
	if tgt := strings.TrimSpace(req.Target); tgt != "" {
		if len(tgt) > 256 {
			tgt = tgt[:256]
		}
		parts = append(parts, tgt)
	} else if pref := strings.TrimSpace(req.Prefix); pref != "" {
		if len(pref) > 256 {
			pref = pref[len(pref)-256:]
		}
		parts = append(parts, pref)
	}
	return strings.TrimSpace(strings.Join(parts, "\n"))
}

// RetrieveContext queries CorkscrewDB's GET /memories/search endpoint and formats
// the ranked hits into a compact <|repo_ctx|> block.
func (p *CorkscrewHTTPContextProvider) RetrieveContext(ctx context.Context, req RepoContextRequest) (string, error) {
	if p == nil || p.endpoint == "" {
		return "", nil
	}
	queryText := buildRepoContextSearchQuery(req)
	if queryText == "" {
		return "", nil
	}
	k := req.TopK
	if k <= 0 || k > p.topK {
		k = p.topK
	}

	u, err := url.Parse(p.endpoint + "/memories/search")
	if err != nil {
		return "", fmt.Errorf("parse corkscrew endpoint: %w", err)
	}
	qv := u.Query()
	qv.Set("collection", p.collection)
	qv.Set("q", queryText)
	qv.Set("k", fmt.Sprintf("%d", k))
	qv.Set("mode", p.mode)
	if p.filterByLanguage && strings.TrimSpace(req.Language) != "" {
		qv.Add("filter", "language:"+strings.ToLower(strings.TrimSpace(req.Language)))
	}
	u.RawQuery = qv.Encode()

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return "", err
	}
	if p.token != "" {
		httpReq.Header.Set("Authorization", "Bearer "+p.token)
	}
	if p.agentID != "" {
		httpReq.Header.Set("X-Agent-ID", p.agentID)
	}

	resp, err := p.client.Do(httpReq)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("corkscrew search HTTP %d", resp.StatusCode)
	}

	var payload struct {
		Results []struct {
			ID       string            `json:"id"`
			Score    float32           `json:"score"`
			Text     string            `json:"text"`
			Metadata map[string]string `json:"metadata"`
		} `json:"results"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return "", fmt.Errorf("decode corkscrew search response: %w", err)
	}
	if len(payload.Results) == 0 {
		return "", nil
	}

	var b strings.Builder
	for _, hit := range payload.Results {
		header := firstNonEmpty(hit.Metadata["file_path"], hit.Metadata["path"], hit.ID)
		snippet := strings.TrimSpace(hit.Text)
		if snippet == "" {
			continue
		}
		var block string
		if header != "" {
			block = fmt.Sprintf("// ref: %s (score=%.3f)\n%s\n", header, hit.Score, snippet)
		} else {
			block = snippet + "\n"
		}
		if b.Len()+len(block) > p.maxBytes {
			remain := p.maxBytes - b.Len()
			if remain > 16 {
				b.WriteString(block[:remain])
			}
			break
		}
		b.WriteString(block)
	}
	return strings.TrimSpace(b.String()), nil
}

// ── Closed-Loop Foundry Auto-Mint Watcher ────────────────────────────────────

// FoundryMintFunc allows callers/tests to intercept mint execution inside FoundryWatcher.
type FoundryMintFunc func(ctx context.Context, cfg FoundryMintConfig) (FoundryMintReport, error)

// FoundryWatcherConfig configures automatic Q4 + tq_mrl needle minting and hot-reload
// when Arbiter emits FoundryBlueprint JSON files into <FoundryDir>/blueprints/.
type FoundryWatcherConfig struct {
	FoundryDir     string
	BlueprintDir   string
	OutDir         string
	IndexOutPath   string
	StatePath      string
	SeedNeedleDirs []string

	BaseModelPath   string
	InitHFDir       string
	EmbedderPath    string
	Embedder        Embedder
	TeacherEndpoint string
	TeacherAPIKey   string
	TeacherModel    string

	WeightFormat  WeightQuantFormat
	GroupSize     int
	EmbedFormat   NeedleEmbedFormat
	Rank          int
	Alpha         float32
	Targets       string
	Steps         int
	BatchSize     int
	SeqLen        int
	LearningRate  float32
	UseBF16       bool
	PEFTDType     string
	Workers       int
	CanaryRollout bool
	PollInterval  time.Duration

	Gateway     *FactoryGateway
	MintHandler FoundryMintFunc
}

type foundryWatcherState struct {
	Processed map[string]string `json:"processed"` // filename -> content sha256
}

// FoundryWatcher polls emitted FoundryBlueprint JSON files, mints Q4 .needle adapters
// (optionally tagged as "canary-*" for Arbiter 50% rollout), rebuilds needle.idx in
// tq_mrl format, and hot-reloads FactoryGateway + DelegateEngine in place.
type FoundryWatcher struct {
	cfg           FoundryWatcherConfig
	blueprintDir  string
	outDir        string
	indexOutPath  string
	statePath     string
	weightFormat  WeightQuantFormat
	groupSize     int
	embedFormat   NeedleEmbedFormat
	pollInterval  time.Duration
	mintHandler   FoundryMintFunc
	mu            sync.Mutex
	processedSHAs map[string]string
}

// NewFoundryWatcher initializes a FoundryWatcher over cfg.
func NewFoundryWatcher(cfg FoundryWatcherConfig) (*FoundryWatcher, error) {
	foundryDir := firstNonEmpty(strings.TrimSpace(cfg.FoundryDir), ".eos-foundry")
	blueprintDir := firstNonEmpty(strings.TrimSpace(cfg.BlueprintDir), filepath.Join(foundryDir, "blueprints"))
	outDir := firstNonEmpty(strings.TrimSpace(cfg.OutDir), foundryDir)
	indexOutPath := firstNonEmpty(strings.TrimSpace(cfg.IndexOutPath), filepath.Join(outDir, "needle.idx"))
	statePath := firstNonEmpty(strings.TrimSpace(cfg.StatePath), filepath.Join(outDir, "watcher_state.json"))

	weightFmt := WeightFormatQ4
	if strings.TrimSpace(string(cfg.WeightFormat)) != "" {
		parsed, err := ParseWeightQuantFormat(string(cfg.WeightFormat))
		if err != nil {
			return nil, err
		}
		weightFmt = parsed
	}
	groupSize := cfg.GroupSize
	if groupSize <= 0 {
		groupSize = defaultLinearWeightGroupSize
	}
	embedFmt := NeedleEmbedFormatTQMRL
	if strings.TrimSpace(string(cfg.EmbedFormat)) != "" {
		parsed, err := ParseNeedleEmbedFormat(string(cfg.EmbedFormat))
		if err != nil {
			return nil, err
		}
		embedFmt = parsed
	}
	pollInterval := cfg.PollInterval
	if pollInterval <= 0 {
		pollInterval = 2 * time.Second
	}
	mintFn := cfg.MintHandler
	if mintFn == nil {
		mintFn = RunNeedleFoundryMint
	}

	processed := make(map[string]string)
	if raw, err := os.ReadFile(statePath); err == nil {
		var st foundryWatcherState
		if json.Unmarshal(raw, &st) == nil && st.Processed != nil {
			processed = st.Processed
		}
	}

	return &FoundryWatcher{
		cfg:           cfg,
		blueprintDir:  blueprintDir,
		outDir:        outDir,
		indexOutPath:  indexOutPath,
		statePath:     statePath,
		weightFormat:  weightFmt,
		groupSize:     groupSize,
		embedFormat:   embedFmt,
		pollInterval:  pollInterval,
		mintHandler:   mintFn,
		processedSHAs: processed,
	}, nil
}

func (w *FoundryWatcher) saveStateLocked() error {
	if w.statePath == "" {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(w.statePath), 0o755); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(foundryWatcherState{Processed: w.processedSHAs}, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(w.statePath, append(raw, '\n'), 0o644)
}

// PollOnce processes any new or updated FoundryBlueprint files once, updates the
// active NeedleIndex, and reloads FactoryGateway if configured.
func (w *FoundryWatcher) PollOnce(ctx context.Context) ([]FoundryMintReport, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	w.mu.Lock()
	defer w.mu.Unlock()

	entries, err := os.ReadDir(w.blueprintDir)
	if os.IsNotExist(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read blueprints dir %q: %w", w.blueprintDir, err)
	}

	var files []string
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".json") {
			continue
		}
		files = append(files, entry.Name())
	}
	sort.Strings(files)

	var reports []FoundryMintReport
	var reloadedAny bool

	for _, name := range files {
		if err := ctx.Err(); err != nil {
			return reports, err
		}
		fullPath := filepath.Join(w.blueprintDir, name)
		raw, err := os.ReadFile(fullPath)
		if err != nil {
			return reports, fmt.Errorf("read blueprint %q: %w", fullPath, err)
		}
		sum := sha256.Sum256(raw)
		hexSum := hex.EncodeToString(sum[:])
		if prev, ok := w.processedSHAs[name]; ok && prev == hexSum {
			continue
		}

		mintBPPath := fullPath
		if w.cfg.CanaryRollout {
			var bp FoundryBlueprint
			if err := json.Unmarshal(raw, &bp); err != nil {
				return reports, fmt.Errorf("parse blueprint %q: %w", fullPath, err)
			}
			for i := range bp.Jobs {
				id := strings.TrimSpace(bp.Jobs[i].Spec.ID)
				if id != "" && !strings.HasPrefix(id, "canary-") && !strings.HasPrefix(id, "disabled-") {
					bp.Jobs[i].Spec.ID = "canary-" + id
					if strings.TrimSpace(bp.Jobs[i].Spec.Name) == "" || bp.Jobs[i].Spec.Name == id {
						bp.Jobs[i].Spec.Name = bp.Jobs[i].Spec.ID
					}
				}
			}
			stagedDir := filepath.Join(w.outDir, "blueprints-staged")
			if err := os.MkdirAll(stagedDir, 0o755); err != nil {
				return reports, fmt.Errorf("create staged blueprints dir: %w", err)
			}
			mintBPPath = filepath.Join(stagedDir, name)
			stagedBytes, err := json.MarshalIndent(bp, "", "  ")
			if err != nil {
				return reports, fmt.Errorf("marshal canary blueprint: %w", err)
			}
			if err := os.WriteFile(mintBPPath, append(stagedBytes, '\n'), 0o644); err != nil {
				return reports, fmt.Errorf("write canary blueprint %q: %w", mintBPPath, err)
			}
		}

		rep, err := w.mintHandler(ctx, FoundryMintConfig{
			BaseModelPath:   w.cfg.BaseModelPath,
			InitHFDir:       w.cfg.InitHFDir,
			BlueprintPath:   mintBPPath,
			OutDir:          w.outDir,
			TeacherEndpoint: w.cfg.TeacherEndpoint,
			TeacherAPIKey:   w.cfg.TeacherAPIKey,
			TeacherModel:    w.cfg.TeacherModel,
			EmbedderPath:    w.cfg.EmbedderPath,
			WeightFormat:    w.weightFormat,
			GroupSize:       w.groupSize,
			EmbedFormat:     w.embedFormat,
			Rank:            w.cfg.Rank,
			Alpha:           w.cfg.Alpha,
			Targets:         w.cfg.Targets,
			Steps:           w.cfg.Steps,
			BatchSize:       w.cfg.BatchSize,
			SeqLen:          w.cfg.SeqLen,
			LearningRate:    w.cfg.LearningRate,
			UseBF16:         w.cfg.UseBF16,
			PEFTDType:       w.cfg.PEFTDType,
			Workers:         w.cfg.Workers,
		})
		if err != nil {
			return reports, fmt.Errorf("mint blueprint %q: %w", name, err)
		}
		reports = append(reports, rep)
		w.processedSHAs[name] = hexSum
		reloadedAny = true
	}

	if reloadedAny {
		if err := w.rebuildAndReloadLocked(ctx); err != nil {
			return reports, err
		}
		if err := w.saveStateLocked(); err != nil {
			return reports, fmt.Errorf("save watcher state: %w", err)
		}
	}
	return reports, nil
}

func (w *FoundryWatcher) rebuildAndReloadLocked(ctx context.Context) error {
	emb := w.cfg.Embedder
	var openedEmb Embedder
	if emb == nil && w.cfg.Gateway != nil {
		emb = w.cfg.Gateway.embedder
	}
	if emb == nil && strings.TrimSpace(w.cfg.EmbedderPath) != "" {
		var err error
		openedEmb, err = OpenEmbedder(ctx, w.cfg.EmbedderPath)
		if err != nil {
			return fmt.Errorf("open watcher embedder %q: %w", w.cfg.EmbedderPath, err)
		}
		defer openedEmb.Close()
		emb = openedEmb
	}

	var dirs []string
	seenDir := make(map[string]struct{})
	addDir := func(d string) {
		clean := strings.TrimSpace(d)
		if clean == "" {
			return
		}
		clean = filepath.Clean(clean)
		if _, err := os.Stat(clean); err != nil {
			return
		}
		if _, ok := seenDir[clean]; !ok {
			seenDir[clean] = struct{}{}
			dirs = append(dirs, clean)
		}
	}
	for _, d := range w.cfg.SeedNeedleDirs {
		addDir(d)
	}
	addDir(filepath.Join(w.outDir, "needles"))
	if len(dirs) == 0 {
		return nil
	}

	effectiveFmt := w.embedFormat
	if emb == nil {
		effectiveFmt = NeedleEmbedFormatF32
	} else if effectiveFmt == NeedleEmbedFormatTQMRL {
		if _, mrlErr := defaultMRLSpecForDim(emb.Dim()); mrlErr != nil {
			effectiveFmt = NeedleEmbedFormatTQ4
		}
	}

	merged, err := BuildNeedleIndexWithFormat(ctx, dirs, emb, effectiveFmt)
	if err != nil {
		return fmt.Errorf("rebuild merged needle index: %w", err)
	}
	if w.cfg.Gateway != nil {
		if existing := w.cfg.Gateway.CurrentRegistry(); existing != nil {
			existing.mu.RLock()
			var existingEntries []NeedleIndexEntry
			for i, e := range existing.Entries {
				vecCopy := append([]float32(nil), e.Embedding...)
				if len(vecCopy) == 0 && existing.hasEmbeddingAtLocked(i) && existing.EmbedDim > 0 {
					// Preserve any in-memory embeddings only when present on disk/entries.
				}
				entryCopy := e
				entryCopy.Embedding = vecCopy
				existingEntries = append(existingEntries, entryCopy)
			}
			existing.mu.RUnlock()

			merged.mu.RLock()
			existingIDs := make(map[string]struct{}, len(merged.Entries))
			for _, e := range merged.Entries {
				existingIDs[e.Spec.ID] = struct{}{}
			}
			merged.mu.RUnlock()

			for _, e := range existingEntries {
				if _, ok := existingIDs[e.Spec.ID]; ok {
					continue
				}
				if len(e.Embedding) == 0 && emb != nil {
					if v, embErr := emb.Embed(ctx, "document", formatNeedleCardText(e.Spec)); embErr == nil && len(v) > 0 {
						e.Embedding = v
					}
				}
				merged.Upsert(e)
			}
		}
	}

	if w.indexOutPath != "" {
		if err := SaveNeedleIndexWithFormat(w.indexOutPath, merged, effectiveFmt); err != nil {
			return fmt.Errorf("save merged needle index %q: %w", w.indexOutPath, err)
		}
	}
	if w.cfg.Gateway != nil {
		w.cfg.Gateway.ReloadRegistry(merged)
	}
	return nil
}

// Run polls for new FoundryBlueprints on PollInterval until ctx is canceled.
func (w *FoundryWatcher) Run(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if _, err := w.PollOnce(ctx); err != nil {
		return err
	}
	ticker := time.NewTicker(w.pollInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
			if _, err := w.PollOnce(ctx); err != nil {
				fmt.Fprintf(os.Stderr, "[foundry-watch] poll error: %v\n", err)
			}
		}
	}
}
