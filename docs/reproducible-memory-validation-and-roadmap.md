# Reproducible memory: validation and proposed roadmap

Research date: 2026-09-24. Eos checkout: `eb3ffe76f2efd533af97226181bc940330c3401d`. CorkScrewDB checkout: `b025c7e686504a3b11119bbda23791965421c710`.

This evaluates both supplied proposals against local code, sealed assets, recorded experiments, and primary external sources. Recommendations below are proposed work, not implemented capabilities or promotion decisions. Existing user changes were preserved. No model was trained, benchmark suite rerun, default changed, or commit created.

## Judgment

The strongest direction is **portable, replayable memory with measured model upgrades**. Treat source history and the executable retrieval recipe as durable state, and embeddings and indexes as materialized derivatives with explicit retention policies. Agent developers then get three useful operations: reproduce an earlier retrieval, compare a candidate model on their own workload, and upgrade without losing access to history.

The build-system analogy is productive: reproducibility requires all inputs and execution semantics, not merely a hash of weights. A sealed package is a strong distribution boundary. Pure Go simplifies deployment, but neither the language nor the file format alone establishes determinism or a unique market position.

The proposal understates an existing asset: the imported BGE candidate already supplies a much stronger measured quality baseline. Prioritize serving correctness, a fair cost/quality comparison, and a compact reproducible execution path. Treat full integer BERT inference and cross-model bridge training as later, separately gated investments.

## What the evidence supports

| Claim | Finding | Evidence and qualification |
|---|---|---|
| Tiny native default trails BM25 | Confirmed for the tracked three-set results | README and promoted manifest agree on the native scores below. These are recorded results, not reruns in this investigation. |
| Default is roughly 5M parameters and 5.09 MB | Approximately right; architecture details need correction | Direct sealed-package inspection found 4,718,592 stored tensor elements, all marked `q8`; 4,194,304 are the `[16384,256]` token table: 88.9% of elements. Two encoder repeats reuse the stored parameter set. |
| Shipped default has RoPE and query/document role embeddings | Incorrect for the inspected Eos default | Sealed manifest has neither declaration; the seven weight tensors have no role table. Manifest normalization resolves absent position encoding to `none`, and role conditioning requires an explicit declaration. Current model-building capabilities must not be attributed to an older shipped artifact. |
| Local fine-tuning has plateaued | Supported for the documented local recipes | `eos-distillation-compact-default-spec.md` documents the local-row ceiling. This does not prove the architecture's maximum attainable quality. |
| Larger model collapsed to 0.078 | Correct historical experiment, overstated conclusion | The cached-tokenizer random-start probe reached macro 0.078073 using a fine-tuning recipe. The subsequent one-epoch scratch attempt also failed. This rejects those training recipes, not pretrained larger students. |
| QMSum is 0.52 versus Qwen's 0.85 | Numerically supported, limited scope | Eos 0.517955842 versus Qwen3 q4 0.848162307 comes from a **doc20/query20 capped diagnostic**. Different child-vector/storage budgets also complicate comparisons. `quality_claim=false` remains appropriate. |
| Hybrid yields about +0.12 macro | Supported for the recorded policy | Dense 0.297181608 to calibrated hybrid 0.416066185. Different API/quantized hybrid rows exist; do not merge them into one benchmark result. |
| q5+q8 is 432 B/vector and close to dense | Supported as a candidate profile | August mixed-width anchor passed six checks within its 0.002 nDCG tolerance. This is vector payload accounting at 256 dimensions, not total database bytes. |
| q5-direct is up to 14× faster | Supported on a particular backend/workload | FiQA p95 5.7 ms versus 81.2 ms in the RTX 5070 Ti/CUDA harness. SciFact q5-direct loses about 0.0056 nDCG versus dense. It is neither a universal CPU result nor exact quality equality on every set. |
| AOQT's current work is only +7e-4 on the tiny model | Too compressed to endorse | D384/1,536-angle topology is confirmed, but that is a different dimensional lane from the 256d shipped default. The exact “latest” delta needs an artifact, split, and scoring policy; it was not independently reproduced here. |

Local sources: [default plan](default-corkscrew-embedder-plan.md), [distillation specification](eos-distillation-compact-default-spec.md), [long-context evidence](local-long-context-embedder-wedge.md), [mixed rerank anchor](anchors/eos-mixed-rerank-eval-v021/mixed-rerank-summary.md), [q5-direct anchor](anchors/eos-c1-sidecar-eval-v021/c1-eval-summary.md), and [manifest](../assets/corkscrewdb-default-embedder/manifest.json).

### The missing quality baseline

| nDCG@10 | Native default | BM25, README control | Imported BGE selected package |
|---|---:|---:|---:|
| SciFact | 0.564538 | 0.6618 | 0.712707 |
| NFCorpus | 0.205746 | 0.3045 | 0.343785 |
| FiQA | 0.121261 | 0.2321 | 0.403496 |
| Macro | 0.297182 | 0.399467 | 0.486663 |

BGE is about +0.18948 absolute macro above the native default. Its q8 macro is 0.485482 and q4 macro 0.460950. This substantially strengthens the pretrained-student argument, while making “Eos has only a weak model” an inaccurate description of the repository.

I checked all three stored dense metrics and vector manifests, which record full document/query counts of 5,183/300, 3,633/323, and 57,600/648. FiQA records one relevant document without text. The selected package still exists and hashes to `841b0d851c06290daeeab4bf4d25cb1dd7bb87920316dac950e1b556a3bae763`; its size is 179,307,385 bytes. This is not the proposed 33 MB int8 deployment.

Evidence is in `runs/bge-selected-package-full-gate-v1-20260629T000000Z/{dataset}/eval/dense.metrics.json`, corresponding `vectors/manifest.json`, and `.tiller/scratch/codex/selected-bge-package-full-gate-summary-v1.json`. The June 30 readiness file says `ready_for_review`, with `quality_claim=false` and `default_alias_changed=false`; older similarly named summaries still say incomplete. Readiness is not proof of a released default.

The vector manifests identify `pretrained_bert_host_reference` execution. A separate recorded provider smoke reports 1,790.7 ms cold load, 450.062 ms first query, 58.82 documents/s at batch 64, and 1,595 MiB peak RSS. These are workload-specific historical measurements. The dense evaluator's cache-reading throughput must not be presented as model-inference speed. Measure realistic text lengths and current CPU-only execution before setting product budgets.

## Serving and identity findings

| Finding | Assessment | Concrete next check/change |
|---|---|---|
| Provider API has no role or context | Confirmed: `EmbeddingProvider` exposes `Encode` and `EncodeBatch` | Add an optional context-taking query/document capability; route writes, recompute, live search, historical search, and remote paths explicitly. |
| Imported BGE ordinary text writes use query role | Confirmed by call path | Non-recompute `encodeWriteText` calls `Encode`, whose BGE implementation applies query role. Recompute writes call `EncodeBatch`, which applies document role. Add end-to-end role tests, not only direct-provider smoke tests. |
| Native default bypasses learned roles | Not confirmed for the shipped default | `Embed` uses raw role, but this artifact is not role-conditioned and evaluation auto mode also selects raw. New role-conditioned native packages still need the interface fix. |
| Provider work is serialized and not cancellable | Confirmed, per provider instance | Forward calls share a mutex and receive `context.Background()`. Preserve synchronization until scratch ownership is understood; use bounded workers with independent scratch or immutable weights. Context propagation alone cannot interrupt an uncooperative kernel. |
| Eos and CorkScrewDB ship different assets | Confirmed by fresh hashes and sizes | Eos: `e0eca16f…`, 5,092,355 bytes; CorkScrewDB: `f494915a…`, 5,092,305 bytes. Both match their own pins. This is release alignment work, not corruption and not permission to overwrite an existing vector space. |
| Federation loses the fingerprint | Confirmed by serialization and comparison | Protobuf `EmbeddingConfig` carries only ID/dimension; both conversion functions omit fingerprint; peer validation compares the full local/remote structs. A nonempty local fingerprint therefore cannot equal the round-tripped config. Add a real two-node test and protocol capability negotiation. |
| Default silently falls back to hash embedding | Confirmed, with an existing guard | `newDefaultProvider` returns the builtin on load failure. Recompute collections reject that implicit fallback; ordinary opens can still use it. Default production loading should return the error; fallback should be explicit and separately identified. |
| Custom model fingerprints can collide trivially | Additional confirmed defect | `LoadEosProvider` does not populate artifact/tokenizer SHA fields, producing `<backend>::`. Default fingerprints truncate hashes to 12 hex characters and identify backend kind, not the complete executable. Hash actual loaded content and semantic contracts. |
| Every version records its model | Absent from the inspected schema | `Version` has text, vectors, metadata, HLC/actor/time, and tombstone, but no embedding-space identity. A migration needs serialization, WAL/snapshot, replication, and view support, not just a new Go field. |
| ReQuantize enables age tiers today | Not yet | It requires recompute mode, processes full history under the collection write lock during its in-memory phase, and updates collection-wide width/seed. Mixed per-version widths and text-only searchable history require additional index/storage design. |

Evidence locations in `/home/draco/work/corkscrewdb`: `embed.go:5`, `eos_provider.go:90`, `eos_provider.go:260`, `eos_provider.go:384`, `collection.go:117`, `collection.go:1031`, `default_provider.go:12`, `federation.go:142`, `proto/corkscrewdb.proto:33`, `transport_grpc.go:748`, `entry.go:19`, and `corkscrewdb.go:363`. Eos role resolution is in `runtime/retrieval_eval.go:480`; raw-role execution and manifest normalization are in `runtime/embedding_model.go`.

Role corrections change model semantics. Preserve legacy collections' declared behavior and migrate explicitly; do not silently start encoding new documents differently into an existing index.

## Positioning: what to keep and what to remove

Keep the promise of local ownership, reproducible retrieval, historical memory, and measured upgrades. Remove “everyone uses an outside service,” “uncontested,” and “nobody else can.” [SQLite-AI](https://github.com/sqliteai/sqlite-ai) already performs local embedding/inference inside SQLite. [Chroma](https://cookbook.chromadb.dev/core/collections/) has a local ONNX default embedder. [Lance](https://www.lancedb.com/blog/branching-and-shallow-clone) documents branching, shallow cloning, and version history. These examples do not prove that they offer the proposed complete reproducibility contract, but they disprove the broad exclusivity claims.

Python, ONNX, or a GPU backend is not categorically incapable of reproducibility. Pinning complete semantics and validating implementations is the requirement. Eos's advantage would be making that contract an ordinary, integrated feature with fewer operational dependencies. Native Go training is an implementation advantage, not evidence that competing systems cannot fit adapters.

The README currently describes a Go core with CGo CUDA/Metal execution and host fallbacks for other backends. A pure-Go CPU release must be a tested profile with explicit capabilities; the whole current stack should not be described as uniformly integer-only or CGo-free.

Suggested positioning: **“An embedded memory database that can reproduce past retrievals and evaluate model upgrades against your own history.”**

## Specify the reproducible function

Use three nested identities rather than one overloaded “model hash”:

``` text
EmbeddingSpaceID = H(model payload, tokenizer and preprocessing,
                     query/document contracts, pooling, projection,
                     normalization, output format, arithmetic-spec version)
CodeFormatID     = H(EmbeddingSpaceID, rotation/projection payload,
                     quantizer/codebook version, width, norm encoding,
                     rounding, packing and serialization)
RetrievalPlanID  = H(scoring, sparse analyzer/statistics policy, fusion,
                     reranker/adapter, filters, tie-breaking, index policy)
```

Use a canonical, domain-separated encoding. A sealed artifact hash can stand in for `EmbeddingSpaceID` only when it transitively commits to every listed component. A whole-file digest including goldens and notices is useful for transport verification; a separate semantic identity prevents a notice-only edit from invalidating all cached vectors. Avoid circular hashes when embedding goldens in their own package.

Keep backend/build fingerprints as provenance until a particular implementation passes the portable conformance contract. Goldens are necessary regression evidence, not a proof over every possible input.

### Three separate guarantees

1. **Embedding equality:** identical canonical input and role produce identical canonical vector bytes.
2. **Code equality:** those vectors produce identical stored codes, including norm/residual fields, rotations, thresholds, codebooks, and packing.
3. **Retrieval equality:** a fixed corpus snapshot and retrieval plan produce identical ordered IDs, versions, and canonical scores.

Integer weights alone establish none of these. Weighted pooling, activation scales, division, clipping, final normalization, and serialization must have specified behavior. Bound accumulators: token weights and long inputs can require int64 even when individual dot products fit int32. Define empty text, invalid UTF-8, Unicode normalization, repeated tokens, overflow, truncation, and zero norms.

[I-BERT](https://proceedings.mlr.press/v139/kim21d.html) establishes the feasibility of integer-only transformer inference using approximations for nonlinear operations. It does not certify an Eos implementation. Start with a static scalar reference; integer LayerNorm/softmax/GELU for BERT add significant implementation and quality work.

The FMA concern is real: the [Go specification](https://go.dev/ref/spec#Floating-point_operators) permits fusion across statements and says explicit conversions force the corresponding rounding. `float32(x*y)+z` constrains the product; casting only the final expression is insufficient. This does not by itself standardize SIMD reduction order, transcendental functions, or quantizer initialization. Audit TurboQuant as well: its current module includes floating-point rotations, norm calculations, projections, and target-specific dot kernels. CorkScrewDB compares both code bytes and float norm bit patterns.

Do not interchange SIMD operations by name. [Go's operation definitions](https://go.dev/src/simd/archsimd/ops_amd64.go) distinguish int16 pair products yielding int32 from unsigned-byte × signed-byte products saturating to int16. Two `255*127` products total 64,770, beyond int16; widening after saturation cannot recover the result. Prove bounds or choose a widening path matching the scalar contract.

The repository uses Go 1.26. Its [SIMD package is experimental and amd64-specific](https://go.dev/doc/go1.26). The blanket “Go WASM has no SIMD” statement is now stale: [Go 1.27 documents experimental wasm and arm64 SIMD](https://go.dev/doc/go1.27). Keep the portable scalar path independent of that evolving API. WASM also needs tokenizer parity, bounded memory, worker execution, persistent storage, and tested browser transfer/encoding behavior.

## Retrieval receipts and historical semantics

A receipt containing only HLC, model hash, and quantizer seed cannot reproduce a search. It must bind the query or a resolvable query reference, role/instructions, filters, top-k/overfetch, snapshot identity, retrieval plan, embedding/code identities, adapters, sparse statistics, and tie-breaking. Record the candidate/index state when approximate search is used. Include the effective time for recency scoring and the visible authorization scope when it changes results.

An HLC cutoff alone is not a distributed snapshot commitment: replicas may have different received events or late-arriving historical writes. Add a content-addressed snapshot/manifest or a replicated event frontier. Result IDs/version IDs and a result digest let replay detect mismatches instead of merely returning a plausible ranking.

Offer three clearly different operations:

| Operation | Content | Retrieval semantics |
|---|---|---|
| Historical replay | Original snapshot | Original retained model, adapter, quantizer, sparse statistics, and search plan |
| Search historical content | Chosen past snapshot | An explicitly chosen current or historical retrieval plan |
| Evaluate an upgrade | Frozen evaluation snapshot | Old and candidate plans compared on the same queries |

For the first portable exact mode, use deterministic flat search and a canonical scorer. Identical embeddings do not make HNSW graphs or concurrent candidate traversal identical. An ANN receipt can preserve candidates for exact rerank replay, but that reproduces the reranking stage rather than independently replaying candidate discovery. Label that scope.

A 2036 replay promise requires retention of the executable contract, models, source snapshot, and compatible runtime—not just retaining a hash. Export a self-contained archive and validate restoration. Deletion or expired retention must make replay explicitly unavailable. Versioned transaction time answers “what had been recorded then”; real-world validity dates are a separate temporal dimension when agent memories describe past/future events.

## Model strategy: a measured two-tier experiment

Static embeddings are a credible experiment, not a demonstrated replacement. The [Sentence Transformers static-model work](https://huggingface.co/blog/static-embeddings) reports large CPU speedups and substantial retained benchmark quality, with contrastive training and Matryoshka learning. Those reported ratios are against its baselines and workloads, not this unusually small Eos transformer. [Model2Vec](https://github.com/MinishLab/model2vec) provides a different, dataset-free initialization/distillation route. Do not conflate it with supervised sentence-level distillation.

The [Model2Vec distillation documentation](https://minish.ai/packages/model2vec/distillation/) specifically discusses Qwen3, last-token pooling, and int8 export, while warning that the strongest original embedder need not yield the strongest static model. Run a small teacher bakeoff including BGE and Qwen rather than treating Qwen as predetermined. [Qwen's model contract](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) includes query instructions and last-token pooling; caches without their exact role, preprocessing, dimensions, and truncation provenance are not interchangeable training targets.

Sentence-vector caches support training a weighted bag-of-token student from text/target pairs. They do not directly supply the token-level teacher outputs used by classic Model2Vec extraction. The existing `FitVectorDistill` updates the native compact student; a static student needs its own parameter/gradient path. Its train-only projection also means low teacher-vector loss does not guarantee useful distances in the served student space. Include relational/ranking losses and evaluate native outputs.

Control vocabulary size deliberately. A 16,384 × 256 int8 table is 4 MiB before tokenizer/scales. A teacher-sized vocabulary can multiply this substantially; inheriting it is not a free choice. Fixed token weights can be folded into an offline-quantized contribution table, simplifying deterministic pooling. Train separate small query/document projections if they earn their bytes and latency. Pooling remains insensitive to token order, so test negation, entity binding, numbers, and instruction distinctions.

Use this bounded comparison before a large training campaign:

| Candidate | Purpose |
|---|---|
| BM25 alone | Lexical quality and cost floor |
| Both pinned shipped native packages | Consumer correctness and release-alignment baseline |
| Imported BGE package | Existing quality ceiling for the local experiment |
| Public static retrieval model | Test whether the architecture is competitive before custom training |
| BGE-derived static 128/256d | Test the already validated teacher |
| Qwen-derived static 128/256d | Test stronger-teacher transfer with correct prompts and pooling |

For each, measure dense alone and the same development-calibrated hybrid policy. Record model load/RSS, query batch-one latency, warm documents/s at multiple lengths/batches, total retrieval latency, and total persisted bytes. Pin CPU model, thread count, build, execution backend, corpus, and package hashes. A table lookup is cheap; tokenization, normalization, allocation, and database work prevent assuming “microseconds per document.”

The proposed Tier 1 needs a semantic choice. Recomputing a static vector for exact reranking must use the **same static model**. Encoding candidates with BERT and the query with BERT is a **different semantic reranking stage**, with separate model identity and budgets. BGE bi-encoder rescoring is also distinct from a query-document cross-encoder. Compare these options at candidate depths 20/50/100; use a bounded cache when re-encoding documents. A reranker cannot rescue relevant documents excluded by Tier 0, so candidate recall is a first-class gate.

### Keep BM25 while testing learned sparse weights

A shared token table plus token weights could emit dense and sparse features. It does not automatically reproduce BM25's corpus-frequency and length normalization, nor its complementarity to dense errors. Train and evaluate that sparse head as a separate ablation. Initially make ordinary BM25 generation automatic within CorkScrewDB, preserving an explicit `Entry.Sparse` route.

Version the analyzer and corpus-statistics policy. Historical BM25 with current IDF is not historical replay; continuously changing IDF must not silently alter a supposedly immutable dense embedding. Mine hard negatives from both channels, handle false negatives/multiple relevant documents, and calibrate fusion on development data. RRF is not directly differentiable; fused-score training needs a defined differentiable surrogate or listwise distillation, followed by evaluation of the actual deployed ranking policy.

Train on the actual quantization surface only after establishing a useful unquantized student. Use 128/256d Matryoshka losses, validate normalized prefixes independently, and retain both dense and quantized gates. q5-direct, q5+q8, and q4+q8 remain alternatives until CPU end-to-end measurements select the product profile. Weight quantization and vector quantization are separate experiments.

## Reuse, storage, and upgrades

### Content reuse

[FastCDC](https://www.usenix.org/conference/atc16/technical-sessions/presentation/xia) establishes efficient content-defined chunking for deduplication, not retrieval quality. Compare fixed-token windows, paragraph boundaries, and content-defined boundaries snapped to valid text/token boundaries. Set minimum/target/maximum chunk sizes and specify overlap. Edits can change neighboring chunks before boundaries resynchronize; promise measured reuse, not exactly one re-embedded span per edit.

Use `SpanKey = H(domain, EmbeddingSpaceID, document-role input bytes)` with a length-delimited encoding. Any title, prefix, metadata, or neighboring context that reaches the encoder belongs in the key. Record chunker version and parent span ordering/offsets separately; include chunker configuration in the cache namespace if it changes the effective encoding. Reuse across different offsets is safe only when absolute position is not an encoder input.

The existing rawstore hashes **raw vector bytes**; it is not already a text-addressed span cache. Add explicit span-to-vector mappings, reference accounting, snapshot-aware garbage collection, and tenant boundaries. Repeated spans must retain occurrence/order information. Local spans improve reuse but lose whole-document context; compare parent aggregation quality and evidence recall before choosing them over late chunking.

### Storage tiers

Deterministic reconstruction can reduce redundant vector storage. It does not make history free: text, indexes, metadata, models, manifests, and replay dependencies remain. Search over text-only ancient history requires rebuilding candidates, a separate lexical/coarse index, or an explicitly slow archival mode. Re-embedding every historical item on every query is a different latency class.

Quantization width belongs to a materialization profile. q8→q2 changes ranking, so age tiering must preserve the receipt's original profile or recreate it during replay. Use per-segment code formats and bounded background workers before attempting per-version mixed widths. Measure resident memory as well as disk; cheap cold storage does not imply cheap loaded history.

### Upgrade state machine

Separate immutable source revisions from vector materializations keyed by `(revision ID, EmbeddingSpaceID, CodeFormatID)`. Intern those identities at segment level where possible. Explicit user-supplied vectors without recoverable text need an external reconstruction contract or an explicit “cannot backfill” outcome.

Proposed migration states: `prepared → shadow/backfill → caught-up → validated → active → retired`. Freeze the initial source frontier, backfill bounded batches in deterministic revision order, and consume concurrent writes/tombstones through a durable catch-up log. Checkpoint work for restart, throttle against foreground latency, and publish cutover atomically. A candidate created from a branch needs a compare-and-swap base identity so promotion cannot overwrite a concurrent upgrade.

During mixed coverage, query each embedding space using its own query encoder. Deduplicate source revisions before fusing ranks; do not compare raw cosines across spaces as if calibrated. Equalize candidate budgets and document which revision wins. Preserve old materializations and model bundles until rollback/replay retention expires. Add disk-headroom accounting and crash tests around checkpoints and cutover.

### Bridge adapters and personalization

The existing `runtime/aoqt_residual_lowrank.go` exposes query-only/document-only/symmetric transforms, but fixes dimension at 384. A 256→384 bridge needs a new rectangular mapping and independently bound source/target identities. Orthogonal transformations preserve exact dot products when applied to both sides; that fact does not make two separately trained models semantically compatible. Quantized codes are lossy, so transforming reconstructed old vectors adds another error source.

[Backward-compatible training](https://arxiv.org/abs/2003.11942) is real research, originally demonstrated in visual recognition. Treat transfer to this retrieval workload as a hypothesis. Compare paired-anchor Procrustes/linear bridges, low-rank residuals, backward-compatible training, dual encoders, and full re-embedding. Validate old/new query-document combinations on held-out domains. No bridge restores distinctions the old representation never captured.

Query-side personalization within an existing space is the lower-risk first use of the AOQT machinery. Documents remain fixed; a small query transform and its hash become part of the retrieval plan. Training need not run on the query thread: fit a candidate against a frozen feedback snapshot, correct for biased click exposure where feasible, evaluate protected and held-out queries, then explicitly activate it. Artifact determinism does not require the training process to be bitwise reproducible.

## A stronger scoreboard and delivery sequence

Keep tiny numeric tolerances for deterministic regression checks. They are useful for detecting unintended changes, but a 1e-4 aggregate gain is not automatically a meaningful product improvement—or automatically statistical noise. Use paired per-query uncertainty estimates, practical effect thresholds, fresh held-out tasks, and protections against repeated selection on the same test sets.

[NanoBEIR](https://huggingface.co/blog/static-embeddings) is a quick broader diagnostic, not a substitute for full retrieval evaluation. For agent memory, use evidence-retrieval tests inspired by [LongMemEval](https://github.com/xiaowu0162/LongMemEval) and [LoCoMo](https://github.com/snap-research/locomo), keeping retrieval metrics separate from end-to-end answer correctness and judge behavior. Include contradictory updates, corrections, deleted facts, paraphrases, exact identifiers, time ranges, and abstention. “What changed since t?” requires revision semantics beyond nearest-neighbor similarity.

The following are **proposed acceptance gates**, not existing repository policy or measured results:

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Role/context API, full identities, explicit load errors, federation transport fix | Correct query/document dispatch across live/history/recompute/remote; old collection semantics preserved; mismatched identities rejected; cancellation and concurrent use tested; evaluation and serving agree. |
| 1 | Fixed baseline and static-model bakeoff | Predeclare corpus/splits and CPU budget. Compare hybrid against both BM25 and shipped-default hybrid, plus BGE's quality/cost point. Proposed static success: at least +0.01 absolute hybrid macro versus default hybrid with a positive paired 95% interval, no protected-set loss over 0.01, and at least 3× warm CPU ingest throughput at comparable lengths/thread budgets. If this fails, retain static only for an explicitly justified cost tier. |
| 2 | Canonical static inference, code generation, and flat scoring | Zero byte mismatches on amd64, arm64, and wasm for a versioned corpus; scalar/SIMD parity, ragged/permuted batches, overflow/Unicode/empty inputs, restarts, and supported compiler builds covered. Test actual target execution, not cross-compilation alone. |
| 3 | Receipts, archive export, restore, and deterministic replay | Same ordered revision IDs and canonical scores before/after restart and cross-host restore; missing dependencies fail explicitly. Measure archive size and replay latency. |
| 4 | Span reuse and resumable shadow upgrades | Compare retrieval quality with fixed windows; report re-embedded tokens and CPU-ms per edit. Crash/restart during backfill, concurrent writes/deletes, rollback, and replay of pre-upgrade receipts all pass. No bridge required for correctness. |
| 5 | Candidate branches, query adapters, optional bridges and age tiers | Paired workload evaluation; candidate recall, rank churn, labeled relevance, p95, disk/RSS, and rollback checked. Churn/overlap alone cannot establish improved relevance. |

For phases 1 and 2, measure query latency and cold start independently of ingest throughput, at 32/128/256-token inputs and batch sizes 1/16/64. Log bootstrap sampling method and practical floors before looking at results. For Tier 1, report total query cost including candidate text retrieval and encoding. Repeated benchmark timing is necessary where the existing anchor warns of 15–38% p95 variability.

The first convincing demo should stop at: create memory offline on amd64, restore the source/model bundle on arm64 and in a browser, regenerate identical codes, and reproduce a fixed flat-search receipt. Add edits and history next; then demonstrate a resumable model upgrade and replay an old receipt with its retained old plan. A successful approximate bridge can be an additional quality/cost demonstration without being a prerequisite for the system's correctness.

## Validation performed and limits

- Rehashed both durable default `.mll` files and the selected BGE package; pins and recorded sizes matched individually.
- `go run ./cmd/eos inspect assets/corkscrewdb-default-embedder/corkscrewdb-default-embedder.mll` passed package verification. A temporary read-only Go probe decoded its embedded manifest and enumerated tensor shapes/counts.
- `go test ./runtime -run '^TestPretrainedBERTGoldenFixtureParity$' -count=1 -v` passed; minimum cosine 1.0 and maximum absolute difference `1.1920929e-07`. This committed fixture is a tiny synthetic BERT, not a full production BGE cross-platform certification.
- In CorkScrewDB, `go test . -run '^(TestEosDeterminismGate|TestEmbeddedDefaultEosProviderAssetHashes|TestOpenDefaultsToEosProvider)$' -count=1 -v` passed with no fallback skip. This is one-host evidence using CorkScrewDB's pinned Eos dependency `v0.2.1-0.20260629152717-af61a9313c41`, not the current Eos checkout.
- Read the selected BGE full-set metrics/manifests and historical compact/long-context reports. Quality and throughput numbers were not regenerated. The August C0 run directory was absent here; its checked-in report remains historical evidence.
- Traced provider, federation, recompute, version, and quantizer code. The role/fingerprint defects are source-confirmed; no new two-node runtime reproducer or production BGE text-write benchmark was run.
- No actual arm64/browser run, static-student experiment, bridge training, integer-runtime implementation, or online-migration prototype was performed. These remain explicit proposed work.
