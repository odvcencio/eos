# Qwen4 evidence tuning and serving

Use this adapter for a **six-field evidence audit**. A project has two valid
chains of records. One serves real operations and one is used for practice.
The question determines which to follow. For each of three hops the server
must return a reference and its corresponding value. All six strings must
match for an answer to pass. The opposing question about the same project
must also pass to earn credit for the pair.

EOS keeps Qwen4 frozen. The version 2 semantic head indexes typed spans
inside the supplied archive. It combines decoder states, span types and
links to the question or a previously generated value. An optional
projection adjusts the first choice only when both record markers are
linked to the question. It uses the frozen embedding and vocabulary tables
plus a bidirectional RNN that tags requested and excluded phrases. The
server receives a complete user message and the JSON schema. It has no
access to the evaluation keys.

The prompts are synthetic and use one-line records, two known record
markers and a fixed schema. These results describe that task. They do
not measure a change in general chat ability, unaided free-form reasoning
or backbone weights.

## Launch

Prepare the [offline TQ3 cache](qwen4-serving.md) for base revision
`c06f0c19d9411aba77f8d5948f69ae825c7161cb`. The L4 tests used
`M31-Labs/Qwen4-35B-A3B-Eos-TQ3` revision
`422bc6aab37c5a31b99763abd3e53994d31dd645`.
Set `EOS_QWEN4_CACHE` to the parent of the base revision directory.
Model weights are separate from the executable and adapter.

The Linux bundle includes `serve.sh` and `adapter.json`. Use
`./serve.sh --dry-run` to inspect its command. For a source build set
`adapter` to the full adapter path and put the matching EOS binary on PATH.

```bash
export EOS_QWEN4_GRAPH_FORK=1 EOS_QWEN4_STAGE_UVA_DOWN=1 GOMAXPROCS=6
export EOS_QWEN4_STAGE_UVA_TURNS=1 EOS_QWEN4_SM89_PACKED_B=1
export EOS_QWEN4_SM89_BOUNDS=1 EOS_QWEN4_SM89_GQA8=1
export EOS_QWEN4_SM89_ROWS128=1 EOS_QWEN4_SM89_WARP4=1
export EOS_QWEN4_SM89_SHARED_FORK=0
export EOS_QWEN4_ARCHIVE_CUT=1 EOS_QWEN4_DEVICE_TURNS=1
export EOS_QWEN4_SEMANTIC_BLOCK=16 EOS_QWEN4_SEMANTIC_DRAFT=1
export EOS_QWEN4_SEMANTIC_ANSWER=1 EOS_QWEN4_SEMANTIC_JOINT=1
common=(serve --listen 127.0.0.1:8080 --qwen4-cache "$EOS_QWEN4_CACHE"
  --qwen4-expert-format tq3 --qwen4-expert-storage gpu
  --qwen4-tq3-norm-bytes 1 --qwen4-profile resident
  --qwen4-prefill-block 1024 --qwen4-prefill-expert-tile 40
  --qwen4-expert-uva-banks 30 --qwen4-fp16-state all
  --qwen4-kv-format q4 --qwen4-shared-format bf16 --max-length 524288
  --qwen4-prefix-cache-mib 3584 --qwen4-continuation-cache
  --qwen4-shared-prefix --qwen4-max-batch 1)
eos "${common[@]}" --qwen4-semantic-adapter "$adapter"
```

Use greedy non-streaming requests without DFlash or MTP. In the final
user message put the archive, a blank line, then the question. The
qualifier goes in its last sentence. See `payload` in
`scripts/eval_qwen4_semantic.py` for the strict schema. Keep the archive
byte-identical across clients and use one dedicated server per archive.
Two clients interleave on one resident decoder. A different prefix
during an active turn can return a busy error.

On the 24 GB L4 the model also fit with both
`--qwen4-expert-uva-banks 0` and `--qwen4-expert-uva-layers 0`.
The bundle selects both flags with `EOS_UVA_BANKS=0`. Keep the
30-bank setting when comparing runs. Check VRAM headroom before
switching to full residency.

## Optional acceleration

| Environment variable | Effect when enabled |
| --- | --- |
| `EOS_QWEN4_ARCHIVE_CUT=1` | Cache tokenization at the archive boundary and share an indexer-aligned prefix. |
| `EOS_QWEN4_DEVICE_TURNS=1` | Keep eligible decoder checkpoints on the GPU with a host fallback when memory is tight. |
| `EOS_QWEN4_SEMANTIC_BLOCK=16` | Evaluate short stretches of forced grammar or copy tokens together. Valid sizes are 2 through 32. |
| `EOS_QWEN4_SEMANTIC_DRAFT=1` | Use trained centroid states to propose later fields for causal verification. |
| `EOS_QWEN4_SEMANTIC_ANSWER=1` | Include the first field when the adapter supplies its centroid. Requires the draft path. |
| `EOS_QWEN4_SEMANTIC_JOINT=1` | For eligible warm requests, process the uncached prompt suffix and the answer through its last field opener together. Requires both preceding options. |
| `EOS_QWEN4_STAGE_UVA_TURNS=1` | Overlap copies of pinned down-projection weights with GPU work for 96–255 tokens. Requires UVA staging, graph support and DFlash off. |
| `EOS_QWEN4_SM89_PACKED_B=1` | On Ada, use the packed TQ3 tensor-core projection for eligible full 1,024-token blocks. |
| `EOS_QWEN4_SM89_BOUNDS=1` | On Ada, use conservative score intervals to reduce the number of exact dot products needed for top-k. Requires the SM80 module and at least 16,384 index keys. |
| `EOS_QWEN4_SM89_GQA8=1` | On Ada, specialize grouped Q4 attention for eight query heads per KV head and the supported cache layout. |
| `EOS_QWEN4_SM89_ROWS128=1` | On Ada with the SM80 module, use 128-row tiles for wide Q4 projections with at least 1,024 tokens, 4,096 rows and exactly 2,048 columns. |
| `EOS_QWEN4_SM89_WARP4=1` | On Ada with the SM80 module, use the fused four-stream residual kernel for full 1,024-token blocks at width 2,048 and rank 256. |
| `EOS_QWEN4_SM89_SHARED_FORK=1` | On Ada, allow shared-expert work to run on a separate stream for full blocks. |

Proposals use the trained copy head. Acceptance requires the same token
IDs and field boundaries when the head is run again on the actual
causal states. EOS replays the grammar before committing. A mismatch
returns to the normal path. Joint mode requires a reusable root, a plan
of at most 384 input tokens and a head without an auxiliary context
projection. The semantic flags are opt-in in the binary. The example
launcher enables them. The SM89 switches leave the existing Blackwell
selection unchanged.

For a control set `EOS_QWEN4_SEMANTIC_DRAFT=0`,
`EOS_QWEN4_SEMANTIC_ANSWER=0` and `EOS_QWEN4_SEMANTIC_JOINT=0`.
Set `EOS_QWEN4_SEMANTIC_BLOCK=0` as well for scalar decoding. Quantized
arithmetic can round differently as block shapes change. Confirm
output agreement on your workload.

## Measure the change

The first experiment holds the routing weights fixed across the same
200 unique questions on a Colab NVIDIA L4 with 30 UVA banks. Each
request includes 505,512 to 505,540 prompt tokens. The prefix cache
reuses 505,436 after the first request. Timings are seconds to **complete
HTTP response**. Cold starts with an empty prefix on a loaded server.
Warm statistics use the last 198 requests, two clients and batch size one.
Each row represents one run. These timings exclude server startup.

| Mode | Cold | Warm median | Warm p95 | Exact | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block control | 398.36 | 1.650 | 1.727 | 164/200 | 70/100 |
| Verify later fields | 397.57 | 1.256 | 1.326 | 164/200 | 70/100 |
| Verify all fields | 397.16 | 1.121 | 1.196 | 164/200 | 70/100 |
| Combine suffix and answer | 397.44 | 0.847 | 1.057 | 164/200 | 70/100 |

All 200 response strings matched across these modes. Of the 199 warm
requests, 193 accepted the combined pass, one rejected it and five
took other paths. The backend counts all physical speculative blocks in
`resident_joint_blocks`. Only committed prompt rows contribute to the
logical prefill total. A rejected block still counts as GPU work.

### Transfer to new archives

The baseline uses the original question classifier. The tuned head
uses the new lexical projection and recurrent tagger. Each split has
100 projects, two questions per project and a different archive. The
last column gives the 95% paired bootstrap interval for the change in
exact answers, in percentage points. Sampling whole projects keeps
the two questions together. It does not capture uncertainty about
entirely new archives or tasks.

| Split | Exact out of 200 | Both out of 100 | Fixed | Lost | Interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generalization | 164 → 194 | 70 → 94 | 31 | 1 | +9.5 to +21 |
| Unseen instruction orders | 137 → 169 | 44 → 70 | 37 | 5 | +10 to +22 |
| Distant domains | 174 → 197 | 78 → 97 | 24 | 1 | +6.5 to +17 |
| Consequences | 165 → 178 | 66 → 79 | 21 | 8 | +1 to +12 |

The second split remains the weakest. It uses ten new contrast
patterns repeatedly. In the tuned run, 84 of 100 direct requests and
85 of 100 contrasts passed. The first choice accounted for all 31
misses. The distant split uses 50 different contrast patterns and
different domains. It passed 98 direct requests and 99 contrasts.

The fourth archive was frozen after fitting `full4`. The questions
describe what happens when a record is used. Each prompt contains
507,045 to 507,074 tokens. The head answered 83 direct requests and
95 contrasts correctly. On 20 projects the two answers were identical
despite the opposing questions. The four splits together scored
640/800 before tuning and 738/800 after tuning. Only two individual
splits reached 95%. The four archives do not represent a random sample
of tasks.

### Replaying six archives after training

The next two adapters trained on pairs of questions. The second one,
`balanced`, also retrained the tagger. Each cell gives exact six-field
answers out of 200, then projects where **both** questions passed out
of 100. Scores come from complete HTTP responses on the Colab L4.
The two questions for each project share a prefix and require different
answers. We checked the raw request, prompt and answer data offline.

| Archive | `full4` | `pairchecked` | `balanced` |
| --- | ---: | ---: | ---: |
| Generalization | 194 / 94 | 196 / 96 | 197 / 97 |
| Unseen instruction orders | 169 / 70 | 168 / 69 | 178 / 78 |
| Distant domains | 197 / 97 | 197 / 97 | 198 / 98 |
| Consequences | 178 / 79 | 180 / 80 | 192 / 92 |
| Access | 179 / 80 | 183 / 84 | 190 / 90 |
| Handoff | 147 / 52 | 155 / 58 | 161 / 62 |
| Total | 1,064 / 472 | 1,079 / 484 | 1,116 / 517 |

From `pairchecked` to `balanced`, 46 previously wrong answers became
correct and nine changed in the other direction. Both ran on the same
binary with 30 UVA banks and DFlash off. The increase was 3.08 percentage
points, with a 95% interval of 1.83 to 4.33 points from resampling projects
within each archive. These are retained tests. Earlier results had helped
identify where the model struggled. The first four alone reached 765/800
(95.6%), while adding access and handoff reduced the average to 93.0%.

### A fresh dispatch archive

We froze `balanced` before creating this seventh archive. It used new
entities, 100 direct requests and 100 contrast requests drawn from 50
new templates. The requested option came first in 25 templates.
Each request contained 506,718 to 506,750 tokens. The two servers
used the same executable and options.

| Adapter | Exact out of 200 | Both out of 100 | Repeated one answer for both questions |
| --- | ---: | ---: | ---: |
| `full4` | 156 | 60 | 36 |
| `balanced` | 174 | 75 | 24 |

The new adapter fixed 21 answers and lost three, an increase of nine
percentage points with a 95% project bootstrap interval of 4.5 to
13.5 points. On all seven archives combined the counts were 1,220
and 1,290 out of 1,400. Only dispatch was fresh for this comparison.

### Serving the tuned classifier

These measurements use the generalization archive above and the
same trained adapter. The first row disables drafting. The second
evaluates a proposed continuation together with the prompt suffix.
The third also enables the Ada packed projection and small-turn
UVA staging. All three returned the same 200 answer strings, including
the same six mistakes.

| Run in training bundle | Cold response (s) | Warm median (s) | Warm p95 (s) |
| --- | ---: | ---: | ---: |
| `finalcontrol` | 397.76 | 1.610 | 1.673 |
| `jointfinal` | 398.20 | 0.850 | 0.890 |
| `adacombo` | 384.83 | 0.694 | 0.718 |
| `adafork` | 419.55 | 0.696 | 0.725 |
| `adacombogpu` (0 UVA banks) | 379.06 | 0.462 | 0.493 |
| `sparse30` | 312.79 | 0.687 | 0.715 |
| `sparsegpu` (0 UVA banks) | 307.05 | 0.439 | 0.473 |
| `proj30` (projection experiment) | 302.66 | 0.687 | 0.710 |
| `projected30` (integrated projection) | 302.92 | 0.688 | 0.707 |
| `projectedgpu` (0 UVA banks) | 297.28 | 0.439 | 0.470 |

The integrated projections reduced the cold response by 9.86 seconds
with 30 banks and by 9.77 seconds with all experts on the GPU. In
both placements, all 200 responses matched the respective sparse
build in every field except elapsed time. Switching from 30 banks to
zero on the integrated build also preserved every response. With 30
banks the cold response fell 23.8% and the two-client warm median fell
57.3% from `finalcontrol` to `projected30`. These numbers use the
`full4` readout to separate the runtime changes from later training.

`adafork` enables shared-expert overlap on a separate stream. It
kept all 200 answers but slowed prefill, so the launcher leaves it off.
`adacombogpu` stores all expert weights on the L4. It reproduced the
200 outputs and reduced warm latency. It needs more device memory.

The uninstrumented `sparse30` run enabled bounded index selection and
the grouped Q4 attention kernel together on SM89. It saved 72.04 seconds
on the first request compared with `adacombo`. All 200 responses and
cache counts matched. The first request used 505,523 tokens with no
cache hit. Each subsequent request reused 505,436 tokens. The first
warm request took 0.365 seconds with one client. The last 198 requests
used two clients. All timings include generation of the full response.
Each row represents a single server run.

With enough VRAM, `EOS_UVA_BANKS=0` kept every expert on the L4.
The first warm response took 0.232 seconds. Across the 198 two-client
requests the median fell 36% compared with `sparse30`. The workspace
counter fell from 146,999,328 to 44,238,880 bytes because the server
could omit its staging buffer. Total VRAM use still grows when the
expert weights move to the GPU. All non-timing fields in all 200
responses matched the 30-bank run. The L4 has more memory than a
16 GiB card. Retain 30 banks on the smaller card.

The first two combined runs accepted 197 of 198 proposals. The continuation
block count fell from 1,200 to six. With small-turn staging enabled,
EOS staged 20,730 down-projection banks, up from 14,790. This includes
30 banks per combined block. It reused the same one-bank allocation
as prefill. Reported prefill workspace stayed at 146,999,328 bytes.
These counts describe copies issued by the backend. They do not measure
total PCIe traffic.

### Where prefill spends GPU time

The diagnostic build sampled a full block starting at token 470,016
and the first combined turn at token 505,436. Both ran on the L4 with
30 UVA banks. The run reproduced all 200 responses from `adacombo`.
The table sums CUDA event durations in milliseconds. Transfers on a
separate stream overlap computation, so adding the columns would
overstate elapsed time.

| Block | Tokens | Staged copies | Index scoring | Q4 attention | Wide Q4 projection |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary prefill | 1,024 | 249.87 | 214.15 | 188.07 | 95.99 |
| Combined turn | 152 | 249.84 | 26.27 | 21.08 | 29.08 |

Each sampled block staged 3,082,813,440 bytes across 30 copies. The
combined turn spent another 50.01 ms in the TQ3 expert matrix-vector kernel.
See `ada-events.json` in the training bundle for the per-kernel counts.

### Sparse index and attention checks

The SM89 paths reuse kernels already in EOS. On the same L4, synthetic
1,024-query replays at 470,016 prior tokens took a median of 24.70 ms
for score and top-k selection and 11.17 ms with bounded scoring. The
Q4 comparison went from 21.90 to 13.18 ms. These five alternating
pairs include synchronization and result downloads.

The `proofsparse` diagnostic then compared the two implementations on
the same live tensors at 64,512, 262,144 and 470,016 prior tokens. All
ten attention layers matched at each offset. The comparisons covered
15,728,640 selected block IDs, 125,829,120 FP32 attention words and
983,040 metadata words, bit for bit. All 200 responses matched
`adacombo`. The extra comparison work makes this run unsuitable for
measuring the released server's latency.

CUDA events for the next ordinary block at 471,040 showed 111.28 ms
for the entire bounded selection path and 85.13 ms for Q4 attention.
At 470,016 the earlier profile showed 260.08 ms for scoring plus top-k
and 188.07 ms for attention. These adjacent blocks have different
inputs. Use the live replay above for equality checks.

### Streaming a single long request

This test sends a separate 496,832-token needle prompt to a new EOS
process on an L4. A short warmup initializes the model. The measured
request reuses zero tokens. Timings start when the client submits the
request and end on the first nonempty reasoning or content delta.
The 30-bank TQ3 model, `full4` head, Q4 cache and generation settings
are fixed across runs. Both DFlash and MTP are off.

| Run | Changes from the preceding run | First token (s) |
| --- | --- | ---: |
| `niahcontrol` | Starting configuration | 387.02 |
| `niahcombo` | Packed projections and UVA staging for short turns | 375.08 |
| `niahsparse` | Bounded sparse scores and grouped Q4 attention | 303.97 |
| `niahprojected` | Wide projection and residual updates | 294.34 |
| `niahprojected2` | Repeat with a fresh EOS process | 294.10 |

Each run returned the needle in the final answer. All runs generated
the same reasoning, answer and number of tokens. Both projection
runs took about 24% less time to first token than `niahcontrol`.
These single-request measurements exclude model loading. They have a different prompt and
endpoint from the six-field response times above.

The Linux client records raw and rate-corrected monotonic readings
alongside UTC. A five-second sample before each long request fixes the
conversion rate. A second sample can invalidate the run if the rates
differ by more than 20 ppm. The three elapsed times must agree within
25 ms at the first token and at the end of the request. The original
uncalibrated trial failed the timing check and is excluded.

### Two private continuations

The two-client test keeps the same cold prompt. It increases the reply
limit from 200 to 768 tokens so that the initial answer can finish.
The first attempt reached the shorter limit and failed before either
client started. On the rebuilt projection server the answer stopped
naturally after 238 tokens. Cold TTFT was 293.92 seconds.

Both clients then sent the common history with a different ticket
number and asked for their ticket and the key. Each request reused
496,640 of 497,114 prompt tokens. The prefill counter advanced by
948 tokens across the two requests. The first tokens arrived after
1.530 and 0.729 seconds. The streams overlapped for 4.335 seconds.
One decoder served both streams, and the GPU monitor recorded a peak
of 14,446 MiB. Serial replays took 0.658 and 0.662 seconds to first
token. All four answers stopped normally and contained the correct
key and only their own ticket. Responses for each ticket matched the
serial replay in text, reasoning, prompt length and generated length.

Because the common history contains the first answer, this test
measures prefix reuse and isolation. Count only the original cold
question as an independent retrieval.

### Projection checks

On the L4, five alternating trials on 1,024-token inputs gave median
times of 380.47 and 369.64 microseconds for the old and new wide Q4
projections with 4,096 rows. At 8,192 rows the medians were 862.00
and 783.79 microseconds. The four-stream residual kernel went from
365.78 to 150.13 microseconds. All compared words matched bitwise.
The two options are separate so either can be disabled for comparison.

## How the readout was trained

The starting point is the six-field copy head in `previous/adapter.json`.
An archive-derived trace checks which alternative actually leads to each
answer. The first stage fits two ridge projections on paired uses of the
same record type. It averages them using the frozen 2,048-dimensional
input embeddings and 2,048-dimensional vocabulary rows. The two phrase
collections overlap. Word features come from the final sentence.

Three bidirectional recurrent taggers learn to distinguish the requested
phrase, the rejected alternative and background words. The training mix
includes 752 sentence templates. The validation mix has 60 separate
templates. The selected two taggers fit in a single width-24 network
with block-diagonal recurrent weights. On contrasts it weights each
word by the difference in probability of being requested or excluded.
When there is too little evidence of exclusion it uses a whole-sentence
projection with a learned bias.

A second fit estimates a lexical direction from 1,830 paired descriptors.
It penalizes variation common to both alternatives and blends with the
original projection before the nonlinearity. A separate sweep calibrates
the minimum mass and peak probability for enabling the recurrent tags.
The selected thresholds are 0.025 and 0.4. The first 96 verified training
sequences also supply a centroid per field for drafting. The 32 remaining
sequences are used for validation.

The release fit was repeated from the starting adapter, training inputs
and supplied teacher traces on a Colab CPU with only `train.json` in the
manifest directory. It reproduced the same adapter bytes. In the training
bundle, use `bash fit-final.sh reproduction` and compare the resulting
`reproduction/final/adapter.json` with `reference/full4/adapter.json`.

### Whole-question training

A second pass fits the two lexical directions after applying the
frozen word tagger. Each of the 2,790 descriptor pairs gives one pair
of direct questions and eight pairs of opposed instructions. Four
instructions put the desired phrase first, and four put it last.
Half of the contrasts combine unrelated topics. Reversing the binding
must reverse the answer. There are 50,220 training questions.

A sparse matrix stores the signed weight of each word after tagging.
Multiplying it by the frozen token rows and the two learned directions
reconstructs the pre-tanh logit. The loss combines binary classification
with a term for which member of each pair should score higher. The
optimizer penalizes drift from the prior weights. A robust variant
gives less weight to pairs where the tagger and lexical evidence
strongly disagree with the target.

Selection considers four fits and five blends per fit. A candidate must
preserve correct and fully correct pair counts separately on each of
seven validation groups, add at least five to each total, and pass at
an adjacent blend as well. The robust fit passed at full strength with
7,898 correct and 3,818 fully correct pairs, up from 7,856 and 3,779.
These are validation counts. The cases share templates and descriptors.
The new directions occupy the same space and require the same operations
as the old ones. Independent CPU fits locally and on Colab produced the
same adapter and metrics byte for byte.

### Additional training on consequences

An independent labeling pass with the same generator confirmed 766
additional training pairs and 192 validation pairs in separate domains.
These labels describe the effect of an action, such as issuing real
tickets versus previewing an order. They are synthetic labels. Each
description appears in multiple questions.

The second curriculum has 64,008 questions. The nine validation groups
have 10,500 questions and 5,250 paired comparisons. A sweep of 352
combinations of the penalty for changing prior predictions and the
blend with the existing directions failed to find a stable region
that preserved all groups. Independent local and Colab CPU runs
reproduced the same metrics and retained the paired readout.

Another trial learned to adjust the recurrent tagger using the final
choice and its opposing question. Its highest overall score rose from
9,984 to 10,030 on validation, but it lost 25 answers in the original
contrast group and 18 on contrasts with implicit descriptions. The
selector rejected that update.

### Refit the tagger and the word scores together

The next pass mixed short and long questions during training. Each
example teaches the tagger which phrase to use and which to ignore.
With the old word scores, this raised validation accuracy to 10,047
out of 10,500. It also lost 11 direct questions about consequences.
The selection rule kept the previous adapter.

Freezing this tagger and fitting new word scores recovered that loss.
With the original bias, the most accurate trial scored 10,175 but
lost one of the 16 protected questions. The next experiment tested
17 offsets to the bias for each of 60 candidate weight settings.
Each choice had to improve by at least five answers and five fully
correct pairs, preserve both counts in all nine groups, and meet those
criteria at the other three corners of an adjacent two-by-two grid.
The selected weight blend was 0.75 with a bias offset of 0.375.

This fit scored **10,152/10,500** on validation, up from 9,984.
Both answers passed for **4,946/5,250** pairs, up from 4,758.
The tagger retains its original width and the two learned directions
keep the same dimensions. The parameter count and serving operations
are unchanged. These validation groups informed selection, so the
separate archive evaluations are the better test of transfer.

An independent CPU run on Colab repeated both steps from the
whole-question adapter. Its input directory contained no evaluation
archives. Both intermediate adapters, the balanced adapter and both
metric files matched byte for byte. The SHA-256 of the balanced adapter
is `f0a6051d9fa714be5c07b2e32a6938789e44a4c0317726932ef1c27938186e6d`.

### Separate word scores for direct requests and contrasts

The recurrent tagger can give two uses of the same word different
roles. A new adapter can also give that word different weights in
the two branches. When the tagger finds an excluded alternative, EOS
uses `intent.scope.embedding` and `intent.scope.unembedding` for its
signed word scores. Otherwise it uses the original fields under
`intent`. Both new arrays must be present together, each with 2,048
finite values. Older adapters omit both and retain their original
behavior. Loading the new arrays adds 16 KiB of float32 coefficients.
The additional dot products use the same token rows already in memory.

The second curriculum adds 640 training pairs and 160 validation pairs
about actual actions and classroom exercises. The combined dataset has
75,528 training questions and 12,420 validation questions. The validation
totals below use the same eleven groups at every step.

| Adapter | Exact answers | Both questions correct |
| --- | ---: | ---: |
| `balanced` | 11,885 | 5,730 |
| `directspecialist` | 11,907 | 5,752 |
| `contrastfit` | 11,921 | 5,765 |

The first update changed only the fallback weights. The second used
67,290 training questions in pairs where the tagger activated on both
members. It kept the fallback fixed and protected 1,024 old training
decisions near the threshold. Both updates preserved the number of
correct answers and complete pairs separately in every validation
group. See the training bundle for selection rules and reproduction
commands.

A separate CPU run on Colab reproduced the two new adapters and their
metrics byte for byte, starting from `balanced`. The final adapter SHA-256
was `6636bbe931bca45bc686d8287eaebefed697db5c8074934a71d13de96f4b2007`.
Changing the activation thresholds alone did not help. None of 399
combinations met the validation criteria for replacing the original
minimum mass of 0.025 and peak of 0.4.

## Experiments that stayed out of the serving path

* Three fixed readout cues were tried on 1,280 long-context prompts.
  Restoring the decoder checkpoint preserved all original prompt and
  first-field state vectors bit for bit. The best isolated cue scored
  275/320 on validation. The lexical and recurrent classifier scored
  314/320 on the same rows. The validation procedure selected zero
  weight for the cues.
* A two-span constraint and a sweep of recurrent mixtures failed their
  validation gates. The runtime does no dynamic programming for spans.
* Two width-24 taggers trained from scratch on 1,230 and 2,790 pairs
  failed the transfer check. A challenger had to preserve correct answers
  and fully correct pairs separately on seven validation groups, and
  improve both totals by at least five.
* Continuing the tagger on 498 more instruction templates improved
  some clause orders at the expense of others. Combining tagger
  predictions and distilling them back to width 24 also left
  regressions on individual validation groups. These trials stayed
  out of the release.
* Reweighting difficult pairs improved validation slightly. Scoring the
  question classifier alone showed mixed transfer. The separate
  `reference/full5` checkpoint and its diagnostics remain in the
  training bundle. Classifier-only projections omit the decoder and copy
  head and cannot establish end-to-end accuracy.
* With a single set of word scores for both branches in the classroom
  curriculum, the best total rose from
  11,885 to 11,989 of 12,420 after another round of training on roles
  and word scores. That trial lost 27 answers in the original contrast
  group. None of the 1,020 settings in that round retained both
  counts on all eleven validation groups.

## Reproduce a comparison

Use the training bundle as the current directory and set `PYTHONPATH`
as below. Restart the server to reset the prefix between runs. Use
different output directories. The client regenerates the full archives
from frozen manifests, checks the hashes and scores all six fields.

```bash
export PYTHONPATH="$PWD/scripts"
python3 scripts/eval_qwen4_semantic.py --url http://127.0.0.1:8080 \
  --manifest data/generalization.json --output results-tuned
python3 scripts/eval_qwen4_intent.py --manifest data/generalization.json \
  --baseline results-control --tuned results-tuned
python3 verify-runs.py index.json
```

The last command rescores the saved benchmark runs offline. Paired
comparisons bootstrap by project, keeping the two requests together.
Report the separate manifest scores. Repeated phrasings on different
projects provide less evidence about new wording than unique requests.
