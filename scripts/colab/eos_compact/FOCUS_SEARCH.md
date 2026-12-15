# EOS Omni 563k · Focus search

Use **Focus** for general English search. The data-only model is 554,847 bytes, including the tokenizer. It produces one 512-dimensional embedding per input. Use one encoder per index. The optional hybrid index uses the same encoder for queries and documents. It requires no language model, specialist selector or external service.

## Try the Linux kit

Choose the kit for your CPU and extract the ZIP. Run these commands from the extracted directory.

```sh
sha256sum --strict -c SHA256SUMS
model=omni-563k-focus.omni
./eos-omni --model "$model" 'how do solar cells work'
printf '%s\n' 'cats chase dogs' 'dogs chase cats' 'solar panels make electricity' | \
  ./eos-omni --model "$model" --write-index demo.h3 --hybrid
./eos-omni --model "$model" --search-index demo.h3 --top 2 'solar power'
```

The first command after setting the model prints a vector. Search returns JSON hits with zero-based row numbers and scores. Row 2 is the solar panel example. Keep a separate mapping from row numbers to documents. Feed one text per line to reuse the loaded model. With a search file open, the process verifies it once and streams one result per query.

## Choose an encoder

| File suffix | When to try it |
| --- | --- |
| `focus.omni` | Start here for general search. This is the control for the 27-dataset hybrid comparison. |
| `search-2080.omni` | Technical questions and answers. This new 554,849-byte checkpoint improves all 11 forum tasks with full vectors. |
| `refined.omni` | Code and symbol lookup. This encoder plus hybrid had the strongest score on the 457-query EOS Code fixture. |
| `sense.omni` | Short English sentence comparisons where negation changes meaning. |

Search-2080 learned new token weights and pooling coefficients over 2,080 training steps. Its standalone forum score rose from 0.2938 to 0.3060, while the six-task BEIR mean went from 0.3577 to 0.3539. Its PAWS paraphrase AUC also fell from 0.5922 to 0.5612. Treat this as an optional model for technical collections. To switch, replace the model filename and build a fresh index. Check results on queries from the intended application before deploying.

## Choose storage

| Setting at build time | Bytes per row | Search |
| --- | ---: | --- |
| Default | 256 | Four-bit document vectors ranked by cosine |
| `--hybrid` | 256 | Three-bit document vectors plus 32 two-byte word fingerprints, reranking the first 100 matches |

Both formats add a 76-byte header and checksum per file. A million rows occupy 256,000,076 bytes. The CLI scans the index in order on every query. Latency grows with the document count.

- The new reader detects both formats. Existing Q4 files work with the same model. To try hybrid, re-embed your original text into a **new file**. A vector alone does not retain the word fingerprints. Earlier readers reject the new format.
- Hybrid supports 1 to 100 results. It adds up to 0.20 to the cosine, proportional to the salience of query terms whose fingerprints match. Scores can exceed one. Review any cutoff based on cosine before switching. Ties favor earlier rows.
- Each fingerprint represents a whole group of WordPiece tokens. Common words, repeated words, subword segmentation, truncation to 32 distinct fingerprints and hash collisions can all affect matches. Treat index files as sensitive data. Keep raw source text available for rebuilding.

## Measurement notes

Higher nDCG@10 is better. Multi-dataset means give each dataset equal weight. Every arm uses the same queries, corpus and judgments within a dataset. The public Colab simulations use Focus throughout. The hybrid score improved over Q4 on all 27 datasets.

| Panel | Q4 | Q3 only | Q3 plus words |
| --- | ---: | ---: | ---: |
| Six BEIR tasks, 3,727 queries | 0.3579 | 0.3518 | **0.3812** |
| Eight NanoBEIR tasks, 399 queries | 0.5769 | 0.5792 | **0.6130** |
| Technical forums, 12,446 queries | 0.2929 | 0.2920 | **0.3178** |
| Quora, 10,000 queries | 0.8296 | 0.8285 | **0.8342** |
| Touché, 49 queries | 0.2144 | 0.2163 | **0.2411** |

The native Linux x86-64 index with Refined went from 0.8407 to 0.8682 on EOS Code. On a separate 33-query semantic fixture, it went from 0.8525 to 0.8490. For Focus on that smaller fixture, the scores were 0.8603 and 0.8471. The small-set differences were inconclusive.

In a resident single-worker test over 10,000 synthetic documents, median top-five search took 2.82 ms with Q4 and 2.47 ms with hybrid. Median index-build time went from 0.268 s to 0.290 s. These figures include JSON input and output on a shared Linux x86-64 host. ARM64 received correctness checks under emulation.

These are retrieval results for the complete search system. A standalone embedding has no word-match bonus. The public panels have appeared in previous development cycles. Treat the results as regression evidence. Use fresh queries with human relevance judgments for a deployment decision.
