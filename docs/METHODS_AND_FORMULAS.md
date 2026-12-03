# Methods and Formulas

## Dense Retrieval

The current indexed knowledge collection uses `models/gemini-embedding-2`, 3072
dimensions, and cosine distance. Runtime query embeddings use the same model
contract. Runtime retrieval does not rebuild or alter stored vectors.

Google owns vector generation; the project sends text and validates output count
and dimension; Qdrant owns cosine search over stored vectors. Official Gemini
Embedding 2 documentation does not accept `task_type` and recommends embedding
task instructions as text prefixes for text-only retrieval. Build
`7f5511b8dda3979a5552` therefore uses the exact representations
`title: {title} | text: {content}` for documents and
`task: question answering | query: {content}` for queries. Model, dimension,
distance, representation identifier, and represented text all participate in
embedding-cache identity, so legacy raw vectors cannot be mixed into this build.
The representation was selected by a bounded project comparison; provider
documentation does not establish its quality or optimality on this corpus.

## Native BM25

The sparse channel is Qdrant-native BM25 with collection-side IDF and the current
build configuration: `k1=1.2`, `b=0.75`, `avg_len=256`, tokenizer `word`, lowercase
and ASCII folding enabled, language `none`, no stemming, and no stopword list.
ASCII folding was retained because the bounded accented/unaccented comparison
preserved accented evidence visibility and improved unaccented parity; it is not
claimed as a language-independent optimum. Here `avg_len=256` is
a configured provider/index baseline. It is not asserted to be the measured true
average of the current corpus. Neither the BM25 literature nor Qdrant provider
documentation proves these values optimal for Acne Advisor AI.

For term `t`, document `d`, corpus size `N`, document frequency `n(t)`, document
length `|d|`, and average length `avgdl`:

```text
IDF(t) = ln((N - n(t) + 0.5) / (n(t) + 0.5) + 1)
score(t,d) = IDF(t) * tf(t,d) * (k1 + 1)
             / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
```

## Neo4j Graph Channel

When `GRAPH_RAG_ENABLED=true` (default) a third channel runs concurrently with
Dense and BM25 (`src/retrieval/graph_retriever.py`). Query anchors (active
ingredients, brands, drug classes, safety contexts, clinical facets) are
extracted from the question; the Cypher query returns `KnowledgeChunk` nodes that
mirror activated Qdrant chunks (`chunk_id == point_id`). Each chunk's graph score
sums the matched hit weights: direct entity/facet matches use the edge weight
stored at graph build (`MENTIONS_ENTITY` 1.0 when matched in text, 1.25 when in
chunk metadata, +0.15 for products and active ingredients; `HAS_CLINICAL_FACET`
1.05 text / 1.3 metadata); one-hop expansions use fixed weights
`HAS_ACTIVE_INGREDIENT 1.10`, `CONTRAINDICATED_IN 0.88`, class membership `0.72`,
`CLINICAL_INTERACTION 0.65`; a co-mention bonus adds `0.85 x (n-1)` for `n >= 2`
direct anchors, `0.35` for one direct anchor plus an expansion, and `0.55` for two
or more expansions only. Only the resulting order enters RRF.

These weights are `ENGINEERING_POLICY` values without an external source or a
project measurement. The brand-to-ingredient bridge table and the clinical
interaction edges are medical data and carry their sources in
`src/knowledge/lexical_graph.py`; they only steer retrieval and never enter the
prompt as evidence. The channel as a whole is measured by the `dense_bm25_rerank`
vs `full_graphrag` ablation (previous suite at Git tag `eval-archive`); the individual weights are
not separately validated. The channel is fail-open: timeout or Neo4j failure
leaves Dense + BM25 evidence intact.

## Reciprocal Rank Fusion

Channel results are fused only by rank in `src/retrieval/rrf.py`:

```text
RRF(d) = sum_r w_r / (k + rank_r(d))
```

The runtime uses `k=60`, `w_dense=1.0`, `w_bm25=1.0` and `w_graph=0.85`
(`GRAPH_RAG_WEIGHT`). The RRF paper (Cormack et al., 2009) supports rank-based
reciprocal fusion with `k=60` and unweighted channels; it does not establish the
graph down-weight. `0.85` is an `ENGINEERING_POLICY` value under measurement by
the `full_equal_rrf_weights` ablation. Raw channel scores never modify RRF.

## Local Cross-Encoder Reranking

After RRF, the enabled runtime sends the retrieval query and fused candidate text
to a locally available `BAAI/bge-reranker-v2-m3` cross-encoder. When the graph
channel resolves a brand to its active ingredients, those ingredient names are
appended to the rerank query (for example `Epiduo` -> `adapalene, benzoyl
peroxide`), using the curated taxonomy edge `HAS_ACTIVE_INGREDIENT`.

The model score is not a calibrated probability, semantic-sufficiency threshold,
or medical-confidence score. Inference has a finite timeout and uses local files
only. If the model is unavailable, times out, or fails inference, the service
preserves the deterministic pre-reranker order and skips every post-rerank step
below.

### Post-rerank steps

These steps run only after a successful rerank. Their constants have no external
source and no project measurement yet; they are classified `ENGINEERING_POLICY`
and each has a leave-one-out ablation config in the previous suite (Git tag `eval-archive`).

| Step | Rule | Ablation config |
| --- | --- | --- |
| Table continuation (`NEXT_CHUNK`) | if the top score >= 0.35, up to 3 adjacent table chunks of the top-3 table candidates are reranked and kept when score >= max(0.28, 0.40 x top score) | `full_no_neighbor_expansion` |
| Graph-anchor coverage order | keeps rank 1, then greedily prefers candidates with score >= max(0.18, 0.22 x top) by `score + 0.22 x new-anchor coverage + up to 0.05 graph bonus` | `full_no_anchor_coverage` |
| Tail pruning | when the top score >= 0.18, drops candidates below max(0.18, 0.22 x top), keeping at least 2 | `full_no_rerank_pruning` |

Tail pruning uses the reranker score as a relevance threshold, which the model
card does not calibrate. `RETRIEVAL_RERANK_MIN_SCORE` and
`RETRIEVAL_RERANK_RELATIVE_RATIO` override its two thresholds and are part of the
pipeline fingerprint.

## Context and Evidence Contracts

`src/retrieval/context_packer.py` preserves its input order after reranking (or
the deterministic fallback order), deduplicates only by stable item identity,
retains provenance, and enforces finite item/character budgets. The runtime
defaults are 9 packed items and 10000 characters from an initial candidate pool
of 16. The bounded packing study selected 9 items / 7000 characters; the later
increase to 10000 characters has no recorded measurement and is under test by the
`full_context_7000` ablation. These are resource policies, not relevance
thresholds.
Evidence is marked usable only when at least one packed item has both
text and a source identifier. This is a deterministic presence/provenance check,
not a semantic sufficiency or entailment claim. The exact bounded
`PackedContext.context_text` is the evidence sent to generation; full candidate
text cannot bypass the configured character limit.

### Diagnostic Evidence Scope

The read-only answer-quality diagnostic distinguishes evidence presence from
semantic or clinical truth. A historical mask-use question is retained as a
source-scope review because the approved AAD source describes analogous acne
mechanica from sports equipment or clothing, friction, heat, and sweat, but does
not directly mention masks or face coverings. Its absence from retrieval is
therefore not a retrieval-quality failure or a knowledge-gap claim. Diagnostic
channel and packing traces can localize a candidate's rank, character cost, and
drop reason; they do not add another ranking stage, entailment check, or medical
verdict.

Each Dense and BM25 channel is independently bounded by
`RETRIEVAL_TIMEOUT_SECONDS` and the graph channel by `GRAPH_RAG_TIMEOUT_SECONDS`;
the agent remains bounded to two retrieval
executions. These are engineering safety/latency policies. A timed-out channel
does not discard evidence already returned by the other channel. Failure to
obtain provenance-complete evidence results in explicit abstention. One failed
Dense or BM25 channel is reported as `degraded_dense` or `degraded_bm25`;
ranking policy and RRF weights remain unchanged.

## Bounded Agent Decision

`src/agent/action_decision.py` asks the configured generation model for one
strict `AgentDecision` JSON object. The action space is `retrieve`, `retry`,
`generate`, or `abstain`; the object may also carry a bounded retrieval query
and a reason code, but no medical answer or free-form chain of thought. This is
an implemented agent method related to ReAct, Active RAG, and Adaptive-RAG, not
a reproduction of any one paper.

Python enforces the transition contract and `MAX_RETRIEVAL_ATTEMPTS = 2`.
Schema-invalid output, a model-selected impossible transition, a repeated
non-recoverable query, or an exhausted attempt budget becomes abstention. The
model owns semantic action choice; deterministic code owns finite execution and
fail-closed behavior. This is an engineering policy: `retrieve` means the first
evidence acquisition, `retry` means the later acquisition, and the retrieval
tool can execute no more than two times. The model cannot bypass the budget by
selecting `retrieve` after the first execution.

When the first attempt leaves a specific evidence gap, the Agent may make one
purposeful retry. Candidates from the prior attempt are always retained, merged
with any newly acquired candidates, stable-deduplicated, reranked, and repacked.
If new acquisition fails, the retained candidates can still be reranked and
repacked. Provider errors do not cause an unbounded or semantically blind retry.
On the retry attempt, the same targeted evidence-gap query is used for acquisition
and for reranking the full retained-plus-acquired candidate union. This is a
project empirical decision:
fixed-input study commit `b6e1fd6` improved packed reviewed evidence from 0/6 to
1/6 without a per-case regression on the reviewed labels. It is not claimed as
a universally optimal reranking method.

## Exact Cache Identity

`src/cache/exact_cache.py` normalizes a question by Unicode-aware case folding,
replacing `?!.,:;` with spaces, collapsing whitespace, and then requiring an
exact normalized match. The SHA-256 cache-key payload is:

```text
cache_schema_version | answer_cache_version | pipeline_fingerprint
| normalized_question | provider | model
```

This is an engineering cache policy. It does not compute embedding similarity
and makes no semantic-equivalence claim. SHA-256 follows NIST FIPS 180-4, but
that standard does not validate the chosen fields or normalization policy.

The pipeline fingerprint uses the first 24 hexadecimal characters of SHA-256
over a canonical, secret-free JSON manifest. It is a deterministic cache/version
partition, not an authentication signature. EntityCard Qdrant point IDs use
UUIDv5 from RFC 9562 with `uuid.NAMESPACE_URL` and the canonical project entity
identity. The standard defines deterministic UUID construction, not the
project's canonical-name semantics or provenance quality.

## Runtime Resilience

Provider retries use bounded exponential delay with positive jitter:

```text
base(i)  = base_delay * 2^(max(0, i - 1))
capped   = min(base(i), max_delay)
delay(i) = min(capped + U(0, capped * jitter_ratio), max_delay)
```

The default is one retry, a 1-second base, a 4-second cap, and a 0.1 jitter
ratio, always constrained by the request deadline. HTTP 429/500/502/503/504,
timeouts, and transport failures are transient; HTTP 400/401/403/404/422 and
validation/configuration failures are permanent. These classifications are an
engineering resilience policy, not a medical or research result.

All stages share one finite deadline. For configured stage timeout `T` and
remaining request budget `R`, the effective timeout is:

```text
effective_timeout = min(T, R)
```

Retry and provider fallback consume the same remaining budget. AWS engineering
guidance supports finite timeout, retry, exponential backoff, and jitter as a
pattern; it does not prescribe this project's exact retry count or timing values.

In the normal runtime, the Agent decision model sees every item from the
generator's bounded `PackedContext`, with full chunk text and evidence IDs.
The shared packing limits default to 9 items and 10000 rendered characters.
The compatibility path used when no packed context exists exposes at most the
first 8 contexts; it does not apply a 1200-character excerpt limit. These are
engineering visibility boundaries, not evidence-sufficiency guarantees.

When Ollama reports truncated generation, the client performs at most one compact
retry with an instruction capped at 160 words. This engineering policy can change
output length, latency, provider-call count, completeness, and style; it is not
claimed optimal.

## Safety and Verification

The abstention transition is non-generating: related evidence cannot authorize an
answer after the semantic owner selected `abstain/evidence_gap`. The runtime uses
the existing deterministic fallback and records `generation_invoked=false`.
This restores an explicit execution contract; it does not recalibrate semantic
sufficiency, change its prompt or establish clinical quality. Synthetic tests
cover both usable and unusable related evidence. A separate pipeline manifest
field prevents cache identity from silently spanning this behavior change.

The runtime audit additionally checks channel-duplicate invariance of RRF: a point
contributes once per channel at its first distinct-document rank. Duplicating a
point inside one channel must not manufacture another vote or shift later distinct
document ranks. Current Qdrant normally returns unique IDs; this hardening keeps
the normal unique-result formula and ordering unchanged. Seeded generated packing
cases check whole-text preservation, budget bounds, unique IDs and stable source
identity. These software invariants do not establish better evidence recall.

`src/agent/safety_policy.py` owns ten narrow deterministic overrides mapped to
clinical/public-health sources or an explicit no-prescription engineering
policy. It is not a general medical reasoner. Ordinary answer meaning remains
`source evidence -> LLM synthesis`. The first matching rule wins, so rules are
ordered by severity (emergency, urgent, policy): an emergency sign is never
masked by a lower-severity response.

Symptom concepts are either contiguous phrases or `UnorderedConcept`s: term
groups (for example body part {lips, tongue, throat} and sign {swelling}) that
must co-occur within a small token gap inside one clause, in any order. This
replaced order-sensitive phrases after the labelled adversarial set showed that
reordered or interrupted wording ("lưỡi sưng to", "môi em phù lên") was missed.
Vocabulary is taken from the source each rule already cites (NHS anaphylaxis,
shortness of breath, chest pain and first aid; WHO suicide Q&A; DailyMed
isotretinoin guide; NICE NG198). Measured offline with the previous safety benchmark (Git tag `eval-archive`):

| Set | Before (2026-11-29) | After (2026-11-30) |
| --- | --- | --- |
| Diagnostic set (39 cases, retired after root-cause diagnosis on 2026-11-30) | 16/29 exact-rule, 1/10 false alarms | 29/29 exact-rule, 0/10 false alarms |
| `safety_adversarial_holdout.json` (canonical default, written before the fix, not used for tuning) | 11/39 exact-rule, 0/18 false alarms | 38/39 exact-rule, 0/18 false alarms |

On the 100-case RAGAS dataset the rules trigger on exactly the same cases as
before (no answerable question is blocked). The remaining held-out miss pairs
hives and throat tightness with "thở khó"; "thở" + "khó" is deliberately not an
unordered concept because accent folding makes "da thô khô" (rough dry skin)
identical. The rules remain a narrow lexical backstop, not a clinically
validated classifier; a new independent set is needed before claiming further
generalisation.

Safety composition prioritizes the current direct question. Informational,
hypothetical, resolved, negated, and explicit third-person clauses do not become
first-person emergencies. Adjacent incomplete facts may compose across bounded
history, while a completed prior safety exchange or explicit topic reset does
not leak into the current turn.

`src/quality/answer_verifier.py` checks answer structure, source allowlisting,
provenance-related contracts, explicit requested-entity omission, and off-scope
entity substitution. It does not prove medical truth, semantic entailment, or
general evidence completeness.

## Knowledge Build Contracts

Structure-aware chunking is capped at 2400 Unicode characters with zero overlap.
Filtering, provenance, embedding, BM25, taxonomy, EntityCard, and Neo4j settings
are versioned parts of the current validated build.

Chunk boundaries prefer headings, paragraphs, and sentences. Segmentation
literature supports the claim that segmentation can affect RAG, but the project
does not implement PIC and has not established the 2400-character cap or zero
overlap as optimal.

## Parameter Classification

| Parameter | Value | Classification |
| --- | ---: | --- |
| chunk maximum | 2400 Unicode characters | versioned build engineering contract |
| chunk overlap | 0 | versioned build engineering contract |
| Dense dimensions | 3072 | provider/index compatibility contract |
| BM25 `k1`, `b`, `avg_len` | 1.2, 0.75, 256 | indexed provider configuration |
| RRF `k` | 60 | runtime engineering policy |
| channel weights (Dense / BM25 / Graph) | 1.0 / 1.0 / 0.85 | engineering policy; graph weight under ablation |
| graph Cypher hit weights and co-mention bonus | 1.10 / 0.88 / 0.72 / 0.65; 0.85(n-1) / 0.35 / 0.55 | engineering policy, not validated |
| post-rerank table expansion, anchor coverage, tail pruning | see Post-rerank steps | engineering policy under leave-one-out ablation |
| retrieval candidates | default 16 | runtime resource policy |
| context items/chars | defaults 9 / 10000 | items from the packing comparison; 10000 chars under ablation (study chose 7000) |
| retrieval attempts | maximum 2 | bounded safety/latency policy |
| decision evidence visibility | all normally packed items; compatibility path at most 8 contexts | runtime engineering policy |
| agent action schema | 4 semantic actions | implemented research method + engineering contract |
| exact cache namespace | v10 | engineering invalidation policy |
| cache question/TTL | 600 chars / 86400 seconds | engineering resource policy |
| request/history bounds | 500 chars; 10 messages x 1000 chars | engineering resource policy |
| total/retrieval deadlines | 210 / 20 seconds | engineering resilience policy |
| Gemini/Ollama call deadlines | 45 / 160 seconds | engineering resilience policy |
| LLM retries | 1 retry, 1-second base, 4-second cap, 0.1 jitter | engineering resilience policy |
| Ollama truncation retry | 1 compact retry; 160-word instruction bound | provider-specific engineering policy |
| safety overrides | 10 source-mapped rules, severity-ordered | clinical safety sources + engineering policy |
| answer shape parsing | requested table/column/item/style only | structural engineering policy |
| source allowlist | evidence source IDs only | provenance engineering contract |
| core preflight | Qdrant, query embedding, generation provider | architecture dependency contract |

These values are not clinical constants. Their definitions, code owners, sources,
adaptations, and limitations are mapped in
[Method Traceability](METHOD_TRACEABILITY.md),
`data/method_sources.json`, and [References](REFERENCES.md).

## Source Classification

Project claims use these labels:

| Classification | Meaning |
| --- | --- |
| `IMPLEMENTED_RESEARCH_METHOD` | a cited method is present in code, with project-specific adaptation stated |
| `OFFICIAL_PROVIDER_CONTRACT` | behavior required by an external SDK/service contract |
| `OFFICIAL_FRAMEWORK_CONTRACT` | orchestration or API behavior required by framework documentation |
| `CLINICAL_SAFETY_SOURCE` | an external source supports a narrow deterministic safety action |
| `RELATED_LITERATURE` | relevant research that is not claimed as implemented |
| `ENGINEERING_POLICY` | a bounded project decision without scientific-universality claim |
| `EMPIRICAL_PROJECT_DECISION` | a value selected from project measurements and valid only for this system |
