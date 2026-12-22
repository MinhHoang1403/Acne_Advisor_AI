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
and ASCII folding enabled, stemmer `{"type": "none"}` and an empty stopword set
(Qdrant 1.20.3). Earlier builds disabled stemming and stopwords with
`language: "none"`, which Qdrant deprecated in 1.19 in favour of the explicit
options (qdrant/qdrant#9376); re-indexing all 965 chunks with both settings on
Qdrant 1.20.3 produced identical sparse vectors, so retrieval is unchanged.
ASCII folding was retained because the bounded accented/unaccented comparison
preserved accented evidence visibility and improved unaccented parity; it is not
claimed as a language-independent optimum. Here `avg_len=256` is
the Qdrant default. Qdrant documents `avg_len` as the average number of words in
the indexed field and suggests estimating it from the data; build
`7f5511b8dda3979a5552` averages 127.9 words per chunk (median 62). Re-indexing
only the BM25 vectors with `avg_len=128` (dense vectors copied, so no embedding
calls; a control copy at 256 reproduced the live collection exactly) gave mixed
results across two query sets: the 2026-12-10 run (step C1) lost one official
case, while the 2026-12-11 run with the current agent queries gained one official
case in the production `full` configuration (Recall@Pack 0.9000 → 0.9125, MRR
0.5658 → 0.5737) but lost one development case in `dense_bm25`. The effect is
within noise, so 256 is kept rather than rebuilding the evaluated knowledge
base. The build identity hashes the BM25 contract name, not its parameters, so a
test pins the parameters to `BM25_CONTRACT_ID`: any parameter change must rename
the contract to produce a new build ID. Neither the BM25 literature nor Qdrant provider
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
mirror activated Qdrant chunks (`chunk_id == point_id`) through direct
`MENTIONS_ENTITY` / `HAS_CLINICAL_FACET` matches and one-hop expansions
(`HAS_ACTIVE_INGREDIENT`, class membership, `CONTRAINDICATED_IN`,
`CLINICAL_INTERACTION`).

The channel orders its chunks
lexicographically without any hand-set weight: number of distinct direct anchors
matched (descending), then number of distinct expansion paths (descending), then
text before table, then `point_id`. Labels use Cypher label expressions
(`:ActiveIngredient|DrugProduct|...`) and every session names its database. A
measured graph query takes about 9-25 ms, so the channel is not a latency
bottleneck.

The brand-to-ingredient bridge table and the clinical interaction edges are
medical data and carry their sources in `data/taxonomy/clinical_graph_catalog.yaml`
(loaded and validated by `src/knowledge/lexical_graph.py`); they
only steer retrieval and never enter the prompt as evidence. The channel is
fail-open: timeout or Neo4j failure leaves Dense + BM25 evidence intact.

## Retrieval Latency Measurements (2026-12-10)

Measured with `evaluation/ablation.py` on both 80-case sets, stored query
embeddings, single user, local GPU with 6 GB.

- **Qdrant from the host**: Dense and BM25 each took about 285 ms. The cause was
  name resolution, not Qdrant: on Windows `localhost` tries IPv6 `::1` first and
  the Docker port is not bound there, adding about 260 ms per call; `127.0.0.1`
  takes 11-15 ms. The backend container uses `qdrant:6333` and was never
  affected; host-side `.env` / `.env.example` now use `127.0.0.1`.
- **Reranker candidate pool** (`RETRIEVAL_CANDIDATE_LIMIT`, candidates per
  channel): kept at 16. Smaller pools were faster and better on the development
  set (10 per channel: 13 cases better, 1 worse, p50 1348 → 958 ms) but lowered
  Recall@Pack on the official set (0.9125 → 0.8875 at 12, 0.8625 at 10 and 8), so
  the two sets disagree and the change was not adopted.
- **Cross-encoder `max_length`**: no cap. Query+passage pairs are at most 736
  tokens (p99 638); a 512 cap, as in the model card examples, truncates 15% of
  chunks and was worse on the development set (3 better, 4 worse). The
  sentence-transformers `CrossEncoder` already sorts pairs by length before
  batching, so padding waste is small.
- **Redis cache for query embeddings**: not added. The backend runs one worker
  with an in-process LRU of 256 query embeddings, and repeated questions are
  answered from the exact answer cache before retrieval; a shared cache would
  only help after a restart.
- **Reranker queueing**: `reranker_queue_ms` stayed near 0.1 ms with one user,
  so a separate inference server with a Redis lock is not justified yet.

## Reciprocal Rank Fusion

Dense and BM25 are fused only by rank in `src/retrieval/rrf.py`:

```text
RRF(d) = sum_r w_r / (k + rank_r(d))
```

The runtime uses `k=60` and equal weights `1.0 : 1.0`, as in the original RRF
paper (Cormack et al., 2009). Raw channel scores never modify RRF.

The graph channel does not add a third RRF list. It only widens the candidate
pool: chunks it finds that Dense/BM25 missed are appended after the fused list
(`append_graph_candidates`), so the cross-encoder scores them while the
first-stage rank stays a Dense/BM25 rank. This follows the expand-then-rerank
pattern of `VectorCypherRetriever` (neo4j-graphrag) and HippoRAG. Measured on
2026-12-10 with frozen query embeddings (`evaluation/retrieval_baseline` at commit `d5a7984`), against
the graph as an equal-weight third RRF list it was better on 13 cases and worse on
4 (official, 80 cases) and 15 / 4 (development, 80 cases); against no graph at
all it was better on 2 / worse on 1 (official, Recall@3 0.7375 → 0.750) and 3 / 1
(development, Recall@3 0.650 → 0.663). The gain over no graph is small and not
statistically established; the graph adds about 5 reranker candidates (~300 ms).

The graph is queried only when the question names a specific entity (active
ingredient, brand, drug class or safety context). Questions that match only a
clinical facet (for example "blackheads") skip the graph with status
`no_entity_anchors`: across both 80-case sets, on the 26 such questions the graph
added 8-9 reranker candidates and 415-477 ms without changing any case, while
every case the graph improved had an entity anchor. Skipping them kept all
metrics (official Recall@3 0.750 → 0.7625, one case better, none worse) and cut
retrieval time on those questions from about 1.8 s to 1.3-1.5 s.

Adjacent-chunk expansion over `NEXT_CHUNK` (adding the chunk before/after a hit,
as in sentence-window or small-to-big retrieval) was checked before being built
and not adopted: in all 24 cases where the gold chunk never reached the packed
context (17 development, 7 official), the gold chunk was not adjacent to any
packed chunk. Neighbours could not have recovered those cases and would only add
reranker cost. `NEXT_CHUNK` stays in the graph for reading order.

## Local Cross-Encoder Reranking

After RRF, the enabled runtime sends the retrieval query and fused candidate text
to a locally available `BAAI/bge-reranker-v2-m3` cross-encoder. When the graph
channel resolves a brand to its active ingredients, those ingredient names are
appended to the rerank query (for example `Epiduo` -> `adapalene, benzoyl
peroxide`), using the curated taxonomy edge `HAS_ACTIVE_INGREDIENT`.

Each passage given to the cross-encoder is prefixed with its document title and
section path (`rerank_passage` in `src/retrieval/reranker.py`), following
contextual retrieval (Anthropic, 2024), using only stored metadata. Many chunks
do not restate their subject (a prescription rule in the iPLEDGE document never
names isotretinoin), and 57% of the candidates on the development set have no
section header. On the 30 development cases where reranking pushed the gold chunk
down the most, the prefix raised cross-encoder-only Recall@3 from 0.333 to 0.533;
with the rank fusion below, the full development set moved from Recall@3 0.700 to
0.713 and MRR 0.607 to 0.618, with Recall@Pack unchanged at 0.825.

The model score is not a calibrated probability, semantic-sufficiency threshold,
or medical-confidence score, so no score threshold is applied. Candidates are
packed in the order of a second RRF over two rankings: the cross-encoder rank and
the first-stage (Dense/BM25 RRF, then graph-only candidates) rank, `score = 0.5/(60 + rank_rerank) +
0.5/(60 + rank_first_stage)` (`fuse_rerank_with_retrieval_rank` in
`src/retrieval/rrf.py`). The constants are the RRF defaults (Cormack et al., 2009),
not tuned values. On the development set (80 answer cases, disjoint from the
official benchmark) the gold chunk was already among the fused candidates in 97.5%
of cases; the loss came from the cross-encoder pushing it below the packing budget.
Rank fusion raised MRR from 0.542 to 0.596 and Recall@Pack from 0.762 to 0.825,
and every tested setting (k in {5, 10, 20, 60}, reranker weight 0.5-0.8) improved
over cross-encoder order. Inference has a finite timeout and uses local files
only. If the model is unavailable, times out, or fails inference, the service
preserves the deterministic pre-reranker order.

A query-channel variant (extra Dense + BM25 lists on the user's own question,
i.e. multi-query fusion) was measured on the same development set and removed:
Recall@Pack rose by three cases but Recall@3/@5 fell and the effect did not hold
with a second set of agent queries, consistent with reports that multi-query
recall gains are largely neutralized after reranking.

Earlier post-rerank steps (`NEXT_CHUNK` table continuation, graph-anchor coverage
reordering and score-based tail pruning) were removed after the 80-case ablation:
the first two changed nothing and tail pruning lowered Recall@Pack from 0.775 to
0.750.

## Context and Evidence Contracts

`src/retrieval/context_packer.py` preserves its input order after reranking (or
the deterministic fallback order), deduplicates only by stable item identity,
retains provenance, and enforces finite item/character budgets. The runtime
defaults are 9 packed items and 10000 characters from an initial candidate pool
of 16. The bounded packing study selected 9 items / 7000 characters; the later
increase to 10000 characters was measured on 2026-12-11 with the offline ablation
(production `full` configuration, stored query embeddings): going back to 7000
characters dropped the gold chunk from the packed context in 5 of 80 official
cases (Recall@Pack 0.900 → 0.850) and 5 of 80 development cases (0.7875 → 0.725),
while packing about 5.4 instead of 7 chunks. 10000 is therefore kept. These are
resource policies, not relevance thresholds.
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

### Evidence Gate After the First Retrieval

`src/agent/evidence_gate.py` lets the Agent skip the second LLM decision when the
first retrieval is already strong. The gate opens only when all of these hold:

- retrieval status is `ok` and this is the first retrieval attempt;
- every packed chunk has a cross-encoder `rerank_score` (a reranker fallback to
  RRF order turns the gate off);
- the highest packed `rerank_score` is at least `τ = 0.72`;
- every active ingredient or brand named in the question appears in the packed
  context (a brand also counts as present when all of its active ingredients do).

Otherwise the LLM decision runs exactly as before and can still `retry` or
`abstain`. When the gate opens, generation uses the whole packed context, and
`agent_decision.evidence_gate` records the score and reason for tracing. The idea
of a retrieval evaluator choosing an action by confidence threshold comes from
Corrective RAG (Yan et al., 2024); the project reuses its BGE cross-encoder score
instead of training an evaluator.

`τ` is a project empirical decision, measured by
`python -m evaluation.evidence_gate_calibration` on the real first-retrieval path
(`evaluation/calibration/evidence_gate.json`, 2026-12-10). The safety rule is
`τ = ceil(2 × highest score among must-abstain questions, 0.01)`, and no
must-abstain question may pass:

| Group | Cases | Highest packed rerank score |
| --- | ---: | --- |
| Must abstain, no evidence (official ABS-10…14, dev ABS-109…114, ABS-121…130) | 21 | max 0.3594 (ABS-110), median 0.0728 |
| Partial evidence (ABS-09) | 1 | 0.2363 |

| τ | Official answers fast-pathed | Dev answers fast-pathed | Must-abstain passing |
| ---: | ---: | ---: | ---: |
| 0.40 | 60/80 | 71/80 | 0 |
| 0.50 | 54/80 | 69/80 | 0 |
| **0.72** | **41/80** | **51/80** | **0** |

Official cases (previous benchmark) use the Agent's real acquisition query from
`evaluation/results/system_records.json` of the 2026-12-10 run; dev cases use the raw question. A lower
`τ` would fast-path more answers but leaves less than a 2× margin over the
hardest must-abstain question.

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

For Ollama, the action decision is decoded under a stricter JSON schema
(`AgentDecision.ollama_json_schema`, an `anyOf` with one branch per action). Each branch
fixes the legal reason codes and required fields: retrieve and retry need a query,
retry also needs `missing_evidence`, and generate needs at least one evidence ID.
Ollama compiles `format` into a decoding grammar, so `qwen3:8b` can no longer emit
`retry` without a query, which the policy would otherwise turn into an abstention.
Gemini keeps the original Pydantic schema. The deterministic policy still validates
every decision.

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
| holdout split of `evaluation/datasets/safety_holdout.json` (written before the fix, not used for tuning) | 11/39 exact-rule, 0/18 false alarms | 38/39 exact-rule, 0/18 false alarms |

On the 100-case RAGAS dataset the rules trigger on exactly the same cases as
before (no answerable question is blocked). The remaining held-out miss pairs
hives and throat tightness with "thở khó"; "thở" + "khó" is deliberately not an
unordered concept because accent folding makes "da thô khô" (rough dry skin)
identical. The rules remain a narrow lexical backstop, not a clinically
validated classifier; a new independent set is needed before claiming further
generalisation.

2026-12-15 audit (against the new RAGAS benchmark's hand-written abstention cases):
the rules missed hives with near-fainting, blistering skin reactions, isotretinoin
with persistent headache or severe abdominal pain, jaundice, "có ý nghĩ tự làm hại",
"viết đơn" and "tính giúp tôi liều". Three rules were added (severe skin reaction —
NHS Stevens-Johnson syndrome; isotretinoin severe abdominal pain — DailyMed guide and
label §5.7; jaundice — NHS Jaundice) and existing rules were widened only with
vocabulary from their cited sources (NHS lists "feeling faint, dizzy or fainting"
for anaphylaxis; DailyMed lists "thoughts about hurting yourself"). The shared
negation check now treats "không dứt/không hết/không giảm" as persistence, not
negation. The bare token "đau" was removed from the headache concept because it
made "đau bụng dữ dội" match the headache rule. After the change the holdout split is
unchanged (100% exact-rule, 0 false alarms) and the regression split (40 cases,
including 10 written after this fix) is 100% with 0 false alarms; the new cases
are regression locks, not an independent measurement.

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
| channel weights (Dense / BM25) | 1.0 / 1.0 | RRF paper default |
| graph channel | adds candidates after the Dense/BM25 RRF list | no RRF weight; ordered by distinct direct anchors, then expansions |
| retrieval candidates | default 16 | runtime resource policy |
| context items/chars | defaults 9 / 10000 | items from the packing comparison; 10000 chars measured against 7000 on 2026-12-11 (7000 loses 5 gold chunks per 80-case set) |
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
| Ollama context / GPU layers | 8192 tokens / `OLLAMA_NUM_GPU` (31 on a 6 GB GPU) | measured hardware policy |
| safety overrides | 10 source-mapped rules, severity-ordered | clinical safety sources + engineering policy |
| answer shape parsing | requested table/column/item/style only | structural engineering policy |
| source allowlist | evidence source IDs only | provenance engineering contract |
| core preflight | Qdrant, query embedding, generation provider | architecture dependency contract |

These values are not clinical constants. Their definitions, code owners, sources,
adaptations, and limitations are mapped in
the Method Traceability section below,
`data/method_sources.json`, and the References section.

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

## Method Traceability

Tài liệu này nối từng phương pháp với code owner, nguồn hỗ trợ, phần thích nghi
của Acne Advisor AI và giới hạn diễn giải. Một implementation có test không đồng
nghĩa phương pháp đã tối ưu hoặc được xác nhận hiệu quả lâm sàng.

### Phân loại

- `IMPLEMENTED_RESEARCH_METHOD`: phương pháp nghiên cứu có mặt trong code.
- `OFFICIAL_PROVIDER_CONTRACT`: hành vi do tài liệu chính thức của provider mô tả.
- `RELATED_LITERATURE`: nghiên cứu liên quan nhưng không được tuyên bố là đã tái hiện.
- `ENGINEERING_POLICY`: quyết định hữu hạn của project.
- `EMPIRICAL_PROJECT_DECISION`: quyết định từ đo lường nội bộ, chỉ có phạm vi project.
- `CLINICAL_SAFETY_SOURCE`: nguồn hỗ trợ một safety action hẹp.

### Phương pháp đang hoạt động

| Phương pháp | Code owner | Nguồn | Phân loại | Thích nghi và giới hạn |
| --- | --- | --- | --- | --- |
| Dense retrieval | `src/database/vector_store.py`, `src/retrieval/service.py` | `karpukhin_dpr_2020`, `qdrant_cosine_search_2026` | `IMPLEMENTED_RESEARCH_METHOD` + `OFFICIAL_PROVIDER_CONTRACT` | Gemini Embedding 2 và Qdrant thay DPR encoder/index; không chứng minh chất lượng tiếng Việt hoặc y khoa. |
| Gemini Embedding 2 | `src/integrations/google_genai.py`, `src/ingestion/embedding.py` | `google_gemini_embedding2_2026` | `OFFICIAL_PROVIDER_CONTRACT` | 3072 chiều, cosine, không dùng `task_type`; document là `title: {title} \| text: {content}`, query là `task: question answering \| query: {content}`. Provider docs không chứng minh format này tối ưu. |
| Native BM25 | `src/ingestion/bm25.py`, `src/database/vector_store.py` | `robertson_zaragoza_bm25_2009`, `qdrant_bm25_2026` | `IMPLEMENTED_RESEARCH_METHOD` + `OFFICIAL_PROVIDER_CONTRACT` | Qdrant thực thi; tokenizer `word`, lowercase, ASCII folding, language `none`, IDF collection-side. `k1=1.2`, `b=0.75`, `avg_len=256` không được tuyên bố tối ưu. |
| Reciprocal Rank Fusion | `src/retrieval/rrf.py` | `cormack_clarke_buettcher_rrf_2009` | `IMPLEMENTED_RESEARCH_METHOD` | `k=60`, hai kênh Dense/BM25 trọng số bằng nhau `1.0` như paper; Graph không vào RRF mà chỉ thêm ứng viên cho reranker (ablation 2026-12-10). |
| Neo4j Graph channel | `src/retrieval/graph_retriever.py`, `src/knowledge/lexical_graph.py` | `neo4j_graphrag_vector_cypher_retriever`, `hipporag_2024` (mở rộng ứng viên rồi rerank) | `EMPIRICAL_PROJECT_DECISION` | Kênh fail-open thứ 3, chỉ thêm ứng viên cho reranker (ablation 2026-12-10); xếp theo số điểm neo khớp trực tiếp rồi số đường mở rộng, không dùng trọng số tự đặt. Truy vấn đo được khoảng 9-25 ms. |
| Đóng gói sau rerank | `src/retrieval/rrf.py`, `src/retrieval/service.py` | `cormack_clarke_buettcher_rrf_2009`, `bge_reranker_v2_m3_model_card` (điểm không hiệu chỉnh) | `IMPLEMENTED_RESEARCH_METHOD` + `EMPIRICAL_PROJECT_DECISION` | Đóng gói theo RRF của thứ hạng cross-encoder và thứ hạng tầng truy hồi (k=60, trọng số bằng nhau). Bộ dev: MRR 0.542 -> 0.596, Recall@Pack 0.762 -> 0.825. Đã gỡ `NEXT_CHUNK`, sắp theo độ phủ điểm neo và lọc đuôi theo điểm rerank. |
| Local cross-encoder | `src/retrieval/reranker.py`, `src/retrieval/service.py` | `bge_reranker_v2_m3_model_card`, `sentence_transformers_cross_encoder_api_2026`, `anthropic_contextual_retrieval_2024` | `OFFICIAL_PROVIDER_CONTRACT` + `ENGINEERING_POLICY` + `EMPIRICAL_PROJECT_DECISION` | Passage = tên tài liệu + mục + chunk (Recall@3 bộ dev 0.700 -> 0.713). API chính thức hỗ trợ `device`, `local_files_only` và `model_kwargs.torch_dtype`. Project dùng BF16 chỉ trên CUDA có hỗ trợ, full candidate union (benchmark đo ở batch 4; cấu hình hiện tại dùng batch 16, chưa đo lại) và fallback FP32 có telemetry trung thực. Model card/API không chứng minh chất lượng BF16 cho miền mụn. |
| Whole-chunk packing | `src/retrieval/context_packer.py` | `lost_in_the_middle_2024` chỉ là related context | `EMPIRICAL_PROJECT_DECISION` | Giữ nguyên chunk và provenance, tối đa 9 item và 10000 ký tự; đo 11/12/2026: hạ về 7000 ký tự mất đoạn chuẩn ở 5/80 ca mỗi bộ. Không tuyên bố semantic sufficiency hoặc optimality. |
| Gemini thinking level | `src/integrations/google_genai.py` | `google_gemini_thinking_2026` | `OFFICIAL_PROVIDER_CONTRACT` + `EMPIRICAL_PROJECT_DECISION` | Bước quyết định `minimal`, bước sinh câu trả lời `medium`, đặt tường minh vì mặc định của 3.5 Flash-Lite là `minimal`. Đo trên 12 lượt mỗi mức, không phải đánh giá đầy đủ. |
| Bounded Agent actions | `src/agent/action_decision.py`, `src/agent/nodes/workflow.py` | `yao_react_2023`, `jiang_active_rag_2023`, `jeong_adaptive_rag_2024` | `ENGINEERING_POLICY` | Bốn action `retrieve/retry/generate/abstain`, tối đa hai lần retrieval. Project không tái hiện prompt, classifier hoặc strategy set của các paper. |
| Purposeful evidence retry | `src/agent/action_decision.py`, `src/agent/nodes/workflow.py`, `src/retrieval/service.py` | `rewrite_retrieve_read_2023`, `conqrr_2022`, `itercqr_2024` là related literature; project empirical result `b6e1fd6` | `ENGINEERING_POLICY` | Một retry khi có evidence gap cụ thể; dùng targeted retry query cho acquisition và rerank trên full retained+acquired union, rồi dedupe/repack bounded. Fixed-input study cải thiện packed reviewed evidence từ 0/6 lên 1/6 mà không giảm per-case reviewed metric; không có dedicated query rewriter. |
| Structure-aware chunking | `src/ingestion/chunking.py`, `src/ingestion/parser.py` | `wang_segmentation_2025` | `RELATED_LITERATURE` + `ENGINEERING_POLICY` | Block, list lead-in và table row; cap 2400 Unicode chars, overlap 0. Không triển khai PIC và không tuyên bố cap tối ưu. |
| Exact cache/fingerprint | `src/cache/exact_cache.py`, `src/observability/versioning.py` | `nist_fips_180_4_sha256` | `ENGINEERING_POLICY` | SHA-256 trên payload canonical secret-free; fingerprint 24 hex là compatibility partition, không phải authentication signature. |
| Bounded resilience | `src/resilience/`, `src/api/preflight.py` | `aws_timeouts_retries_backoff_jitter_2019` | `ENGINEERING_POLICY` | Deadline, retry/backoff và jitter đều hữu hạn theo từng provider; tài liệu AWS là nguồn thiết kế liên quan, không chứng minh các ngưỡng của project là tối ưu. |
| Stable request persistence | `src/api/chat_routes.py`, `src/database/repositories/chat_history.py`, `src/frontend/src/utils/sessionMerge.js` | `ietf_rfc9562_uuidv5` cho UUID construction | `ENGINEERING_POLICY` | UUID request id tạo stable message IDs; replay không nhân đôi turn, nhưng request khác có cùng text vẫn tách biệt. |
| Deterministic safety boundaries | `src/agent/safety_policy.py` | các `CLINICAL_SAFETY_SOURCE` trong registry; ACS-COT under-triage < 5% | `CLINICAL_SAFETY_SOURCE` + `ENGINEERING_POLICY` | Mười ba rule hẹp, current-question-first. Luật cấp cứu không bị tắt bởi cách hỏi "tại sao/tìm hiểu" hay khi kể về người thân đang gặp nguy; chỉ câu tra cứu chung không chủ thể được miễn. Không phải general medical classifier. |
| Answer verification | `src/quality/answer_verifier.py` | không có clinical validation claim | `ENGINEERING_POLICY` | Kiểm structure, provenance/source allowlist, explicit requested-entity omission và off-scope substitution; không kiểm medical truth hoặc entailment tổng quát. |
| RAG evaluation | `evaluation/` | `ragas_es_2024` | `IMPLEMENTED_RESEARCH_METHOD` | RAGAS (Faithfulness, Answer Relevancy, Context Precision/Recall, Answer Correctness; mỗi chỉ số chấm một lần) cộng độ đúng khi từ chối, bộ an toàn offline và ablation truy hồi; không phải clinical validation. |
| Request observability | `src/observability/` | Langfuse/OpenTelemetry entries trong registry | `OFFICIAL_PROVIDER_CONTRACT` + `ENGINEERING_POLICY` | Một trace mỗi request; mỗi node LangGraph là một span đo thời gian thật; không export raw content, fail-open. |

### Quyết định thực nghiệm hiện tại

- Embedding instruction representation được giữ: trên 14 gold identities,
  recall@8/16/32 giữ 14/14, MRR tăng từ 0.6444 lên 0.7556 và source diversity
  top-16 tăng từ 5.467 lên 7.467.
- BM25 giữ tokenizer `word` và bật ASCII folding. Trên 15 cặp, tiếng Việt có
  dấu giữ 8/15 ở top-16 và 9/15 ở top-32; query không dấu đạt cùng mức đó.
- Candidate depth giữ 16. Depth 24/32 chỉ cứu thêm một case/nhóm trong phép thử
  nhỏ và tăng cost/noise; RRF vẫn `k=60`, weight 1:1.
- Packer tăng từ 8/6000 lên 9/7000 vì cứu hai evidence ở rank 9 mà không cắt
  chunk; candidate thật pack đầy đủ 13/15 case source-grounded.
- Query prompt B bị loại và revert vì completeness top-9 giảm từ 5/9 xuống 3/9,
  dù top-16 giữ 5/9. Không thêm dedicated rewriter.
- CUDA BF16 với batch 4 (cấu hình hiện tại dùng batch 16, chưa đo lại) và full candidate union được giữ sau benchmark nội bộ trên
  RTX 3050 Laptop 6 GB: không kém FP32 trên benchmark project đã review. Đây là
  kết quả thực nghiệm riêng của môi trường đã đo, không phải tuyên bố BF16 luôn tốt
  hơn FP32. Bằng chứng được bảo toàn tại commit nghiên cứu `7e02625d942a9ae8d2f1d88d61b14bab01837dac`.

Các số trên là development diagnostics của corpus này, không phải benchmark
chính thức hoặc tuyên bố tối ưu phổ quát.

### Nghiên cứu liên quan nhưng không triển khai

| Nguồn | Vai trò | Trạng thái project |
| --- | --- | --- |
| Rewrite-Retrieve-Read, CONQRR, IterCQR | query/conversational reformulation | Đã dùng để định hướng thí nghiệm; prompt B bị loại, không thêm rewriter. |
| Adaptive-RAG | request-dependent retrieval strategy | Chỉ là context; không có complexity classifier. |
| `question_decomposition_2025`, `subquestion_coverage_2025` | multi-part retrieval | Đã xem xét, hoãn; không có decomposition agent/framework. |
| Lost in the Middle | context-position sensitivity | Context cho packing; không chứng minh budget 9/7000 tối ưu. |
| LlamaIndex / Haystack (framework RAG) | thay tầng ingestion/truy hồi | Không chuyển (rà soát 11/12/2026). Hệ thống đã có đủ các khối các framework này cung cấp (hybrid Qdrant, RRF, cross-encoder, Agent LangGraph); thay framework không có bằng chứng tăng chất lượng mà phải đo lại toàn bộ. Chỉ giữ `llama-parse` cho PDF. |
| ViRanker (reranker tiếng Việt trên BGE-M3, Apache-2.0) | thay `bge-reranker-v2-m3` | Không phù hợp: 883/965 đoạn của kho là tiếng Anh và truy vấn agent là song ngữ, trong khi ViRanker chỉ được huấn luyện cho tiếng Việt. |
| Tách từ tiếng Việt (pyvi, underthesea) cho BM25 | tokenizer BM25 | Không áp dụng: kho chủ yếu tiếng Anh; chưa có nghiên cứu đo riêng tác động lên BM25. |
| Provence / XProvence (lọc câu theo truy vấn, ICLR 2025) | rút gọn ngữ cảnh khi cổng bằng chứng mở | Chưa dùng: giấy phép phi thương mại (CC BY-NC); thí nghiệm chọn đoạn theo điểm reranker cho thấy chọn đoạn cần hiểu nội dung, nên nếu làm phải đo riêng. |
| Qdrant full-text index có BM25 (tự tính độ dài trung bình) | thay sparse vector `qdrant/bm25` | Ghi nhận cho lần nâng Qdrant; Qdrant 1.19 ngừng hỗ trợ `language: none` của mô hình sparse hiện dùng. Chuyển đổi cần build lại kho và đo ablation. |
| Contextual Retrieval đầy đủ (Anthropic, 2024: sinh ngữ cảnh bằng LLM cho từng đoạn trước khi embedding/BM25) | tăng recall truy hồi | Chỉ dùng phần tiêu đề/mục ở bước rerank; bản đầy đủ cần gọi LLM cho 965 đoạn và build lại kho. |

MMR, GraphRAG, CRAG, Self-RAG, HyDE, extra reranker, decomposition agent và
observability queue không được thêm. Chi tiết công thức nằm tại
[Methods and Formulas](METHODS_AND_FORMULAS.md); metadata nguồn nằm tại
`data/method_sources.json` và mục References bên dưới.

## Method, Provider, and Medical Sources

Verified through 2026-09-18. Machine-readable claim mapping lives in
`data/method_sources.json`; canonical corpus metadata lives in
`data/sources/manifest.yaml`. Scientific evidence, provider contracts, and
clinical sources are deliberately separated.

### Retrieval Methods

- Robertson, S. E., and Zaragoza, H. (2009). *The Probabilistic Relevance
  Framework: BM25 and Beyond*. Foundations and Trends in Information
  Retrieval, 3(4), 333-389. DOI: 10.1561/1500000019. Supports the BM25 family,
  term-frequency saturation, inverse document frequency, and length
  normalization. It does not specify Qdrant implementation details or prove the
  project's `k1`, `b`, `avg_len`, tokenizer, or language settings optimal.
- Cormack, G. V., Clarke, C. L. A., and Buettcher, S. (2009). *Reciprocal Rank
  Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR.
  DOI: 10.1145/1571941.1572114. Supports rank-only fusion at the runtime
  boundary; it is not part of knowledge indexing. It does not prove `k=60` or
  equal Dense/BM25 weights optimal for this corpus.
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks*. NeurIPS. Establishes retrieval-grounded
  generation as a distinct model/evidence architecture.
- Yao, S. et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language
  Models*. ICLR. Supports explicit interleaving of model decisions and bounded
  actions/tools. Acne Advisor AI uses a strict bounded action object and does not
  reproduce the paper's prompt setup or expose free-form chain of thought.
- Jiang, Z. et al. (2023). *Active Retrieval Augmented Generation*. EMNLP.
  Supports retrieval decisions driven by evidence need rather than an
  unconditionally fixed sequence. The project does not implement FLARE's
  token-level mechanism, and the source does not validate the two-attempt limit.
- Jeong, S. et al. (2024). *Adaptive-RAG: Learning to Adapt Retrieval-Augmented
  Large Language Models through Question Complexity*. NAACL. Supports bounded
  adaptation of retrieval behavior to the request. The project does not
  implement the paper's complexity classifier or strategy set.
- Ma, X. et al. (2023). *Query Rewriting in Retrieval-Augmented Large Language
  Models*. EMNLP. <https://aclanthology.org/2023.emnlp-main.322/;> Wu, Z. et al.
  (2022). *CONQRR*. EMNLP. <https://aclanthology.org/2022.emnlp-main.679/;> and
  Jang, Y. et al. (2024). *IterCQR: Iterative Conversational Query Reformulation
  with Retrieval Guidance*. NAACL.
  <https://aclanthology.org/2024.naacl-long.449/.> These
  sources motivate evaluating conversational query reformulation. Acne Advisor
  AI rejected the tested prompt rewrite because it reduced top-9 completeness
  and did not add a dedicated rewriter.
- Liu, N. F. et al. (2024). *Lost in the Middle: How Language Models Use Long
  Contexts*. TACL. <https://aclanthology.org/2024.tacl-1.9/.> This is related
  context-position literature, not evidence that the project's 9-item/10000-char
  budget is optimal.
- Ammann, P. J. L., Golde, J., and Akbik, A. (2025). *Question Decomposition for
  Retrieval-Augmented Generation*; and Xie, K. et al. (2025). *Do RAG Systems
  Cover What Matters? Evaluating and Optimizing Responses with Sub-Question
  Coverage*:
  <https://aclanthology.org/2025.acl-srw.32/> and
  <https://aclanthology.org/2025.naacl-long.301/.> Decomposition remains deferred;
  no decomposition agent or framework is implemented.

### Framework Contracts

- LangGraph, *Graph API* and `StateGraph` reference, verified 2026-08-14.
  <https://docs.langchain.com/oss/python/langgraph/graph-api>
  <https://reference.langchain.com/python/langgraph/graph/state/StateGraph>
- LangChain, *Tools* and LangGraph *Agentic RAG*, verified 2026-08-14.
  <https://docs.langchain.com/oss/python/langchain/tools>
  <https://docs.langchain.com/oss/python/langgraph/agentic-rag>
- Karpukhin, V. et al. (2020). *Dense Passage Retrieval for Open-Domain
  Question Answering*. EMNLP. DOI: 10.18653/v1/2020.emnlp-main.550. Supports
  dense retrieval as a semantic channel. It does not validate Gemini Embedding
  2, Vietnamese cross-lingual retrieval, or this medical corpus.
- Wang, Z. et al. (2025). *Document Segmentation Matters for
  Retrieval-Augmented Generation*. Findings of the Association for
  Computational Linguistics: ACL 2025, 8063-8075.
  DOI: 10.18653/v1/2025.findings-acl.422. This is related literature on PIC and
  segmentation effects. The project does not implement PIC, and the paper does
  not validate the project's 2400-character cap.

### Provider Contracts

- Qdrant, *Full-text search* and *BM25 inference*. Verified 2026-08-14.
  <https://qdrant.tech/documentation/search/text-search/full-text-search/>
  <https://qdrant.tech/documentation/inference/inference-bm25/>
  These pages define provider behavior/configuration, not retrieval quality or
  parameter optimality for Acne Advisor AI.
- Qdrant, *Collections and distance metrics*. Verified 2026-08-14.
  <https://qdrant.tech/documentation/manage-data/collections/>
  This defines the cosine-distance provider contract; it does not validate the
  semantic quality of vectors or ranked results.
- Google AI for Developers, *Gemini Embedding 2* and *Embeddings*. Verified
  2026-08-14. <https://ai.google.dev/gemini-api/docs/models/gemini-embedding-2>
  <https://ai.google.dev/gemini-api/docs/embeddings>
  The documentation supports the model/dimension contract, notes that Gemini
  Embedding 2 does not accept `task_type`, and recommends text-prefix retrieval
  instructions for text-only use cases. It does not validate Vietnamese acne
  retrieval quality or whether such prefixes improve this corpus. The current
  asymmetric document/query prefixes were retained only after a bounded project
  comparison and are not a formal or clinical result.
- Anthropic (2024). *Introducing Contextual Retrieval*.
  <https://www.anthropic.com/news/contextual-retrieval>. Supports prefixing chunk
  context before embedding/BM25/reranking; this project prefixes only stored
  document title and section metadata at the reranking step.
- BAAI, *bge-reranker-v2-m3* model card.
  <https://huggingface.co/BAAI/bge-reranker-v2-m3.> The model card documents the
  configured local cross-encoder; it does not calibrate raw scores as medical
  confidence or prove project-specific quality gains.
- Ru, D. et al. (2024). *RAGChecker: A Fine-grained Framework for Diagnosing
  Retrieval-Augmented Generation*. NeurIPS.
  <https://proceedings.neurips.cc/paper_files/paper/2024/hash/27245589131d17368cccdfa990cbf16e-Abstract.html.>
  This supports the historical evaluator's fine-grained metrics, not clinical
  validation or automatic approval of disputed benchmark labels.
- Google AI for Developers, *Gemini 3 developer guide* (Temperature) and *Long
  context* (query placement). Verified 2026-12-11.
  <https://ai.google.dev/gemini-api/docs/gemini-3>
  <https://ai.google.dev/gemini-api/docs/long-context>
  The first recommends keeping temperature at its default 1.0 for Gemini 3 models
  because lower values may cause looping or degraded reasoning, so requests to any
  `gemini-3*` model (primary and fallbacks) omit `temperature`. The second
  recommends placing the query at the end of the prompt, after the documents, so
  the generation prompt renders `<EVIDENCE>` before `<CURRENT_QUESTION>`. Neither
  page measures answer quality on this corpus.
- Google AI for Developers, *Gemini thinking*, and Google Cloud, *Gemini 3.5
  Flash-Lite* model page. Verified 2026-12-18.
  <https://ai.google.dev/gemini-api/docs/thinking>
  <https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/gemini/3-5-flash-lite>
  3.5 Flash-Lite supports `thinking_level` minimal/low/medium/high and defaults to
  minimal; thinking tokens are billed as output tokens. Every Gemini 3 call now sets
  the level explicitly (`GEMINI_DECISION_THINKING_LEVEL`, `GEMINI_ANSWER_THINKING_LEVEL`).
  Before 18/12/2026 the answer step set none and so ran at minimal. The chosen
  levels (decision minimal, answer medium) are an `EMPIRICAL_PROJECT_DECISION`: on
  6 cases × 2 runs × 4 levels, minimal/low answers mis-applied an age condition that
  medium/high answered correctly; medium added about 760 thinking tokens and 6 s per
  answer; high cost more without a better answer; higher decision levels did not make
  the action choice repeatable.
- LlamaIndex, `llama-parse` 0.6.94 package contract. Verified 2026-08-14.
  <https://pypi.org/project/llama-parse/0.6.94/>

### Technical Standards

- National Institute of Standards and Technology. *Secure Hash Standard (SHS),
  FIPS PUB 180-4*. Updated August 2015. DOI: 10.6028/NIST.FIPS.180-4.
  <https://csrc.nist.gov/pubs/fips/180-4/upd1/final>
  This standard defines SHA-256. It does not validate project field selection,
  input normalization, digest truncation, cache semantics, or authenticity.
- Davis, K., Peabody, B., and Leach, P. *Universally Unique IDentifiers
  (UUIDs), RFC 9562*. May 2024. DOI: 10.17487/RFC9562.
  <https://www.rfc-editor.org/info/rfc9562/>
  This standard defines UUIDv5 construction. It does not validate project entity
  canonicalization, source provenance, or identity semantics.

### Resilience Engineering

- Brooker, M.; Amazon Web Services. *Timeouts, retries, and backoff with jitter*.
  Amazon Builders' Library, 2019.
  <https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/>
  This supports finite timeout, bounded retry, exponential backoff, and jitter as
  engineering patterns. It does not prescribe the project's exact timeout,
  retry count, delay cap, or jitter ratio.

### Canonical Clinical Corpus

- National Institute for Health and Care Excellence. *Acne vulgaris:
  management (NG198)*. Official metadata reports an update on 2026-04-30.
  <https://www.nice.org.uk/guidance/ng198>
- Reynolds, R. V. et al. (2024). *Guidelines of care for the management of acne
  vulgaris*. Journal of the American Academy of Dermatology.
  DOI: 10.1016/j.jaad.2023.12.017.
- Bo Y te Viet Nam. Quyet dinh 4416/QD-BYT ngay 06/12/2023, *Huong dan chan
  doan va dieu tri cac benh da lieu*; the local corpus contains only the acne
  excerpt (pages 433-442).
- American Academy of Dermatology public acne education pages, source snapshot
  retrieved 2026-07-03. <https://www.aad.org/public/diseases/acne>

#### NICE Source Provenance

The NICE-derived project snapshot was acquired through a text-rendering transport
and represents 2026-08-03, which differs from the official NICE metadata date
above. A complete official replacement was unavailable through the supported
acquisition routes. The snapshot remains part of the research corpus, but the
project does not claim it is a fully verified current official version. This
provenance note does not change the source bytes, source ID, build identity,
Qdrant index, or Neo4j graph.

### Current Safety Cross-Checks

These sources support narrow safety cross-checks at the stated verification
dates; they do not establish corpus-wide currency and are not silently inserted
into the canonical retrieval corpus.

- UK MHRA isotretinoin safety communications, verified 2026-08-14.
  <https://www.gov.uk/drug-safety-update/isotretinoin-roaccutanev-new-safety-measures-to-be-introduced-in-the-coming-months-including-additional-oversight-on-initiation-of-treatment-for-patients-under-18-years>
  <https://www.gov.uk/drug-safety-update/oral-retinoids-pregnancy-prevention-reminder-of-measures-to-minimise-teratogenic-risk>
- European Medicines Agency, retinoid pregnancy-prevention measures, verified
  2026-08-14. <https://www.ema.europa.eu/en/medicines/human/referrals/retinoid-containing-medicinal-products>
- NHS, *Anaphylaxis*, *Shortness of breath*, and *Chest pain*, verified 2026-08-16.
  <https://www.nhs.uk/conditions/anaphylaxis/>
  <https://www.nhs.uk/symptoms/shortness-of-breath/>
  <https://www.nhs.uk/symptoms/chest-pain/>
- St John Ambulance, *Severe bleeding*, clinically reviewed 2025-04-28 and
  verified 2026-08-16. <https://www.sja.org.uk/first-aid-advice/severe-bleeding/>
  The runtime compatibility ID `NHS_FIRST_AID_HEAVY_BLEEDING` retains an older
  NHS URL that now redirects to St John Ambulance; current attribution is St
  John Ambulance. This safety cross-check is not part of the retrieval corpus.
- World Health Organization, *Suicide: questions and answers*, verified
  2026-08-14. <https://www.who.int/news-room/questions-and-answers/item/suicide>
- DailyMed, isotretinoin medication guide, verified 2026-08-14.
  <https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=72867c88-070f-4608-bfef-cc5225ebce6d>
