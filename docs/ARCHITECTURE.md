# Architecture

Acne Advisor AI separates knowledge preparation from online answer generation.

The local Compose stack contains `frontend`, `backend`, `postgres`, `redis`,
`qdrant` and `neo4j`. Nginx serves the production Vite build and proxies browser
`/api/...` requests to `backend:8000`. FastAPI runs one worker with one local BGE
model and a read-only existing Hugging Face cache. Optional CUDA passthrough is
in `docker/compose.gpu.yml`; CPU-only hosts use the base Compose file. Datastore
bind mounts and digests remain unchanged. Only Qdrant readiness gates API startup;
optional history/cache/structural services retain degraded behavior. External
Gemini and optional host Ollama are provider connections, not extra Compose
workers. No ingestion, activation or schema creation runs on application startup.

The API owns client request identity and replay. React persists a pending UUID and
the original pre-submit history for an uncertain retry; PostgreSQL stores the two
UUID5 message identities plus an input hash. The API reads a completed turn before
calling the Agent again, rejects conflicting identity reuse, and locks in-flight
session/request IDs within one process. Replay and optional history/persistence
each have a bounded SQL deadline. This is best-effort when PostgreSQL is down and
does not provide distributed exactly-once execution. Source/citation and medical
decision responsibilities stay in their existing owners.

1. **Knowledge preparation and indexing** owns parsing, normalization, chunking,
   provenance, Dense embeddings, native BM25 documents, EntityCards, and the
   Neo4j taxonomy graph.
2. **The Agentic RAG runtime** reads the validated Qdrant knowledge index through
   an eight-node LangGraph workflow. It does not write to the indexed medical
   knowledge during normal requests.

```text
User -> FastAPI -> LangGraph
                     |
                     +-> narrow source-mapped safety policy / exact cache
                     +-> model-selected typed action
                     +-> retrieve_evidence
                     |      +-> Dense search (Qdrant cosine)
                     |      +-> native BM25 search (Qdrant sparse)
                     |      +-> Neo4j Lexical & Clinical Graph search (fail-open)
                     |      +-> Tri-Channel RRF (1.0 : 1.0 : 1.0)
                     |      +-> local BGE cross-encoder reranking
                     |      +-> whole-chunk provenance packing
                     +-> assess evidence presence and source identity
                     +-> retrieve again when requested (maximum two executions)
                     +-> generate or abstain
                     +-> presentation, provenance, and cache
       -> best-effort PostgreSQL persistence
       -> request-complete observability event
```

The compiled graph topology is:

```text
START -> prepare -> guard -> decide
                           | retrieve -> assess -> decide
                           | generate -> finalize -> END
                           | abstain  -> finalize -> END
                           | finalize -> END
```

`guard` always evaluates deterministic safety before exact-cache lookup. A safety
override or eligible cache hit routes directly to `finalize` and does not call the
decision model, retrieval, reranking, or generation. Every other graph cycle is
bounded by `ActionPolicy`; retrieval can execute at most twice, and all stages
share a finite request deadline.

| Responsibility | Canonical location |
| --- | --- |
| Knowledge compilation and activation | `src/ingestion/`, `scripts/knowledge_build.py`, `scripts/sync_knowledge_graph.py` |
| Tri-Channel Dense + BM25 + GraphRAG + RRF | `src/retrieval/service.py`, `src/retrieval/graph_retriever.py`, `src/retrieval/rrf.py` |
| Neo4j Lexical & Clinical Graph builder | `src/knowledge/lexical_graph.py`, `src/knowledge/graph_index.py`; danh mục facet, tương tác thuốc, cầu nối biệt dược: `data/taxonomy/clinical_graph_catalog.yaml` |
| Local candidate reranking | `src/retrieval/reranker.py` |
| Bounded context packing | `src/retrieval/context_packer.py` |
| LangGraph orchestration and decisions | `src/agent/graph.py`, `src/agent/nodes/workflow.py` |
| Generation and presentation | `src/agent/nodes/reason.py`, `src/agent/nodes/respond.py` |
| Narrow deterministic safety boundaries | `src/agent/safety_policy.py` |
| Structural/provenance verification | `src/quality/answer_verifier.py` |
| Exact normalized answer cache | `src/cache/exact_cache.py` |
| API and persistence | `src/api/`, `src/database/` |

The runtime has one typed evidence tool: `retrieve_evidence`. In Neo4j, the
32 canonical EntityCards remain isolated from the lexical layer, while the 965
`KnowledgeChunk` nodes mirror the exact activated Qdrant chunks (`chunk_id == point_id`)
with source provenance, `NEXT_CHUNK` table adjacency, `MENTIONS_ENTITY`, and
`HAS_CLINICAL_FACET` links. Raw taxonomy metadata never enters the prompt as
standalone medical evidence; only provenance-complete `KnowledgeChunk` records
participate in RRF and BGE reranking.

## Online Runtime Responsibilities

The first `ActionDecision` owns semantic routing and standalone acquisition-query
rewrite. This model output is a strict action object, not an answer or free-form
reasoning channel. Keeping the rewrite is an empirical project decision: a
fixed-input study found that using the normalized user question directly reduced
RRF acquisition recall from `1.00` to `0.95` and removed all required evidence
for one reviewed case. Python `ActionPolicy` owns legal transitions, query novelty,
evidence-ID membership, and attempt limits. An invalid first proposal falls back
to one retrieval with the user's question; later invalid proposals fail closed to
abstention.

Each retrieval executes concurrent Dense, native BM25, and Neo4j Lexical/Clinical
Graph search, Dense/BM25 RRF (`1.0 : 1.0`) with graph-only chunks appended as extra
candidates, local BGE cross-encoder
reranking (augmented with canonical INN active ingredients when commercial brands
are detected; each passage is prefixed with its document title and section path),
and whole-chunk context packing in the order of an RRF over the
cross-encoder rank and the first-stage rank. The first acquisition query is
also its base rerank query. A retry uses the targeted evidence-gap query for both
new acquisition and reranking. Prior and newly acquired candidates are merged,
stable-deduplicated, and the complete union is reranked before packing. The
full-union invariant is retained because an evaluated depth cap discarded a
reviewed required candidate before the reranker could score it.

The BGE owner is one process-wide `CandidateReranker`. The requested production
configuration is CUDA BF16 with current CrossEncoder max-length behavior; the
internal benchmark measured batch 4 while the current default is batch 16
(`RERANKER_BATCH_SIZE`, not re-measured). Unsupported BF16 or CPU execution uses FP32 and records requested and
effective settings. Load, inference, timeout, or runtime failure preserves the
deterministic RRF order; it does not create a second reranking implementation.

The packer consumes the supplied order, keeps chunks whole, deduplicates by stable
identity, preserves provenance, and enforces the configured item and character
budgets. Dropped and not-examined candidates retain explicit reasons. These
limits are resource policies, not medical confidence or relevance thresholds.

`assess` checks only that packed evidence contains non-empty text and a source
identity. The post-retrieval `ActionDecision` separately owns semantic sufficiency,
direct-support evidence IDs, a targeted retry gap, or abstention. Generation sees
the exact bounded packed context through delimited user data and receives its
behavioral policy as a system instruction.

An `abstain` decision always uses the deterministic owned fallback, even when
related provenance-complete evidence exists. Evidence presence does not establish
support for the requested proposition. No answer-model call, retrieved citation
presentation or answer-cache write is permitted on this transition. The
`abstention_policy_version` partitions the pipeline fingerprint from the former
related-context generation behavior. The semantic ActionDecision is unchanged.

Final verification is deliberately structural. It checks requested output shape,
requested-entity scope, citation identifiers, source allowlisting, and provenance.
It does not prove semantic entailment, clinical truth, or general evidence
completeness. Those semantic quality questions belong to the offline evaluation
boundary, not to a hidden runtime verifier model.

## Failure and Fallback Contract

| Failure point | Bounded behavior |
| --- | --- |
| Safety match | Produce the source-mapped system response and bypass cache/model/retrieval/generation. |
| Exact cache unavailable or miss | Continue through the normal graph; cache failure is non-fatal. |
| Invalid ActionDecision output (malformed JSON, schema or policy violation) | Fail closed to abstention within the request budget. |
| ActionDecision provider unavailable (timeout, 429/5xx, quota, network) | Raise the runtime resilience error; the API returns a retryable HTTP 503/504 and persists nothing, the same as a generation provider failure. |
| One retrieval channel fails | Continue with the other channel and record degraded status. The answer is returned but never written to the exact answer cache, so a temporary outage is not served for the whole cache TTL. The same applies when the Neo4j channel is `degraded` or the reranker fell back to RRF order. |
| Both channels fail with retained retry candidates | Rerank and repack retained candidates. |
| Both channels fail without retained candidates | Return a retrieval-owned error/fallback; never invent evidence. |
| BGE load/inference/timeout failure | Preserve deterministic pre-reranker RRF order and record the fallback. |
| No provenance-complete packed evidence | Retry when legally proposed and budget remains; otherwise abstain. |
| Generation provider failure | Use only the configured bounded provider fallback; if every target fails, the API returns a retryable HTTP 503/504 and persists nothing. |
| Retrieval unavailable after the bounded retry, or empty/broken generated draft | Return the owned "temporary technical problem, please retry" fallback, distinct from the "not enough medical evidence" fallback used for a genuine evidence gap. |
| Invalid citation/source mention | Remove the invalid source mention from the presented answer. |
| Blocking generation structure (empty, truncated, incomplete final sentence, empty heading, malformed sentence join) | Replace the draft with the owned safe fallback before presentation. |
| Verifier error (requested-entity omission, off-scope entity, missing provenance) | Keep the answer, mark the report failed, skip the answer-cache write and expose the issue codes in response metadata; the verifier is structural and does not override generation. |
| Cache write or telemetry sink failure | Keep the completed response and report the non-semantic operational failure. |

No fallback changes Qdrant, Neo4j, the active knowledge build, or benchmark truth.

The architecture marker and pipeline fingerprint are computed in
`src/observability/versioning.py`. Their serialized values are cache and
diagnostic compatibility contracts; they do not select alternate runtime
implementations.

The fingerprint includes knowledge, embedding, retrieval, reranker, retry,
packing, decision, generation, safety, verification, and resilience contracts.
It records the configured reranker precision; host-specific effective precision
and fallback reason are runtime telemetry. Exact answer-cache keys additionally
include cache schema/version, exact normalized question, provider, and model.

The FastAPI boundary creates one opaque UUID `request_id` before invoking the
Agent. The same identity is retained in Agent state, retrieval/generation
diagnostics, safe database metadata, the HTTP response metadata, and the final
observability event. Request-complete telemetry is emitted only after Agent and
best-effort persistence timings are available. Telemetry construction and sink
failures remain non-fatal to the chat response.

When a client supplies that UUID again for the same canonical request, database
persistence derives stable user/assistant message IDs and replays the existing
logical turn instead of duplicating it. Different request IDs keep identical
text as distinct legitimate turns. The frontend reconciles server and local
history by message ID, preserving an unsynchronized local tail across refreshes
without merging repeated text or leaking state across a new chat/session switch.

## Package Boundaries

| Package | Current responsibility |
| --- | --- |
| `src/ingestion` | content-addressed knowledge compilation and controlled activation; admin document library jobs (`library.py`) |
| `src/knowledge` | taxonomy identities, EntityCards, and deterministic graph build |
| `src/retrieval` | source-evidence retrieval, local reranking, and context packing |
| `src/agent` | state graph, action decisions, generation, safety, and presentation |
| `src/quality` | structural/provenance verification and safe fallback contracts |
| `src/integrations` | external generation and embedding provider adapters |
| `src/api` | HTTP boundary, dependency preflight, auth and admin routes |
| `src/auth` | Google OIDC sign-in, session/guest cookies, CSRF, guest quotas, owner/admin/user roles |
| `src/cache`, `src/database` | answer cache and application storage adapters |

## Lifecycle and Evaluation Boundary

FastAPI startup preloads the process-wide reranker. Shutdown closes its executor,
shared Qdrant/Redis clients, SQL engine and the optional Langfuse sink.
Qdrant, embedding, and the configured generation
provider are core preflight dependencies. PostgreSQL, Redis, and Neo4j are
reported separately and are optional for the online grounding core; Ollama is
required only when configured as primary or required fallback.

Formal evaluation runs outside the request graph. It may score captured system
outputs, retrieved evidence, citations, latency, fallback accounting, and semantic
quality, but it cannot change runtime state, source labels, or benchmark truth.
Deterministic checks remain authoritative for safety outcomes, evidence-gap
classification, citation IDs, provenance, pipeline identity, retry accounting,
provider/fallback identity, latency, and runtime errors. Quantitative RAG
evaluation uses RAGAS (`evaluation/`, one command `python -m evaluation.run_all`; retrieval ablation
runs separately with `--stages ablation`) with one fixed, independent NVIDIA NIM judge
(`nvidia/nemotron-3.5-super-vl-120b-a12b`); historical research studies are kept at Git tag `research-archive`.

PostgreSQL stores accounts, roles, sessions, guest quotas and chat history, Redis stores versioned eligible answers,
Qdrant serves read-only Dense + BM25 runtime evidence, and Neo4j serves both the
canonical structural graph (32 entities / 27 edges) and the synchronized lexical
chunk graph (`KnowledgeChunk`, `ClinicalFacet`, `NEXT_CHUNK`). Every Neo4j candidate
maps 1-to-1 to a provenance-verified source chunk (`chunk_id`). Redis uses exact
normalized question identity plus provider, model, pipeline fingerprint, and cache
version; it performs no semantic lookup.

## Application Boundary

`src/api/chat_routes.py::chat_endpoint` (`POST /chat`) and `chat_stream_endpoint`
(`POST /chat/stream` SSE) are the primary HTTP entrypoints and call
`src/agent/graph.py::run_clinical_agent` directly through a shared turn-locking
execution helper. Retrieval, context packing, prompt assembly, and provider
dispatch remain internal Python calls; there is no separate project-internal
context service. `src/api/app.py` only builds the FastAPI app (CORS, lifecycle,
`/live`, `/ready`, `/health`, `/models`, diagnostic `/retrieve`) and mounts the
routers: `chat_routes` (chat turns), `session_routes` (chat history),
`auth_routes` (Google login) and `admin_routes` (admin console).

The React client starts at `src/frontend/src/main.jsx`. `App.jsx::sendQuestion`
calls `chatApi.js::streamChatMessage` (falling back seamlessly to `sendChatMessage`
when SSE is unavailable), renders live stage progress and `requestAnimationFrame`-batched
token deltas, and finalizes session state from `ChatResponse` only after backend
verification completes. `ChatWindow.jsx` and `ChatMessage.jsx` render answers and
source labels. Provider credentials remain backend-only.

`src/api/admin_routes.py` (`/admin/users`, `/admin/knowledge`) is the only path that
changes the knowledge base at runtime. Document changes run one at a time as a
subprocess job (`python -m src.ingestion.library`): back up, rebuild a new
content-addressed build, activate it through the same validation as
`knowledge_build.py`, and roll back to the previous build on any failure. Original
sources are read-only; removing every uploaded document reactivates the original
build byte-for-byte. Details: [AUTH.md](AUTH.md) §9, [OPERATIONS.md](OPERATIONS.md).

Generation sends policy through the provider's system-instruction field. The
question, bounded history, source allowlist, and exact packed evidence remain
inside delimited user data. Presentation code does not contain a normal medical
answer table, and the verifier does not judge ordinary medical truth.

## Accepted Limitations

- BF16 quality and latency evidence applies to the measured GPU/library/model-cache
  environment; truthful FP32/RRF fallbacks remain required.
- The validated retry improvement is narrow: one of six reviewed evidence items
  became packed on the fixed retry study. It is not a universal quality claim.
- The decision model sees the full bounded packed evidence in the normal runtime;
  the compatibility path without `PackedContext` has a separate item limit.
- Context budgets are versioned engineering policies, not proven optimal values.
- Neo4j is an optional fail-open retrieval channel; its unavailability degrades
  cleanly to Qdrant Dense + BM25 without removing activated Qdrant evidence.
- Chat history is owned per Google account (`chat_sessions.owner_user_id`); every
  history query filters by the caller's server-side session (see `docs/AUTH.md`).

Users sign in with Google (OpenID Connect authorization code flow with PKCE,
server-verified ID token); guests get a server-enforced question quota and no
persisted history. Chat history routes require a signed-in session and are
scoped to the owning account; state-changing requests require a custom CSRF
header and an allowed Origin. A public deployment still requires TLS, a real
domain for the OAuth redirect URI and operational hardening (`docs/AUTH.md`).

## Agent Workflow

`build_clinical_graph()` in `src/agent/graph.py` compiles the production
LangGraph `StateGraph`. The eight semantic nodes are:

```text
START -> prepare -> guard -> decide
                           | retrieve -> assess -> decide
                           | generate -> finalize -> END
                           | abstain  -> finalize -> END
                           | finalize -> END
```

`decide` is a genuine model action boundary. Except for deterministic terminal
routing after a safety override or exact-cache hit, it asks the configured LLM
for strict JSON matching `AgentDecision`. The allowed semantic actions are
`retrieve`, `retry`, `generate`, and `abstain`; the schema cannot carry medical
facts or free-form reasoning. Invalid output, impossible transitions, repeated
queries, or exhausted attempts fail closed to abstention. Formatting and
whitespace normalization are not agent actions.

One deterministic shortcut sits in front of the post-retrieval decision: after
the first retrieval, the evidence gate (`src/agent/evidence_gate.py`) routes
straight to `generate` without an LLM call when every packed chunk has a
cross-encoder score, the best score is at least 0.72 and every active ingredient
or brand named in the question appears in the packed context. Otherwise the LLM
decision runs unchanged. The gate never abstains or retries by itself; the
threshold and its calibration are in `docs/METHODS_AND_FORMULAS.md`.

Semantic abstention keeps two meanings separate: `out_of_scope` is reserved
for questions unrelated to acne or related skincare, while `evidence_gap`
means an in-scope request could not be supported at the requested specificity.
Infrastructure failures are never presented as missing medical knowledge. A
model provider that does not respond (timeout, HTTP 429/5xx, quota, network) at
either the action-decision or the generation step raises a runtime resilience
error, which the API maps to a retryable HTTP 503/504; nothing is persisted.
Retrieval outages that survive the bounded retry, and generated drafts that are
empty or structurally broken, return the owned "temporary technical problem,
please retry" fallback. Only a genuine `evidence_gap` returns the
"not enough medical evidence" fallback. Malformed action JSON from a responding
model still fails closed to abstention.

`retrieve` calls the typed `retrieve_evidence` tool. `assess` proves only that at
least one item has non-empty text and source identity. It does not prove medical
relevance, completeness, or claim entailment. `retrieve` is legal only for the
first evidence acquisition at attempt zero; `retry` is legal only after one
retrieval and requires a query that differs after normalized lexical comparison
unless the prior failure is recoverable. A request may execute the retrieval tool at most twice. Once the
counter reaches two, both `retrieve` and `retry` fail closed to abstention;
generation remains legal only with provenance-complete evidence.

Safety remains deterministic and outside optional tool choice. Generation may
use provider fallback, but the final node still applies structural/provenance
verification, source validation, presentation, cache eligibility, and sanitized
observability.

### Request Sequence

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI
    participant Agent as LangGraph
    participant Cache as Redis
    participant Tool as retrieve_evidence
    participant Qdrant
    participant Neo4j as Neo4j GraphRAG
    participant Reranker as Local BGE reranker
    participant LLM as Gemini/Ollama

    User->>API: POST /chat or /chat/stream (SSE)
    API->>Agent: validated state and history
    Agent->>Agent: prepare and narrow safety check
    Agent->>Agent: deterministic safety before cache
    alt safety override
        Agent->>Agent: finalize source-mapped system response
    else no safety override
        Agent->>Cache: exact versioned cache lookup
        alt eligible cache hit
            Cache-->>Agent: grounded cached answer
        else cache miss
            Agent->>LLM: select initial typed action
            LLM-->>Agent: retrieve or abstain
            opt retrieve selected
                Agent->>Tool: retrieve source evidence with attempt-scoped query
                par Qdrant & Neo4j channels
                    Tool->>Qdrant: Dense and native BM25 queries
                    Qdrant-->>Tool: ranked source chunks
                and
                    Tool->>Neo4j: Lexical + Clinical Facet graph query (fail-open)
                    Neo4j-->>Tool: graph-anchored source chunks
                end
                Tool->>Reranker: Tri-Channel RRF union
                Reranker-->>Tool: reranked candidates or deterministic RRF fallback
                Tool-->>Agent: whole-chunk bounded provenance
                Agent->>Agent: assess evidence
                Agent->>LLM: select post-retrieval action
                LLM-->>Agent: retry, generate, or abstain
            end
            opt generate selected with usable evidence
                Agent->>LLM: system policy + user data + bounded source evidence
                LLM-->>Agent: draft answer
            end
            Agent->>Agent: verify, format, finalize
            Agent->>Cache: store only when eligible
        end
    end
    Agent-->>API: answer, sources, sanitized metadata
    API-->>User: UTF-8 JSON
```

The graph schema is `ClinicalState` in `src/agent/state.py` with 75 fields.
`src/agent/nodes/workflow.py` owns all eight semantic node functions and routing
decisions; support modules do not create hidden graph actions.

On the first retrieval, the pre-decision acquisition query is also the rerank
query. On a retry, the targeted evidence-gap query is used for both new
acquisition and reranking the full retained-plus-acquired candidate union. The
union is stable-deduplicated before reranking and packed again from the resulting
order. Previously acquired candidates are therefore not discarded merely because
the new acquisition succeeds.

Normal medical meaning follows `retrieved evidence -> LLM synthesis -> narrow
presentation/provenance processing`. Deterministic Python may replace content
only for the documented safety/failsafe paths in [Safety](SAFETY.md).

## Knowledge Preparation and Indexing

The canonical pipeline is implemented under `src/ingestion/` and exposed by
`scripts/knowledge_build.py` through the `build`, `validate`, and `status` commands. The
current validated build is recorded in `data/knowledge_build_manifest.json` as
`4ebb569e53c6117ca1b5` (rebuilt on Qdrant 1.20.3 from the same sources as
`7f5511b8dda3979a5552`, with identical chunk IDs and retrieval results): one unified curated source package (`Acne_data_source.json`,
covering 53 medical sources), 965 knowledge chunks, 32 EntityCards, and
a Neo4j graph with 32 nodes and 27 relationships.

### NICE Source Provenance

The NICE-derived snapshot was acquired through a text-rendering transport. Its
represented date is 2026-08-03, while official NICE NG198 metadata reports
2026-04-30. A complete replacement from the official source was not available
through the supported acquisition routes. The snapshot remains part of the
project's research corpus, but the project does not claim that it is a fully
verified current official version.

This disclosure does not alter source identity, build identity, Qdrant, Neo4j,
or any indexed artifact. Replacing the snapshot requires a controlled knowledge
migration with new provenance and a new build identity.

```text
data/sources/manifest.yaml
  -> content-addressed parsing
  -> conservative normalization
  -> structure-aware chunks (2400 Unicode characters, no overlap)
  -> proof-based artifact filtering and exact deduplication
  -> portable provenance
  -> Gemini Embedding 2 Dense vectors + Qdrant-native BM25 documents
  -> versioned Qdrant knowledge/entity candidates
  -> deterministic source-backed Neo4j graph
  -> layered validation and content-derived build manifest
  -> rollback-guarded alias cutover
```

| Responsibility | Code |
| --- | --- |
| Source identity and verification | `src/ingestion/source_manifest.py` |
| Parsed artifact cache | `src/ingestion/parser.py` |
| Normalization | `src/ingestion/normalization.py` |
| Chunking | `src/ingestion/chunking.py` |
| Filtering | `src/ingestion/filtering.py` |
| Provenance identities | `src/ingestion/provenance.py` |
| Dense embedding/cache | `src/ingestion/embedding.py` |
| Native BM25 contract | `src/ingestion/bm25.py` |
| Candidate indexing and cutover | `src/ingestion/index.py`, `pipeline.py` |
| Taxonomy, EntityCards, and graph | `src/knowledge/` |
| Layered validation and manifest | `src/ingestion/validation.py`, `manifest.py` |

Unchanged parsing and embedding outputs are reused through strict content and
contract identity. Structural output is deterministic. Provider vectors are
cached and validated, but floating-point provider output is not claimed to be
bitwise reproducible. LLM semantic graph extraction is not part of the current
pipeline.

The maintained sequence source is
[`docs/diagrams/knowledge-foundation.mmd`](diagrams/knowledge-foundation.mmd).
The diagram describes the current knowledge-build workflow.

### Build Contracts

- four-source registry with SHA-256 content identity;
- conservative Unicode normalization;
- structure-aware blocks, list lead-ins, and table rows capped at 2400 Unicode
  characters with zero overlap;
- proof-based filtering, exact deduplication, and complete provenance;
- Gemini Embedding 2, 3072 dimensions, cosine distance, no task type, document
  text `title: {title} | text: {content}`, and query text
  `task: question answering | query: {content}`;
- Qdrant-native BM25 with tokenizer `word`, lowercase and ASCII folding enabled,
  using the parameters in
  [Methods and Formulas](METHODS_AND_FORMULAS.md);
- source-backed taxonomy, 32 EntityCards, and a deterministic 32/27 graph;
- logical aliases `acne_knowledge` and `acne_entities`.

### Change Control

Normal runtime development reuses the current indexed build. A new build is
appropriate for a confirmed implementation defect, corrupt or lost datastore,
materially updated authoritative source, provider incompatibility, or approved
research revision. Candidate indexes are built in parallel, native Qdrant
snapshots and a Neo4j cold backup are preserved, layered validation is required,
and alias cutover remains guarded.
