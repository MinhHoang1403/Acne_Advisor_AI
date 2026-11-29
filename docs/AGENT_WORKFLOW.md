# Agent Workflow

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

## Request Sequence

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
                Tool->>Reranker: Tri-Channel RRF union + NEXT_CHUNK table neighbors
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
