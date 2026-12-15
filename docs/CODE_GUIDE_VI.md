# Hướng dẫn đọc mã nguồn Acne Advisor AI

Tài liệu này giúp người bảo trì tìm đúng module owner trước khi thay đổi hệ thống.
Nó mô tả source code hiện tại; các identifier, API và environment variable vẫn
dùng tên tiếng Anh như trong code.

## Luồng request chính

1. Frontend gửi `POST /chat/stream` (SSE thời gian thực, tự fallback sang `POST /chat`) qua
   [`src/frontend/src/api/chatApi.js`](../src/frontend/src/api/chatApi.js).
2. [`src/api/chat_routes.py`](../src/api/chat_routes.py) kiểm input, khóa chống gửi trùng, gọi
   LangGraph Agent và map lỗi runtime sang HTTP/SSE response. [`src/api/app.py`](../src/api/app.py)
   chỉ khởi tạo app, health/models và gắn các router.
3. [`src/agent/graph.py`](../src/agent/graph.py) chạy workflow tám node với một
   deadline dùng chung.
4. [`src/agent/action_decision.py`](../src/agent/action_decision.py) yêu cầu model
   chọn action; Python kiểm schema, state và giới hạn retrieval.
5. [`src/retrieval/service.py`](../src/retrieval/service.py) chạy Dense, BM25 và
   Neo4j GraphRAG song song, hợp nhất Dense/BM25 bằng RRF rồi nối thêm ứng viên chỉ Graph tìm thấy, rerank bằng BGE, hợp nhất thứ hạng rerank với thứ hạng RRF ban đầu rồi đóng gói context theo thứ tự đó.
6. [`src/agent/nodes/reason.py`](../src/agent/nodes/reason.py) xây prompt từ packed
   evidence và gọi LLM provider để sinh draft.
7. Response đi qua presentation, source validation, verifier kỹ thuật, exact cache
   và observability trước khi API trả về frontend.

## Bản đồ source

| Khu vực | Module chính | Trách nhiệm | Không chịu trách nhiệm |
| --- | --- | --- | --- |
| Knowledge preparation | `src/ingestion/parser.py`, `chunking.py`, `filtering.py`, `provenance.py` | Parse source, chia chunk, lọc proof và tạo identity | Không search khi user hỏi |
| Embedding/indexing | `src/ingestion/embedding.py`, `index.py`, `bm25.py` | Gọi embedding provider, cấu hình/tạo Qdrant candidates | Không tự chạy cosine/BM25 search engine |
| Build orchestration | `src/ingestion/pipeline.py`, `scripts/knowledge_build.py` | Prepare, validate, build và activate có kiểm soát | Không thuộc normal API request path |
| Retrieval | `src/database/vector_store.py`, `src/retrieval/service.py`, `graph_retriever.py` | Gọi song song Dense/BM25 (Qdrant) và Graph (Neo4j), quản lý timeout/degraded status | Không sinh answer hoặc xác minh y khoa |
| Fusion/rerank/context | `src/retrieval/rrf.py`, `reranker.py`, `context_packer.py` | Fuse rank, local cross-encoder rerank, dedupe identity và áp resource budget | Không xem reranker score là truth/confidence |
| Agent | `src/agent/graph.py`, `action_decision.py`, `state.py` | Topology, semantic action và state contract | Model không tự thực thi transition |
| Safety | `src/agent/safety_policy.py`, `semantic_signals.py` | Mười override deterministic, hẹp, source-mapped, xếp theo mức nghiêm trọng | Không phải classifier/chẩn đoán tổng quát |
| Generation | `src/agent/nodes/reason.py`, `agent/prompts/medical_answer.py` | Xây prompt và gọi LLM từ evidence | Không search/rerank lại context |
| Presentation | `src/agent/nodes/respond.py`, `answer_formatting.py`, `source_presentation.py` | Format answer và giới hạn source mention | Không chứng minh claim đúng |
| Verification | `src/quality/answer_verifier.py` | Kiểm cấu trúc và provenance identity | Không kiểm clinical truth/entailment |
| Cache | `src/agent/nodes/cache.py`, `src/cache/exact_cache.py` | Exact normalized Redis cache có version identity | Không tìm câu hỏi gần nghĩa |
| Resilience | `src/resilience/` | Deadline, timeout, retry và error classification | Không quyết định provider content |
| Provider adapters | `src/integrations/google_genai.py`, `src/agent/llm/` | Đóng gói SDK/HTTP contract | Provider mới thực thi model inference |
| Persistence | `src/database/connection.py`, `repositories/chat_history.py` | PostgreSQL session/transaction và chat SQL | Không lưu knowledge vectors |
| Structural & Lexical Graph | `src/knowledge/`, `src/retrieval/graph_retriever.py`, Neo4j | EntityCards (32 nút chuẩn) + đồ thị từ vựng/lâm sàng 965 đoạn đồng bộ 1-1 từ Qdrant (fail-open) | Không dùng metadata rời chưa kiểm chứng làm bằng chứng y khoa |
| Auth & phân quyền | `src/auth/`, `src/api/auth_routes.py`, `src/api/local_auth_routes.py`, `repositories/auth.py` | Đăng nhập Google OIDC và tài khoản riêng, cookie phiên, CSRF, hạn mức khách, vai trò owner/admin/user | Mật khẩu chỉ lưu dạng băm Argon2id (`src/auth/passwords.py`); tài khoản riêng không được làm admin; không tin vai trò do client gửi |
| Trang quản trị | `src/api/admin_routes.py`, `src/ingestion/library.py` | Quản lý tài khoản; nạp/sửa/xóa tài liệu bằng job nền: build kho mới, kiểm tra rồi mới chuyển, lỗi thì khôi phục kho cũ | Không cho sửa/xóa tài liệu gốc; không đổi build khi kiểm tra thất bại |
| API | `src/api/app.py` (khởi tạo, health, models), `chat_routes.py` (hỏi đáp, SSE, lưu lịch sử), `session_routes.py` (đọc/đổi tên/ẩn/xóa đoạn chat) | HTTP validation, orchestration boundary, response metadata | Không sở hữu retrieval/generation algorithms |
| Frontend | `src/frontend/src/App.jsx`, `api/chatApi.js`, `api/adminApi.js`, `components/` (gồm `AdminConsole.jsx`, `KnowledgeLibrary.jsx`) | Session UI, request lifecycle và rendering | Không đánh giá safety/evidence |
| Operator scripts | `scripts/check_reproducible_environment.py`, `init_*`, `knowledge_build.py`, `sync_knowledge_graph.py`, `clear_redis_cache.py`, `lock_answer_sources.py` | Kiểm tra môi trường, khởi tạo schema, build tri thức | Chỉ thay đổi dữ liệu khi script init/build được gọi rõ ràng |

## Knowledge preparation và indexing

### Parse, chunk và provenance

`parser.py` đọc Markdown/JSON trực tiếp và dùng LlamaParse cho PDF. Parsed cache
được nhận diện bằng content/contract identity. `chunking.py` ưu tiên ranh giới cấu
trúc và giới hạn 2400 Unicode characters, overlap bằng 0. Đây là engineering
contract của build, không phải kích thước tối ưu cho mọi corpus.

`provenance.py` nối các identity:

```text
source file -> document_id -> record_id -> chunk_id -> Qdrant point UUID
```

Hash/fingerprint làm output deterministic và phát hiện input thay đổi. Provenance
chỉ trả lời "dữ liệu đến từ đâu", không chứng minh nội dung nguồn đúng hay đủ.

### Dense embedding

Project gọi `models/gemini-embedding-2` qua Google GenAI adapter. Google provider
tạo vector; project kiểm số vector và dimension. Khi query runtime:

```text
query text -> Gemini embedding provider -> 3072-D vector
           -> Qdrant cosine search -> ranked Dense candidates
```

Qdrant mới thực thi cosine search trên vectors đã index. Muốn đổi model/dimension
phải xem đồng thời embedding/index compatibility; không chỉ sửa một constant.
Gemini Embedding 2 không nhận `task_type`; tài liệu provider khuyến nghị đưa chỉ
dẫn tác vụ vào text. Build hiện tại (contract
`google_gemini_embedding_2_qa_instruction_3072_cosine`) embed document dạng
`title: {title} | text: {content}` và query dạng
`task: question answering | query: {content}` (`src/ingestion/embedding.py`,
ghi trong `contracts.embedding` của build manifest). Đổi format phía document
đòi hỏi re-embed/reindex toàn bộ.

### BM25

[`src/ingestion/bm25.py`](../src/ingestion/bm25.py) có ba lớp trách nhiệm:

- Project khai báo `k1`, `b`, `avg_len`, tokenizer/language và document/query
  contract gửi cho Qdrant.
- Qdrant tạo sparse representation, lưu sparse vector, tính collection-side IDF
  và thực thi BM25 search.
- `reference_bm25_score()` là phép tính Python cho unit test/reference; user
  retrieval không gọi hàm này.

Với term `t`, document `D` và corpus có `N` documents:

```text
IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

score(t,D) = IDF(t) * tf(t,D) * (k1 + 1)
             / (tf(t,D) + k1 * (1 - b + b * |D| / avgdl))
```

- `df(t)`: số document chứa `t`.
- `tf(t,D)`: số lần `t` xuất hiện trong `D`.
- `|D|`, `avgdl`: độ dài document và độ dài trung bình.
- `k1`: điều khiển TF saturation.
- `b`: điều khiển document-length normalization.

Trong build hiện tại, `avg_len=256` là configured provider/index baseline, không
phải phép đo được tuyên bố là true corpus average hay giá trị đã chứng minh tối ưu.

## Retrieval runtime

Dense, BM25 và Graph (Neo4j) chạy đồng thời với timeout độc lập (20 s cho Qdrant,
8 s cho Neo4j). Một channel lỗi không xóa evidence đã nhận từ channel còn lại;
status trở thành `degraded_dense`/`degraded_bm25` (Graph lỗi được ghi trong
trace). Câu trả lời dựng khi có channel hoặc reranker suy giảm không được ghi
exact cache. Các raw score có thang đo khác nhau nên không được cộng trực tiếp.

### Reciprocal Rank Fusion

RRF dùng one-indexed rank:

```text
RRF(d) = sum_r weight_r / (k + rank_r(d))
```

Trong code, `rank_r(d)` là vị trí của candidate `d` trong channel `r`, `weight_r`
là channel weight và `k=60` làm giảm ảnh hưởng của chênh lệch rank tuyệt đối.
Candidate xuất hiện ở cả Dense và BM25 nhận hai contribution. `k` là engineering
parameter, không phải relevance hay medical-confidence threshold.

`reranker.py` dùng local `BAAI/bge-reranker-v2-m3` cross-encoder để sắp thứ tự
candidate sau RRF; mỗi đoạn được gắn tên tài liệu và mục ở đầu (`rerank_passage`) vì nhiều chunk không tự nhắc lại chủ đề. Raw score chỉ là ranking signal, không phải probability hay
medical confidence; operational failure giữ deterministic pre-reranker order.
Lúc khởi động, backend nạp model và chạy một lượt suy luận mẫu (warm-up) để request
đầu tiên không trả chi phí khởi tạo CUDA; `/health` → `checks.reranker` báo thiết
bị/độ chính xác đang chạy thật (`degraded` khi không chạy được trên GPU yêu cầu).

`context_packer.py` giữ thứ tự candidate sau bước rerank (hoặc fallback order),
dedupe bằng stable item identity và áp `max_items`/`max_chars`. Packer không quyết
định item nào là "sự thật". Packed context chính là bounded evidence được gửi tới
generation.

## Agent, safety và generation

Model trong `action_decision.py` chọn semantics của một action:

- `retrieve`: lấy evidence lần đầu.
- `retry`: lấy evidence lần sau bằng query khác.
- `generate`: sinh answer khi evidence có thể dùng.
- `abstain`: không tiếp tục khi thiếu evidence hoặc không thể xử lý an toàn.

Python parse strict JSON rồi kiểm action có hợp lệ với state hay không. Chỉ có tối
đa hai retrieval executions; action sai schema/state fail closed thành `abstain`.
Model không thể tự thêm node, chạy tool hoặc vượt budget. Provider không phản hồi
(timeout, 429/5xx, hết quota) ở bước chọn action hay bước sinh đều trả HTTP 503/504
để người dùng thử lại, không bị đổi thành câu "chưa đủ cơ sở y khoa".

`assess_evidence_node` chỉ kiểm item có text và source identity. Presence và
provenance không đồng nghĩa semantic sufficiency, entailment hay medical truth.
Safety policy cũng cố ý hẹp: ngoài inventory deterministic, Agent xử lý semantics
từ source evidence và model synthesis.

## Cache, version và resilience

Exact cache key dựa trên:

```text
SHA256(cache schema | answer version | pipeline fingerprint |
       normalized question | provider | model)
```

Question chỉ được chuẩn hóa case/dấu câu/whitespace rồi exact-match. Không có
embedding similarity. Pipeline fingerprint là 24 hex characters đầu của SHA-256
trên canonical, secret-free JSON manifest; nó phân vùng cache khi contract đổi,
không phải security signature.

Retry delay dùng exponential backoff có cap và jitter:

```text
base(i)  = base_delay * 2^(max(0, i - 1))
capped   = min(base(i), max_delay)
delay(i) = min(capped + U(0, capped * jitter_ratio), max_delay)
```

Mỗi stage dùng `effective_timeout = min(configured_timeout, remaining_deadline)`.
Retry và provider fallback tiếp tục dùng phần deadline còn lại, không khởi tạo lại
tổng thời gian request. Đây là resource policy, không phải confidence formula.

## Structural knowledge và verifier

Taxonomy normalizer và 32 EntityCards chuẩn trong Neo4j được tách biệt nhãn với tầng
đồ thị từ vựng (`KnowledgeChunk`, `ClinicalFacet`, `NEXT_CHUNK`). Kênh GraphRAG
chỉ trả về các đoạn văn bản nguồn đã kiểm duyệt đồng bộ 1-1 với Qdrant (`chunk_id == point_id`),
đi qua Tri-Channel RRF và BGE reranker; hệ thống không bao giờ đưa siêu dữ liệu
taxonomy thô chưa có văn bản nguồn vào làm bằng chứng trả lời.

Answer verifier kiểm Markdown/presentation contract và packed evidence identity.
Nó không so từng claim với source, không làm clinical review và không thể chứng
nhận answer đúng y khoa.

## Frontend và persistence

`App.jsx` sở hữu session state, health loop và request-in-flight guard. `chatApi.js`
sở hữu HTTP timeout/error mapping. `ChatMessage.jsx` chỉ render answer, display
source metadata và badge; raw source IDs vẫn nằm trong response data.

Frontend giữ localStorage để hoạt động khi backend chưa reachable, sau đó đồng bộ
session summaries/messages với PostgreSQL. Repository dùng bind parameters và
message ID để tránh insert lặp; transaction commit/rollback thuộc session owner.

## Muốn thay đổi chức năng thì đọc ở đâu

| Nhu cầu | Bắt đầu tại | Cần kiểm tra cùng |
| --- | --- | --- |
| Đổi BM25 config | `src/ingestion/bm25.py` | index rebuild contract, Qdrant collection |
| Đổi Dense model/dimension | `src/ingestion/embedding.py`, `src/database/vector_store.py` | Google adapter, Qdrant vector config |
| Đổi RRF `k`/weights | `src/retrieval/rrf.py` | version manifest, retrieval tests |
| Đổi candidate/context limits | `src/retrieval/service.py`, `context_packer.py` | prompt budget, version manifest |
| Đổi Agent actions | `src/agent/action_decision.py` | state contract, graph routes, tests |
| Đổi graph topology | `src/agent/graph.py` | workflow nodes, bounded loop invariants |
| Thêm safety override | `src/agent/safety_policy.py` | source mapping, positive/negative tests |
| Đổi generation instructions | `src/agent/prompts/medical_answer.py` | prompt budget, answer contract tests |
| Đổi presentation/source rules | `src/agent/answer_formatting.py`, `source_presentation.py` | frontend rendering, verifier tests |
| Đổi exact cache identity | `src/cache/exact_cache.py` | versioning, cache nodes, Redis inspection |
| Đổi retry/timeout | `src/resilience/` | provider adapter, total deadline tests |
| Đổi chunking | `src/ingestion/chunking.py` | build identity, provenance, reindex plan |
| Đổi API contract | `src/api/schemas.py`, `chat_routes.py`, `session_routes.py` | Pydantic models, frontend `chatApi.js` |
| Đổi chat persistence | `src/database/repositories/chat_history.py` | schema initializer, API endpoints |
| Đổi frontend request lifecycle | `src/frontend/src/App.jsx` | connectivity, chat API tests |

## Runtime-consumed strings

Không dịch hoặc sửa tùy tiện các nội dung sau vì framework/model/API có thể dùng
trực tiếp:

- Docstring của LangChain `retrieve_evidence` tool.
- System/user prompts và action-selection instruction.
- FastAPI route docstrings/OpenAPI descriptions.
- Pydantic field descriptions và model-facing schemas.
- Safety/fallback response text, API error/status strings.
- Cache/version/build/source/model identifiers và persisted metadata keys.

Tài liệu phương pháp và parameter đầy đủ nằm tại
[`METHODS_AND_FORMULAS.md`](METHODS_AND_FORMULAS.md). Mapping từ phương pháp tới
code owner, nguồn, classification và limitation nằm tại
[`METHODS_AND_FORMULAS.md`](METHODS_AND_FORMULAS.md). Quy trình vận hành nằm tại
[`OPERATIONS.md`](OPERATIONS.md).
