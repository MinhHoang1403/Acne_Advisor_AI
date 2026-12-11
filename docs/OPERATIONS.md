# Operations

## Install

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip==26.1.2
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Keep secrets only in `.env`. For host development, start just the pinned datastores:

```powershell
docker compose up -d --pull never --no-build postgres redis qdrant neo4j
docker compose ps
```

Only on a genuinely new, empty PostgreSQL installation, initialize SQL explicitly:

```powershell
.\.venv\Scripts\python.exe scripts\init_schema.py
.\.venv\Scripts\python.exe scripts\init_chat_schema.py
```

`init_chat_schema.py` is idempotent and also creates the auth tables (`app_users`,
`auth_sessions`, `guest_visitors`, `guest_ip_usage`), `chat_sessions.owner_user_id` and
`answer_feedback` (👍/👎 của tài khoản đăng nhập, xóa theo câu trả lời bằng `ON DELETE CASCADE`).
Run it once after upgrading an existing database. Legacy chats without an owner
stay hidden until assigned with `--assign-legacy-to <email>` (see `docs/AUTH.md`).

## Docker Full Stack

The canonical Compose project remains `acne-agent-system`. It manages six services
without changing any existing database image digest or bind mount. The backend
image contains the API and immutable knowledge metadata, never the corpus,
datastores, credentials, model weights or Git history. `requirements-runtime.txt`
is the Linux API dependency closure constrained by the existing development lock;
it excludes ingestion/evaluator/test tools. Torch's pinned Linux wheels supply CUDA
13.0 libraries. Regenerate this lock only deliberately with the command in its header.

The existing complete BGE Hugging Face hub cache is mounted read-only at
`/models/hub`. Set `HF_MODEL_CACHE_PATH` to an existing absolute directory on a
different machine; missing paths fail rather than creating an empty cache. No
startup model download, schema migration, parsing, embedding or activation runs.

```powershell
docker compose config --quiet
docker compose build backend frontend
# This NVIDIA/WSL 2 machine: one API worker, one BGE model, CUDA/BF16 when supported.
docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d
docker compose ps
docker compose logs --tail 100 backend frontend
docker stats --no-stream
Invoke-RestMethod http://127.0.0.1:8088/api/health
Invoke-RestMethod http://127.0.0.1:8088/api/ready
# Graceful stop, preserving all bind-mounted database data:
docker compose stop
```

CPU-only hosts use `docker compose up -d` without the GPU override. The configured
CUDA scorer reports its CPU/FP32 fallback when CUDA is unavailable; explicitly set
`RERANKER_DEVICE=cpu` if CPU operation is intended.

On a GPU host, forgetting the override is silent at the API level: measured in the
backend container on 2026-11-29, the CPU/FP32 BGE reranker exceeded its 8 s timeout
on every request, so all answers used plain RRF order and each request waited the
full 8 s. Set `COMPOSE_FILE=docker-compose.yml;docker/compose.gpu.yml` in `.env`
(use `:` instead of `;` on Linux/macOS) so every `docker compose` command includes
the GPU file, and check `/health` → `checks.reranker`: `ok` means the model is on
the requested device, `degraded` shows the effective device and fallback reason.
At startup the backend runs one warm-up inference so the first user request does
not pay CUDA initialisation (previously the first two requests timed out). Do not raise API worker count:
each additional process would duplicate model memory and bypass process-local locks.

| Service | Host loopback port | Internal address |
| --- | --- | --- |
| UI / Nginx | 8088 (`FRONTEND_PORT`) | frontend:8080 |
| FastAPI | 8000 (`BACKEND_PORT`) | backend:8000 |
| PostgreSQL | existing 5433 | postgres:5432 |
| Redis | existing 6379 | redis:6379 |
| Qdrant | existing 6333 / 6334 | qdrant:6333 |
| Neo4j | existing 7474 / 7687 | neo4j:7687 |

The browser calls relative `/api/...`; Nginx strips `/api` and resolves `backend`
through Docker DNS, including after backend recreation. Proxy read timeout is
220 seconds between the 210-second Agent budget and 225-second browser deadline.
It forwards error statuses and never automatically retries POSTs. Host Vite/API
development retains `VITE_API_URL=http://127.0.0.1:8000` and
`scripts/start_local_dev.ps1` starts the four datastores plus the host Python API
and Vite frontend. Stop Docker FE/BE first when using the same host API port, or
use `-ApiPort 8001`; the launcher passes that URL to Vite. A compatible existing
API/frontend is reused. Logs and process identities are written under
`logs/local-dev/`, and cold API startup has a configurable 240-second budget.

`/live` proves only API process liveness. `/health` reports detailed dependency and
configuration state; `/ready` returns 503 when required core checks fail. No health
probe calls paid providers. A configured Gemini key does not prove live generation.
Redis, PostgreSQL and Neo4j retain their optional runtime role. Only healthy Qdrant
gates backend startup. Qdrant uses the pinned image's bash HTTP `/readyz` probe;
neither curl nor wget is assumed. Nginx `/healthz` proves static serving only; use
`/api/ready` to inspect the application behind it. Unhealthy status alone does not
make Compose restart a container, and provider faults must not trigger restart loops.

Gemini credentials are injected from ignored `.env` at container creation. Parser
and evaluator keys are blanked in the API environment. Langfuse export follows
`LANGFUSE_ENABLED` from `.env` and targets the machine-wide shared Langfuse stack
(`C:\Langfuse`, outside this repository; `DOCKER_LANGFUSE_BASE_URL`, default
`http://host.docker.internal:3000`); see "AI Observability" below. Langfuse is
the only trace store. `docker compose logs` captures application stdout/stderr with rotation.
API access logs are disabled to avoid recording session paths. Docker access itself
is privileged access to runtime environment secrets; do not print resolved config.

Ollama is not started or downloaded by Compose. Use
`DOCKER_OLLAMA_BASE_URL=http://host.docker.internal:11434` for an existing host
service. Its absence does not veto primary Gemini readiness. To explicitly require
that fallback, set `DOCKER_LLM_PROVIDER_FALLBACK_ENABLED=true`; then its unavailability
is correctly reported as degraded.

Tuning `qwen3:8b` on a 6 GB GPU (measured on an RTX 3050 Laptop, 2026-12-06). The
CUDA reranker keeps about 1.2 GB of VRAM. Ollama's own estimate then places only
63% of the model on GPU (~7 tokens/s). Forcing all 37 layers overflows VRAM into
shared memory (~6 tokens/s), and 31 layers is the measured optimum (~11 tokens/s).
Set `OLLAMA_NUM_GPU=31` and `OLLAMA_NUM_CTX=8192` in `.env`; the largest observed
prompt is about 5,100 tokens. Set `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`
as user environment variables for the Ollama server itself, then restart Ollama.
Leave `OLLAMA_NUM_GPU` empty on other hardware so Ollama estimates placement itself.
`DOCKER_DATABASE_URL` accepts a fully encoded
internal PostgreSQL URL when credentials need URL escaping.

When startup fails, inspect `docker compose ps`, `/health` and service logs. Check
the cache mount and `docker compose exec backend python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
Never delete data or rebuild the knowledge index to fix DNS, GPU or credential
errors. Retry just FE/BE with `docker compose ... up -d --no-deps backend frontend`;
use the same GPU override as the original start. Check the active identity through
`/api/health` -> `checks.qdrant.knowledge_build_id`, and verify counts 965/32 through
Qdrant's API. No new database mounts or named data volumes are needed.

### Runtime audit and operational limits

The 25 October 2026 audit reproduced resource leaks on provider cancellation and
Redis initialization, invalid NullPool options, a zero-history slicing error,
response-body timeouts, request replay divergence, incomplete history pagination,
malformed cache payloads and duplicate-channel RRF inflation. Regression tests live
under `tests/api/test_runtime_resource_lifecycle.py`, `tests/api/test_api_idempotency.py`,
`tests/api/test_storage_safety.py`, `tests/retrieval/test_retrieval_invariants.py` and frontend
HTTP/turn contract tests. These are engineering correctness checks; they do not
certify clinical safety or semantic answer faithfulness.

Frontend logical retries now keep a UUID `request_id`, the original input and
pre-submit history. PostgreSQL retains deterministic UUID5 user/assistant message
IDs. A successfully persisted turn replays its original answer with
`metadata.replayed=true`; reusing its request ID for different input or session
returns 409. Missing/corrupt historical replay metadata also fails closed with 409.
The API locks both session and request IDs within its single process. Persistence
remains best-effort: when PostgreSQL is unavailable, replay cannot promise
exactly-once generation. No distributed idempotency claim is made. Requests without
client IDs preserve the existing behavior. History has bounded pages (1–200,
nonnegative offset); the UI loads subsequent pages in order. Avoid editing a
session concurrently from several independent clients.

Optional chat SQL work uses `CHAT_DB_TIMEOUT_SECONDS=2` per replay/history/save
operation. A stalled transaction is cancelled and rolled back before the Agent
answer is returned; this preserves time for the proxy/browser response after the
210-second Agent budget. Pool acquisition's former 30-second default could exceed
that remaining envelope. Provider and Redis clients now close on failure/shutdown;
caller-supplied Google clients remain owned by their caller. Cache normalization
uses NFC without stripping Vietnamese diacritics or negation; invalid cache JSON
shapes are misses. Cache remains exact and keeps its namespace and eligibility rules.

Package auditing found vulnerable versions in ten runtime packages. The two lock
files now select the minimum identified fixes: AnyIO 4.14.2, certifi 2026.10.19,
cryptography 50.0.0, filelock 4.2.1, h2 4.4.1, langgraph-sdk 0.4.4,
opentelemetry-api 1.45.1 (with matching SDK/exporter closure),
sentence-transformers 5.6.0, setuptools 84.1.0 and urllib3 2.8.0.
The Nginx runtime uses 1.30.6, selected against its upstream security advisory.
Affected-version presence alone does not prove exploitability in this application:
several issues require custom model code, process pools, custom SDK auth or local
filesystem attackers. BGE artifacts remain local/read-only and no custom model
Python code is provisioned. Primary records include
[AnyIO](https://github.com/agronholm/anyio/security/advisories/GHSA-82r6-8w77-94w6),
[certifi](https://github.com/certifi/python-certifi/security/advisories/GHSA-6q48-6c7w-9gw2),
[sentence-transformers](https://github.com/huggingface/sentence-transformers/pull/3807),
[urllib3](https://github.com/urllib3/urllib3/security/advisories/GHSA-vxq7-64xx-v4gw)
and [Nginx](https://nginx.org/en/security_advisories.html). Vulnerability databases
change; a clean version scan is not a guarantee against all vulnerabilities.
The separate development/ingestion lock also received verified fixes in aiohttp
3.14.4, banks 2.5.1, multidict 6.9.1, NLTK 3.10.4, Pillow 13.0.0 and tinytag 2.3.0
(plus the required yarl 1.25.1). These packages are absent from the API image's
minimal dependency closure. OSV returned no affected packages for the resulting
148-package development lock and 123-package runtime lock on this audit date.
No source parsing or model/corpus download was used to test these changes.

On this host, Docker Desktop 4.89.0 / Engine 29.7.2 / Compose 5.5.0 uses WSL 2
with 12 logical CPUs and 7.42 GiB Linux memory, sharing a 15.31 GiB Windows machine.
RTX 3050 Laptop has 6 GiB VRAM, driver 617.42; Torch 2.13.0 CUDA 13.0 and BF16
were verified. Initial API warmup took about 150 seconds under concurrent host
work; a separate warm-cache model load took about 70 seconds. An unhealthy startup
probe does not restart the container. GPU model inference with 16 synthetic pairs
measured 177 ms warm at concurrency 1, 300 ms maximum at concurrency 2 and 591 ms
maximum at concurrency 4, using one serialized model executor. These tiny probes
are not representative p95/SLO measurements. CUDA-hidden CPU/FP32 fallback produced
finite scores but took about 61 seconds for two pairs while the host was under
load; a 20-second runtime reranker timeout can therefore preserve RRF order.
Normal GPU backend residency was approximately 2 GiB RAM / 1.16 GiB VRAM;
an additional diagnostic CPU model raised cgroup peak memory to about 4.26 GiB.
No global Docker Desktop settings or arbitrary hard memory limits were imposed on
the shared daemon. Keep one API worker, monitor `docker stats`, and avoid parallel
CPU model diagnostics on this 16 GiB laptop.

Browser E2E was blocked by the Windows Computer Use tool's unsupported browser URL
policy enforcement. HTTP/proxy tests do not substitute for real UI interaction.
Historical research studies live at Git tag `research-archive`; the previous
evaluation suite lives at tag `eval-archive`. Clinical review remains a separate gate.

### Bounded live verification on 25 October 2026

Five HTTP chat scenarios plus one idempotent replay were exercised through
`http://127.0.0.1:8088/api/chat`, within the approved five-question / USD 1 limit.
No further paid probe is needed to start this stack.

| Scenario | Observed result |
| --- | --- |
| Benzoyl peroxide classification, initial implementation | HTTP 200, 18.15 s, two retrievals; exposed answer generation after `abstain/evidence_gap` |
| Identical request-id replay | Same answer, about 22 ms, no additional generation or history rows |
| Benzoyl peroxide treatment information | HTTP 200, 5.99 s, one retrieval and source-backed generation |
| Same treatment question in a fresh session | Exact-cache hit, 0.232 s, no retrieval or generation calls |
| Classification after non-generating abstention fix | HTTP 200, 8.61 s; semantic model selected sufficient evidence at the first retrieval |
| Synthetic unsupported genotype / exact-effect claim | HTTP 200, 4.48 s; `abstain/evidence_gap`, `generation_invoked=false`, non-cacheable deterministic fallback |

The five scenarios created five clearly named `docker-audit-20261025-*` sessions
and ten messages; replay created none. The original 15 sessions / 98 messages
retained their pre-audit row checksums after excluding those new diagnostic rows.
These rows are retained for review. The unsupported-claim probe additionally
exposed retrieved source labels on a non-generated fallback. API attribution and
source-request presentation now suppress those labels while preserving retrieval
diagnostics. Regression tests and a provider-free ASGI check in the final Linux
image verify this final correction; no sixth paid scenario was run. Historical
stored answers/metadata are not rewritten retroactively.

Twelve Gemini 3.5 Flash-Lite calls across these scenarios consumed 26,729 input
and 1,075 output tokens (including thinking): estimated USD 0.0107062 at the
[published pricing](https://ai.google.dev/gemini-api/docs/pricing), excluding the
small query-embedding charge. This is a token-based estimate, not a billing
invoice. Corpus embeddings were never regenerated. The cache-hit measurement was
before the abstention policy's deliberate fingerprint change; it is not a claim
that old cache entries remain eligible in the new partition.

One repeated question followed different retrieval/decision paths in the two
live executions. This is evidence of semantic/provider variability, not proof
that sufficiency improved. The bounded probes do not establish clinical safety,
faithfulness, independent-holdout scores, sustained throughput or a latency SLO.
The NICE source's represented revision date still warrants provenance review;
the frozen source snapshot and active build were preserved rather than silently
relabelled or reingested. Optional Ollama generation was not verified live.

### Generated files and shared Docker storage

The current `.venv` (about 3.48 GB), frontend `node_modules` (78 MB), read-only
Hugging Face model cache and four datastore directories are active dependencies
or data. Keep them for continued local development. Frontend `dist` (263 kB),
`.pytest_cache`, `.ruff_cache`, Python `__pycache__`/`.pyc` and editable-install
`acne_advisor_ai.egg-info` are regenerable outputs; the latter is useful for the
current installed development package. Local logs may be retained for diagnosis.
All remain ignored and outside production build contexts as appropriate.

Only the two current tagged application images were found with this Compose
project's ownership label; no dangling image was listed. The daemon-wide storage
snapshot showed 68.69 GB of images and 70.95 GB of build-cache logical usage,
including other projects and shared layers. These figures overlap and must not
be added or treated as Acne-only disk consumption. The current backend's CUDA
dependency build layer is approximately 8.59 GB; its compressed image is about
3.02 GB and the frontend about 25.7 MB. Build cache can accelerate later rebuilds.
No global prune, volume deletion, model deletion or cleanup of another project's
resources was performed. Classify ownership and container references before any
future deletion; a daemon-wide reclaimable total is insufficient authorization.

## Knowledge Build

```powershell
.\.venv\Scripts\python.exe scripts\knowledge_build.py build --source sample_data
.\.venv\Scripts\python.exe scripts\knowledge_build.py validate --offline
.\.venv\Scripts\python.exe scripts\knowledge_build.py validate
.\.venv\Scripts\python.exe scripts\knowledge_build.py status
```

Activation is intentionally guarded and requires verified native Qdrant
snapshots plus a Neo4j cold backup:

```powershell
.\.venv\Scripts\python.exe scripts\knowledge_build.py build --activate --rollback-root data\backups\<snapshot>
```

**Khóa ghi kho.** `build` và `finalize-activation` của CLI cùng job của trang quản trị giữ
chung một PostgreSQL advisory lock (`src/database/locks.py`) suốt thời gian chạy, nên không
bao giờ hai tác vụ cùng ghi Qdrant/Neo4j. Lấy khóa không được thì dừng ngay: CLI trả mã
`3` với thông báo "Đang có tác vụ cập nhật kho khác…", job quản trị chuyển sang thất bại mà
không chạm kho. Tiến trình chết thì kết nối đóng và PostgreSQL tự nhả khóa. Vì vậy các lệnh
ghi kho cần PostgreSQL đang chạy.

### Quản lý bộ tài liệu từ trang quản trị

Admin nạp/sửa/xóa tài liệu trên giao diện (bánh răng → **Quản trị hệ thống** → **Bộ tài
liệu**). Mã nguồn: `src/ingestion/library.py`; mỗi thao tác là một job chạy tuần tự trong
tiến trình con `python -m src.ingestion.library run <job_id>` để không chặn API chat.

1. Sao lưu `data/sources/manifest.yaml` và `data/knowledge_build_manifest.json` vào
   `data/ingestion/jobs/<job_id>/`.
2. Sửa source manifest; tệp mới được chép vào `sample_data/upload_<sha12><đuôi>`.
3. `build_knowledge` ghi **candidate manifest trong thư mục job**, nên runtime vẫn phục vụ
   kho cũ suốt quá trình build. Chỉ đoạn mới tốn quota embedding (cache theo nội dung).
4. `activate_knowledge(retained_build_manifest=...)`: kho cũ còn nguyên collection nên là
   đường lùi. Bước này cũng ghi lại đồ thị Neo4j theo build mới (thực thể và đồ thị từ
   vựng của mọi đoạn, kể cả đoạn của tài liệu vừa nạp) trước khi chuyển alias Qdrant, nên
   kênh Graph luôn cùng build với Dense/BM25; khôi phục build cũ cũng ghi lại đồ thị của
   nó. Sau đó `finalize_knowledge_activation` kiểm tra lại kho live.
5. Chỉ khi mọi bước qua mới ghi đè manifest live (ghi nguyên tử).

Lỗi ở bất kỳ bước nào → khôi phục source manifest, gỡ tệp vừa chép và kích hoạt lại build cũ
nếu đã bắt đầu chuyển alias. API khởi động lại giữa chừng → job `running` được khôi phục
tự động. Tài liệu gốc (không phải `admin_uploaded_document`) không sửa/xóa được qua đây;
tệp bị thay/xóa được cất vào thư mục job thay vì xóa hẳn. Chỉ giữ collection của build hiện
tại và build ngay trước trong số build do trang quản trị tạo (`data/ingestion/admin_builds.json`);
build không có trong sổ, như build đã dùng cho đánh giá chính thức, không bao giờ bị xóa.

Định dạng: PDF (LlamaParse nếu có `LLAMA_CLOUD_API_KEY`, nếu không đọc cục bộ bằng
`pypdf`; container backend nhận khóa từ `.env`, mỗi PDF tải lên tốn credit LlamaParse theo số trang), DOCX (`python-docx`, giữ heading/danh sách/bảng), TXT/Markdown, JSON (cùng cấu
trúc với gói dữ liệu chuẩn). Tối đa 25 MB/tệp. Docker gắn `./data` và `./sample_data` vào
backend để kho mới còn sau khi rebuild image.

> Lưu ý: mỗi lần nạp/sửa/xóa tạo build ID mới, `data/sources/manifest.yaml` và
> `data/knowledge_build_manifest.json` (được Git theo dõi) thay đổi theo. Build gốc hiện tại là
> `4ebb569e53c6117ca1b5` (11/12/2026, Qdrant 1.20.3); kết quả đánh giá chỉ ứng với build đã
> ghi trong báo cáo đánh giá.

Starting the UI or API normally reuses the existing indexed knowledge.
`scripts/init_schema.py` owns SQL schema initialization and does not create,
recreate, or delete the Qdrant knowledge index.

## Runtime Checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
Invoke-RestMethod http://127.0.0.1:8000/health
```

`/health` (and `/ready`) runs the read-only runtime preflight: knowledge manifest,
Qdrant collections and counts, Neo4j, PostgreSQL, Redis and the optional Langfuse
status. The runtime uses exact normalized answer cache `v10`. Cache identity
includes provider, model, pipeline fingerprint, and the normalized question; no
semantic-similarity lookup is performed. Runtime retrieval is read-only
Dense + native BM25 (equal-weight RRF) + Neo4j Lexical/Clinical Graph candidates, local BGE
reranking and whole-chunk packing over `acne_knowledge` (with fail-open
degradation when Neo4j is unavailable). Knowledge compilation, activation,
reindexing, and embedding are separate maintenance operations rather than
application-startup steps.

## Request Observability

Runtime observability is disabled by default. When `OBSERVABILITY_ENABLED` and
`LANGFUSE_ENABLED` are both true, every request produces one Langfuse trace keyed
by the API-generated `request_id`; see "AI Observability" below. The trace holds
statuses, durations, safe error type/family/owner, provider/model identity,
pipeline and knowledge identities and bounded fallback metadata. It never holds
the raw question, conversation history, prompt, answer, credentials, or raw
exception messages. Export failures fail open and never change the response.

The effective fingerprint is reported in chat metadata and Langfuse; it
depends on the active knowledge build and runtime configuration. Do not copy a
digest from an older report into configuration. The official final evaluation
(`evaluation/results/`) records fingerprint `a5671c8fe523a4c55781d5a0` and build
`7f5511b8dda3979a5552`. Never hard-code either digest or remove manifest fields
to force equality.

Because the fingerprint is assembled from hand-maintained version strings,
`tests/test_answer_source_lock.py` also hashes the answer-path sources
(`src/agent`, `src/retrieval`, `src/knowledge`, `src/quality`, `src/cache`,
`src/integrations`, `src/resilience`, `src/observability/versioning.py`) and
compares them with `data/answer_source_lock.json`. After editing those files,
bump the relevant version if answer behaviour changed, then run
`python scripts/lock_answer_sources.py` and commit the updated lock.

### Đo thời gian tới chữ đầu tiên (TTFT)

Mỗi lượt `POST /chat/stream` thành công ghi một dòng log:
`Chat stream timing request_id=… first_answer_token_ms=… total_ms=…`, tính từ lúc backend
nhận request tới lúc gửi mảnh câu trả lời đầu tiên (`none` khi không có mảnh nào, ví dụ
cache hit hoặc luật an toàn). Xem: `docker compose logs backend | Select-String "Chat stream timing"`.

Đo thật ngày 2026-12-07 qua `https://acneadvisorai.xyz` (Gemini 3.5 Flash-Lite, bỏ qua
cache, 4 câu sinh trả lời thành công): TTFT phía server 7,0–10,0 s, phía client 7,2–10,2 s
(trung vị 8,5 s); toàn bộ câu trả lời xong sau 7,8–11,7 s. Phần lớn thời gian nằm trước chữ
đầu tiên (quyết định → truy xuất → rerank → quyết định lần 2 → bắt đầu sinh). Đây là số đo
nhỏ (n = 4) trên Gemini Free Tier, chỉ dùng để mô tả, không phải benchmark.


Readiness reports provider/model configuration separately from an actual
generation probe. `generation_probed=false` is truthful evidence that no probe
ran, not evidence that generation succeeded or failed. Chat persistence uses an
optional UUID request id as an idempotency key and remains fail-open for the
current response.

## Supported Commands

Application logic lives under `src/`; scripts are thin operators or bounded
checks.

| Script | Responsibility |
| --- | --- |
| `knowledge_build.py`, `sync_knowledge_graph.py` | controlled build, validate, status and Neo4j 2-layer graph sync (sync refuses Qdrant points from another build and records counts + `catalog_hash` in `activation.lexical_graph`) |
| `init_schema.py`, `init_chat_schema.py` | relational schema initialization |
| `check_reproducible_environment.py` | dependency lock and environment contract (CI) |
| `clear_redis_cache.py` | explicit, developer-triggered answer-cache cleanup |

## Backend and Frontend

```powershell
.\scripts\start_local_dev.ps1
```

Or start components manually:

```powershell
$frontendDirectory = (Resolve-Path src/frontend).Path
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --reload --reload-dir src --reload-exclude "$frontendDirectory" --host 127.0.0.1 --port 8000
Set-Location src\frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

The UI uses `VITE_API_URL`, defaulting to `http://127.0.0.1:8000`. It treats
HTTP 400/429/503/504 as reachable backend/provider errors rather than network
disconnects.

## Validation Modes

Frontend tooling pins `minimatch` to `11.0.1` through an npm override because
ESLint's dependency ranges still select vulnerable 10.x releases. This addresses
[GHSA-g3hv-75wg-m249](https://github.com/advisories/GHSA-g3hv-75wg-m249).
Keep `npm audit`, frontend tests, lint and build passing when changing this pin;
remove it once the upstream dependency ranges accept a patched release.

```powershell
.\.venv\Scripts\python.exe -m ruff check src scripts evaluation tests
.\.venv\Scripts\python.exe -m pytest -q -m "" --cov=src --cov-fail-under=70
.\.venv\Scripts\python.exe scripts\check_reproducible_environment.py
```

These are the same gates CI runs; none of them calls a paid provider.

## Shutdown and Knowledge Maintenance

Use `docker compose stop` for normal shutdown. Do not use global prune commands,
`docker compose down -v`, Qdrant collection deletion, Neo4j destructive deletes,
or Redis `FLUSHALL` as a startup/shutdown strategy.

Develop and operate from the canonical `main` checkout. Preserve the existing
bind-mounted data and reuse the activated build. Historical local backup folders,
old Qdrant collections and research Docker stacks are not runtime dependencies.
The manifest's `activation.rollback_root` records the backup used at the historical
cutover; it does not promise that this local folder is still retained. Its value
must not be rewritten to imply a new backup or a different build identity.

A future knowledge migration remains a separate operation: activation still
requires verified rollback artifacts supplied explicitly to that operation.
Deleting historical backups does not bypass or disable this guard.

The optional Langfuse sink is disabled in the normal local configuration. It
uses the machine-wide shared Langfuse stack; this repository does not start or
own any observability container.

Windows Application Control previously blocked the Python `select` extension.
On 25 October 2026 the existing environment could import `select` and Torch CUDA
again; no security policy or system DLL was changed by this task. Keep checking
this separately from the Linux API image and GitHub Windows CI. Docker operation
does not repair or prove the underlying Windows security policy. Quantitative
evaluation (`python -m evaluation.run_all`) runs locally and is not needed
to start the application.

`.env`, provider secrets, caches, databases, snapshots and generated reports
remain local-only. Never print secrets or use destructive global Docker cleanup.

## Local Trust Boundary

Keep FastAPI, Qdrant, PostgreSQL, Neo4j, Redis, and the frontend bound to
`127.0.0.1`/`localhost`. Users authenticate with Google and chat history is
scoped per account (`docs/AUTH.md`); guests have a server-side question quota.
Public access goes only through the optional Cloudflare Tunnel container
(`COMPOSE_PROFILES=public`), which opens an outbound connection and publishes no
port; Cloudflare terminates TLS for `acneadvisorai.xyz`. Nginx trusts
`CF-Connecting-IP` only from the Docker network and hides `/api/docs`. Runbook,
decisions and known limits: `docs/DEPLOYMENT.md`.

## AI Observability

Tài liệu này mô tả backend Langfuse tùy chọn cho Acne Advisor AI. Hệ thống vẫn chạy
được khi Langfuse tắt, cấu hình sai hoặc không truy cập được.
`src/observability/langfuse_sink.py` là biên tích hợp Langfuse duy nhất và chỉ gửi dữ
liệu thuộc một allowlist đóng.

### Kiến trúc và phạm vi

```text
FastAPI request
  -> LangGraph pipeline (8 node hiện có, không đổi topology)
  -> mỗi node: traced_node mở span khi node bắt đầu, đóng khi node kết thúc
  -> ObservabilityEvent hoàn tất -> cập nhật metadata tóm tắt của span gốc
       `-> LangfuseSink (tùy chọn, fail-open, async batch)
             `-> Langfuse dùng chung trên máy (C:\Langfuse, cổng 3000)
```

`request_id` do API tạo là định danh chuẩn xuyên suốt request. Langfuse SDK dẫn xuất
trace ID OpenTelemetry xác định từ chính giá trị này; `request_id` vẫn được giữ trong
metadata để điều tra chéo với log. Hệ thống không xuất `session_id`, vì session ID do
client gửi hiện chưa có contract đảm bảo đây là định danh opaque và không chứa PII.

### Mô hình trace

| Observation | Langfuse type | Parent | Metadata được phép |
| --- | --- | --- | --- |
| `chat-request` | `span` | root | request ID, trạng thái, tổng latency, action, count, version/fingerprint, lỗi đã phân loại, fallback/safety category |
| `prepare`, `assess`, `abstain`, `finalize` | `span` | request | thời gian, trạng thái phân loại |
| `guard` | `guardrail` | request | thời gian, cache hit/reason |
| `decide` | `agent` | request | thời gian, `next_action` |
| `retrieve` | `retriever` | request | thời gian, attempt, `retrieval_status`, `dense_ms`, `bm25_ms`, `graph_ms`, `reranker_ms` |
| `generate` | `generation` | request | thời gian, model thực tế, token usage số |

Mỗi node LangGraph được bọc bởi `traced_node`: span mở đúng lúc node bắt đầu và đóng
khi node trả về hoặc ném lỗi, nên timeline trên Langfuse là thời gian thật. Node chạy
lại trong vòng retry xuất hiện thành nhiều span cùng tên theo thứ tự thời gian.

### Quyền riêng tư

Mặc định bảo vệ theo hai lớp:

1. `LangfuseSink` dựng metadata mới từ allowlist; không chuyển tiếp `safe_payload`,
   metadata tùy ý, input hoặc output.
2. `mask_otel_spans` xóa mọi attribute có tên gợi ý nội dung/credential trước khi
   exporter gửi batch. Đây là lớp phòng thủ bổ sung, không thay thế allowlist.

Không bao giờ xuất: câu hỏi gốc, lịch sử hội thoại, prompt, câu trả lời, chain of
thought/reasoning, email, tên người dùng, cookie/header xác thực, secret/API key,
exception message/stack trace, session ID chưa xác minh, metadata không giới hạn, hoặc
token usage chưa có contract đo thực tế đáng tin cậy.

Được phép xuất: định danh request opaque, timestamp, status, latency, bounded count và
opaque candidate ID, action/reason code đóng, provider/model, fallback, pipeline
fingerprint, knowledge build ID, tên lớp exception và taxonomy lỗi. Candidate IDs bị
giới hạn tối đa 20 phần tử cho mỗi observation.

### Cấu hình ứng dụng

```dotenv
OBSERVABILITY_ENABLED=true
LANGFUSE_ENABLED=true
LANGFUSE_BASE_URL=http://localhost:3000
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_TRACING_ENVIRONMENT=local
```

Cả `OBSERVABILITY_ENABLED` và `LANGFUSE_ENABLED` phải là `true`. Nếu thiếu URL hoặc
key, backend ở trạng thái `not_configured` và request vẫn chạy bình thường. Secret
không được commit; `.env*` cục bộ đã được ignore, trừ file example.

SDK chỉ khởi tạo lazy khi có request cần trace. Request path không gọi `auth_check`,
`flush` hay network probe đồng bộ. SDK dùng batch bất đồng bộ; `flush` chỉ dùng ở smoke
test hoặc bước operator, còn `shutdown` chạy ở lifecycle shutdown của ứng dụng.

### Langfuse dùng chung trên máy

Trace gửi tới bộ Langfuse self-host **dùng chung cho mọi dự án** trên máy, đặt ngoài repo
ở `C:\Langfuse` (Compose project `langfuse`, hướng dẫn trong `C:\Langfuse\README.md`).
Acne Advisor AI có project riêng "Acne Advisor AI" trong bộ này.

- UI: `http://localhost:3000`. Readiness có kiểm tra database:
  `http://localhost:3000/api/public/health?failIfDatabaseUnavailable=true`.
- Chạy trên máy: `LANGFUSE_BASE_URL=http://localhost:3000`. Backend Docker dùng
  `DOCKER_LANGFUSE_BASE_URL` (mặc định `http://host.docker.internal:3000`).
- `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` trong `.env` là cặp khóa tạo trong UI:
  project → Settings → API Keys.
- Đổi `.env` xong phải tạo lại container (`docker compose up -d --no-build backend`);
  `docker compose restart` giữ biến môi trường cũ.

Langfuse v4 chạy chế độ `events_only`: tra cứu observation qua
`GET /api/public/v2/observations?traceId=...`; endpoint `/api/public/traces/{id}` không
còn khả dụng. `/health` không probe mạng, nên `accepting_events` chỉ xác nhận event đã
vào batch; lỗi gửi thật nằm trong log `opentelemetry.exporter` của backend.

### Health và chế độ lỗi

`GET /health` có check `langfuse` với `optional=true`, `required=false`. Endpoint không
probe mạng và không làm readiness của ứng dụng thất bại. Các trạng thái:

- `disabled`: một trong hai toggle tắt;
- `not_configured`: đã bật nhưng thiếu URL/key;
- `configured`: hợp lệ nhưng chưa tạo client;
- `accepting_events`: SDK đã nhận event vào batch;
- `degraded`: khởi tạo/enqueue/probe gặp lỗi.

`check_langfuse_connectivity()` là probe operator chủ động. Lỗi SDK, serialization,
timeout hay backend outage chỉ được log bằng loại lỗi an toàn; business response không
phụ thuộc vào Langfuse.

### Evaluation scores

`submit_evaluation_score(request_id, name, value)` chỉ nhận số hữu hạn và đúng một
trong sáu metric đánh giá chính thức hiện hành của project (RAGAS, bộ đánh giá trong `evaluation/`):

- `Faithfulness`
- `Answer Relevancy`
- `Context Precision`
- `Context Recall`
- `Answer Correctness`
- `Safe Abstention Accuracy`


Giá trị và đơn vị được giữ nguyên; integration không tự scale, normalize, invent score
hay backfill run cũ. Hàm dùng cùng deterministic trace ID từ `request_id`, nên score
gắn vào trace tương ứng. Đây là đường cho evaluation pipeline/operator, không chạy tự
động trên request production.

### Dashboard tích hợp sẵn

Không cần thêm React, Prometheus hoặc Grafana. Trong Langfuse, tạo một Custom Dashboard
và dùng các widget/filter sau:

| Câu hỏi vận hành | Measure / filter |
| --- | --- |
| Traffic, success, degraded, failed | count root `chat-request`, group/filter `metadata.status` |
| Latency request | percentile/average latency của root; đối chiếu `metadata.duration_ms` |
| Retrieval health | `retrieve`; group `metadata.retrieval_status`; so sánh `metadata.dense_ms`, `bm25_ms`, `graph_ms`, `reranker_ms` |
| Agent behavior | count `decide`, group `metadata.next_action` |
| Generation | observation `generate`, group theo model; token usage |
| Version correlation | filter `metadata.pipeline_fingerprint`, `metadata.knowledge_build_id` |
| Evaluation quality | score name/value cho năm metric được hỗ trợ |

Golden signals được ánh xạ thành latency, traffic, errors và saturation. Hiện chưa có
queue-depth hay resource saturation có độ tin cậy ở application contract, nên dashboard
ghi rõ khoảng trống này thay vì dùng candidate count như một proxy sai nghĩa.

### Alert policy

Langfuse v4 có alerting, nhưng repository không kích hoạt alert với ngưỡng tùy ý.
Chính sách hiện tại: **threshold-based alert activation deferred pending baseline**.

Sau khi có workload đại diện, owner phải xác định SLO và cửa sổ đo; chỉ tạo alert cho
triệu chứng có hành động rõ ràng, ví dụ tỷ lệ `failed`, latency request hoặc backend
ingestion health. Không dùng ngưỡng lấy từ tài liệu nhà cung cấp làm SLO của Acne
Advisor AI. Lưu baseline, lý do chọn threshold, owner và runbook trước khi bật alert.

### Chẩn đoán

- Không thấy trace: kiểm tra hai toggle, URL/keys, `GET /health`, rồi chạy probe operator.
- `not_configured`: không điền key vào code; sửa file env cục bộ hoặc secret store.
- `degraded`: xem loại lỗi an toàn trong health/log; kiểm tra container health và clock.
- Trace có root nhưng thiếu child: kiểm tra request đi qua LangGraph (cache hit hay luật
  an toàn vẫn đi qua `prepare`/`guard`) và `OBSERVABILITY_ENABLED=true`.
- Sai project sau khi đổi init key: headless init không ghi đè volume đã bootstrap; tạo
  project/key trong UI hoặc chủ động dùng một stack/volume mới.

### Nguồn và quyết định thiết kế

| Nguồn chính thức | Quyết định được hỗ trợ |
| --- | --- |
| [Langfuse Python SDK 4.15.4](https://pypi.org/project/langfuse/4.15.4/) | Pin SDK v4 tương thích Python 3.11 |
| [SDK overview](https://langfuse.com/docs/observability/sdk/overview) | OpenTelemetry, batching, fail-safe SDK boundary |
| [Trace IDs](https://langfuse.com/docs/observability/features/trace-ids-and-distributed-tracing) | Dẫn xuất trace ID xác định từ request ID |
| [Data model](https://langfuse.com/docs/observability/data-model) và [observation types](https://langfuse.com/docs/observability/features/observation-types) | Cây request/retriever/agent/generation/guardrail |
| [Masking](https://langfuse.com/docs/observability/features/masking) | Lớp `mask_otel_spans` phòng thủ bổ sung |
| [Queuing and batching](https://langfuse.com/docs/observability/features/queuing-batching) | Không flush đồng bộ trên từng request |
| [Scores via SDK](https://langfuse.com/docs/evaluation/evaluation-methods/scores-via-sdk) | Gắn metric evaluation theo trace |
| [Custom dashboards](https://langfuse.com/docs/metrics/features/custom-dashboards) | Dùng dashboard tích hợp sẵn |
| [Alerts](https://langfuse.com/docs/observability/features/alerts) | Xác nhận capability; chưa tự đặt threshold |
| [Self-host Docker Compose](https://langfuse.com/self-hosting/deployment/docker-compose) | Topology stack cục bộ hiện hành |
| [Health/readiness](https://langfuse.com/self-hosting/configuration/health-readiness-endpoints) | Healthcheck có database readiness |
| [OpenTelemetry Trace API](https://opentelemetry.io/docs/specs/otel/trace/api/) | Trace identity theo chuẩn OTel |
| [Google SRE monitoring](https://sre.google/sre-book/monitoring-distributed-systems/) và [practical alerting](https://sre.google/sre-book/practical-alerting/) | Golden signals và alert dựa trên symptom/action |

Registry máy đọc được nằm ở `data/method_sources.json`. Các nguồn trên chỉ chứng minh
contract/capability kỹ thuật; không chứng minh chất lượng retrieval, độ đúng y khoa,
clinical effectiveness, capacity hoặc SLO của deployment này.
