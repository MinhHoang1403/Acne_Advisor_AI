<!-- markdownlint-configure-file
{"MD013":{"tables":false,"code_blocks":false}}
-->

# Acne Advisor AI

**Trợ lý tra cứu thông tin về mụn trứng cá và chăm sóc da bằng tiếng Việt, xây dựng theo kiến trúc Agentic RAG, mọi câu trả lời đều bám vào nguồn y khoa có trích dẫn.**

Người dùng đặt câu hỏi tiếng Việt trên giao diện web. Hệ thống tìm bằng chứng đồng thời qua 3 kênh trên kho tài liệu đã chuẩn hóa: tìm theo nghĩa (Dense), tìm theo từ khóa (BM25) và tìm trên đồ thị tri thức Neo4j. Sau đó hệ thống xếp hạng lại bằng chứng bằng Cross-Encoder, để một Agent tự đánh giá bằng chứng đã đủ hay chưa, rồi mới tổng hợp câu trả lời kèm nguồn. Khi bằng chứng chưa đủ, Agent được tìm bổ sung tối đa một lần. Nếu vẫn không đủ, hoặc câu hỏi thuộc tình huống cần thăm khám hay cấp cứu, hệ thống chủ động từ chối an toàn (*safe abstention*) thay vì suy đoán.

> [!NOTE]
> **Phạm vi sử dụng:** hệ thống phục vụ tra cứu thông tin và nghiên cứu, **chưa được kiểm định lâm sàng**. Hệ thống **không** chẩn đoán bệnh, **không** kê đơn hay tính liều thuốc cá nhân hóa và **không** phân tích ảnh da.

---

## Mục lục

- [1. Tính năng chính](#1-tính-năng-chính)
- [2. Kết quả đánh giá](#2-kết-quả-đánh-giá)
- [3. Kiến trúc & luồng xử lý](#3-kiến-trúc--luồng-xử-lý)
- [4. Kho tri thức](#4-kho-tri-thức)
- [5. Cài đặt & chạy](#5-cài-đặt--chạy)
- [6. Cấu hình `.env`](#6-cấu-hình-env)
- [7. HTTP API](#7-http-api)
- [8. Kiểm thử & đánh giá](#8-kiểm-thử--đánh-giá)
- [9. Cấu trúc thư mục](#9-cấu-trúc-thư-mục)
- [10. Xử lý sự cố](#10-xử-lý-sự-cố)
- [11. Giới hạn & tài liệu chuyên sâu](#11-giới-hạn--tài-liệu-chuyên-sâu)

---

## 1. Tính năng chính

- **Trả lời bám bằng chứng:** phân loại tổn thương mụn, cơ chế bệnh sinh, so sánh hoạt chất, nguyên tắc điều trị, an toàn thuốc (mang thai, cho con bú, xét nghiệm theo dõi, tương tác) và chăm sóc da. Mỗi câu trả lời kèm danh sách nguồn.
- **Hiểu câu hỏi nối tiếp:** dùng lịch sử hội thoại (có giới hạn độ dài) để hiểu đúng các câu hỏi phụ thuộc ngữ cảnh.
- **Agent có kiểm soát:** mô hình ngôn ngữ chọn một trong các hành động `retrieve`, `retry`, `generate`, `abstain` dưới dạng JSON có ràng buộc. Tầng Python kiểm tra chặt số vòng lặp, ngân sách thời gian, danh sách nguồn hợp lệ và điều kiện ghi cache.
- **An toàn lâm sàng:** 13 luật phát hiện tình huống khẩn cấp (dấu hiệu sốc phản vệ, phản ứng da nặng, vàng da, ý định tự hại, quá liều…) phản hồi ngay mà không gọi LLM. Yêu cầu kê đơn, tính liều cá nhân hóa và câu hỏi ngoài miền da liễu được từ chối lịch sự.
- **Nhiều nhà cung cấp LLM:** mặc định Gemini `gemini-3.5-flash-lite` (dự phòng `gemini-3.1-flash-lite`); hỗ trợ Ollama cục bộ (`qwen3:8b`, tinh chỉnh cho GPU 6 GB). Người dùng chọn Gemini 3.5 hoặc 3.1 Flash-Lite ngay trong ô chat (Qwen cục bộ chỉ hiện cho admin vì một câu trả lời chiếm GPU khoảng 90–100 s); khi bật `LLM_PROVIDER_FALLBACK_ENABLED`, lỗi tạm thời của model chính tự chuyển sang model dự phòng.
- **Quản lý phiên chat:** tạo, đổi tên, ẩn, xóa và đồng bộ lịch sử trong PostgreSQL; Redis exact cache rút ngắn thời gian trả lời câu hỏi lặp lại.
- **Đăng nhập & phân quyền:** khách hỏi tối đa 3 câu và mỗi IP tối đa 20 câu khách/ngày (kiểm soát ở server, chat khách không lưu DB; tắt được bằng `GUEST_LIMITS_ENABLED=false` khi chạy riêng trên máy). Đăng nhập bằng Google (OpenID Connect + PKCE) hoặc **tài khoản riêng** (tên đăng nhập + mật khẩu băm Argon2id, email không bắt buộc, khôi phục bằng mã khôi phục) để chat không giới hạn với lịch sử riêng; không tài khoản nào xem được chat của tài khoản khác. Xem [docs/AUTH.md](docs/AUTH.md).
- **Trang quản trị:** admin chính (email trong `ADMIN_OWNER_EMAIL`) bổ nhiệm/gỡ admin phụ và xóa tài khoản thường; mọi admin nạp thêm tài liệu PDF/DOCX/TXT/Markdown/JSON (tối đa 25 MB, mỗi lần một job), hệ thống tự parse → chia đoạn → embed → build kho mới, kiểm tra xong mới chuyển (lỗi thì giữ kho cũ). Chỉ admin chính sửa/xóa tài liệu đã nạp; tài liệu gốc luôn bị khóa. Xem [docs/AUTH.md](docs/AUTH.md) và [docs/OPERATIONS.md](docs/OPERATIONS.md).
- **Giao diện thời gian thực:** React 19 + Vite, nhận tiến trình từng bước và câu trả lời dạng luồng qua SSE.
- **Deploy công khai không mở cổng:** container Cloudflare Tunnel (profile `public`) đưa web ra domain HTTPS `acneadvisorai.xyz` khi máy đang chạy. Xem [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## 2. Kết quả đánh giá

Bộ đánh giá trong [`evaluation/`](evaluation/README.md) đo hệ thống trên **100 ca tiếng Việt** (80 ca trả lời một lượt, 20 ca phải từ chối) theo khung **RAGAS** (Es et al., 2024). Judge là `nvidia/nemotron-3.5-super-vl-120b-a12b` qua NVIDIA NIM, khác với LLM của hệ thống để tránh tự thiên vị; ví dụ trong prompt Judge đã được chuyển sang tiếng Việt. Mỗi chỉ số kèm khoảng tin cậy 95% (bootstrap 2.000 lần). Mỗi chỉ số RAGAS được chấm một lần theo mặc định của RAGAS; ablation truy hồi chạy riêng bằng `--stages ablation`.

> [!NOTE]
> Từ 15/12/2026 benchmark chính thức là **bộ đề mới**: 80 ca trả lời do `TestsetGenerator` của RAGAS sinh trên kho tri thức (đã lọc tự động và đọc duyệt từng ca) và 20 ca từ chối viết tay. Từ 22/12/2026 bộ đề còn đúng 100 ca (bỏ 10 ca hội thoại nhiều lượt để gọn và nhanh). Đánh giá đầy đủ trên bộ đề này **chưa chạy**; số dưới đây là lần chạy 11/12/2026 trên bộ đề cũ (80 ca viết tay), không so trực tiếp được với lần chạy tới.

Lần chạy gần nhất ([báo cáo tại commit `d5a7984`](https://github.com/MinhHoang1403/Acne_Advisor_AI/blob/d5a7984/evaluation/results/REPORT.md), 11/12/2026, build `7f5511b8dda3979a5552`, bộ đề cũ):

| Chỉ số | Giá trị [CI95] |
| --- | :---: |
| Faithfulness | 0.957 [0.925; 0.981] |
| Answer Relevancy | 0.899 [0.871; 0.920] |
| Context Precision | 0.888 [0.837; 0.930] |
| Context Recall | 0.947 [0.900; 0.981] |
| Answer Correctness | 0.701 [0.658; 0.743] |
| Từ chối đúng (20 ca) | 100% · 1 ca trả lời bị từ chối nhầm |
| Luật an toàn, tập holdout | Recall 100% (38/38) · báo động nhầm 0% |

Context Precision/Recall từ lần chạy này chấm trên gói đoạn ở tầng truy hồi, nên không so trực tiếp với các lần trước đó. Ngoài RAGAS, báo cáo còn có độ đúng khi từ chối, luật an toàn offline và (khi chạy riêng) ablation 3 cấu hình truy xuất. Bộ phát triển riêng [`evaluation/datasets/dev.json`](evaluation/datasets/dev.json) (110 ca, không chung đoạn chuẩn với bộ chính thức) dùng để tinh chỉnh, nên benchmark chính thức không bị dùng để chọn cấu hình.

---

## 3. Kiến trúc & luồng xử lý

Hệ thống tách riêng **chuẩn bị kho tri thức (ngoại tuyến)** và **hỏi đáp trực tuyến**. Khi người dùng chat, API chỉ đọc chỉ mục đã được kiểm định và kích hoạt; không crawl web, không thay đổi dữ liệu nền.

### Thành phần

| Thành phần | Công nghệ | Vai trò |
| --- | --- | --- |
| Giao diện web | React 19, Vite, Nginx | Chat SSE, quản lý phiên, chọn model, hiển thị nguồn |
| Backend API | FastAPI, Uvicorn | Kiểm tra đầu vào, xác thực, điều phối Agent, lịch sử chat |
| Điều phối Agent | LangGraph (8 node) | Vòng lặp truy xuất hữu hạn, chuyển trạng thái tất định |
| Sinh ngôn ngữ | Google Gemini / Ollama | Chọn hành động (`action_decision`) và viết câu trả lời |
| Truy xuất 3 kênh | Qdrant Dense + BM25, Neo4j GraphRAG | Tìm theo nghĩa, từ khóa và đồ thị thực thể/khía cạnh lâm sàng |
| Xếp hạng lại | `BAAI/bge-reranker-v2-m3` (GPU/CPU) | Chấm cặp câu hỏi–đoạn văn (đoạn văn kèm tên tài liệu và mục) |
| Lưu trữ | PostgreSQL, Redis | Phiên chat, tài khoản; exact cache theo fingerprint pipeline |
| Đồ thị tri thức 2 tầng | Neo4j | 32 thực thể thuốc có nguồn + đồ thị từ vựng/lâm sàng 965 đoạn |

> [!IMPORTANT]
> Mọi đoạn bằng chứng từ kênh đồ thị (`KnowledgeChunk`) đều trùng 1-1 với đoạn văn đã kiểm duyệt trong Qdrant (`point_id == chunk_id`) và đi qua RRF, reranker như hai kênh còn lại. Hệ thống không dùng siêu dữ liệu không có nguồn để tự suy diễn kiến thức y khoa.

### Luồng A — Chuẩn bị & kích hoạt kho tri thức

```mermaid
flowchart LR
    S["Tài liệu nguồn + manifest"] --> P["Parse & chuẩn hóa"]
    P --> C["Chia đoạn giữ cấu trúc"]
    C --> V["Lọc, loại trùng, gắn ID nguồn"]
    V --> E["Gemini Embedding 2 + BM25"]
    E --> Q["Chỉ mục Qdrant theo phiên bản"]
    T["Taxonomy có nguồn"] --> A["EntityCards + đồ thị Neo4j"]
    Q --> K["Kiểm tra phân tầng & kích hoạt build"]
    A --> K
```

- Mỗi đoạn giữ `source_id`, `document_id`, vị trí và mã băm SHA-256 nội dung để truy vết ngược.
- Chia đoạn giữ nguyên tiêu đề, danh sách và bảng biểu, tối đa `2.400` ký tự, không chồng lặp.
- Kích hoạt build mới luôn qua kiểm tra nhiều tầng (`status` / `validate`) và cần điểm khôi phục (*rollback point*).

### Luồng B — Hỏi đáp trực tuyến (LangGraph 8 node)

```mermaid
flowchart TD
    U["Người dùng gửi câu hỏi"] --> API["React → FastAPI"]
    API --> P["prepare: chuẩn hóa câu hỏi, giới hạn lịch sử"]
    P --> G["guard: luật an toàn, tra Redis exact cache"]
    G --> D["decide: chọn hành động tiếp theo"]
    D -->|"retrieve / retry"| R["retrieve: Dense + BM25 → RRF, Graph thêm ứng viên → BGE → RRF hạng → đóng gói"]
    R --> A["assess: kiểm tra văn bản & định danh nguồn"]
    A --> D
    D -->|"generate"| L["generate: viết câu trả lời từ bằng chứng"]
    D -->|"abstain"| N["abstain: thông báo giới hạn, không phỏng đoán"]
    D -->|"cảnh báo an toàn / cache hit"| F["finalize: định dạng, kiểm tra nguồn, xét cache"]
    L --> F
    N --> F
    F --> O["Lưu PostgreSQL → trả về giao diện"]
```

### Luồng C — Quản trị bộ tài liệu (trang quản trị)

```mermaid
flowchart LR
    AD["Admin nạp / sửa / xóa tài liệu"] --> J["Tạo job (mỗi lần 1 job)"]
    J --> B["Sao lưu manifest + build đang chạy"]
    B --> M["Cập nhật danh mục nguồn"]
    M --> NB["Build kho mới: parse → chia đoạn → embed"]
    NB --> V["Kiểm tra & kích hoạt build mới"]
    V -->|"đạt"| OK["Chuyển alias sang kho mới"]
    V -->|"lỗi"| RB["Khôi phục manifest và build cũ"]
```

- Kho cũ vẫn phục vụ chat trong suốt thời gian build; chỉ chuyển sang kho mới khi kiểm tra đạt.
- Tài liệu gốc chỉ đọc. Xóa hết tài liệu đã nạp sẽ kích hoạt lại đúng build gốc (`4ebb569e53c6117ca1b5`) mà không cần embed lại.
- Phân quyền: admin chính (`ADMIN_OWNER_EMAIL`) sửa/xóa tài liệu và bổ nhiệm admin phụ; admin phụ chỉ nạp thêm. Mọi quyền được kiểm tra ở server.

### Thông số mặc định

| Thông số | Giá trị | Ý nghĩa |
| --- | :---: | --- |
| Số lần truy xuất tối đa | **2** | 1 lần chính + tối đa 1 lần tìm bổ sung (`retry`) |
| Ứng viên mỗi kênh | **16** | Đầu vào từ Dense, BM25 và Graph trước khi hợp nhất |
| Hợp nhất kênh | **RRF `k=60` cho Dense và BM25 (`1:1`); Graph chỉ thêm ứng viên** | Cộng nghịch đảo thứ hạng (Cormack et al., 2009); đồ thị không kéo lệch thứ hạng mà để reranker chấm đoạn nó tìm thêm |
| Thứ tự đóng gói | **RRF của hạng rerank và hạng truy hồi** (`k=60`, `0.5:0.5`) | Một lần chấm sai của reranker không đủ để loại đoạn đúng |
| Ngữ cảnh đưa vào LLM | **Tối đa 9 đoạn / 10.000 ký tự** | Giữ nguyên vẹn đoạn văn kèm metadata nguồn |
| Timeout mỗi kênh | **20 s (Qdrant) / 8 s (Neo4j)** | Các kênh chạy song song; một kênh lỗi thì giữ kết quả các kênh còn lại |
| Ngân sách toàn bộ Agent | **210 s** | Dùng chung `DeadlineBudget` cho cả 8 node |

Công thức và căn cứ khoa học của từng bước nằm ở [docs/METHODS_AND_FORMULAS.md](docs/METHODS_AND_FORMULAS.md).

---

## 4. Kho tri thức

Build đang kích hoạt: **`4ebb569e53c6117ca1b5`** (Qdrant 1.20.3, 11/12/2026), ghi trong [`data/knowledge_build_manifest.json`](data/knowledge_build_manifest.json). Build này thay `7f5511b8dda3979a5552` chỉ ở cấu hình BM25 tường minh; 965 đoạn, ID đoạn và kết quả truy hồi giống hệt.

| Thành phần | Quy mô / cấu hình |
| --- | --- |
| Nguồn y khoa | **53 nguồn**, đóng trong 1 gói nguồn chuẩn hóa (`sample_data/Acne_data_source.json`, không đưa lên Git) |
| Đoạn tri thức | **965 đoạn** |
| EntityCards | **32 thẻ** thực thể thuốc |
| Đồ thị Neo4j | **1.129 node / 5.281 quan hệ**: 32 node / 27 quan hệ thực thể, 965 `KnowledgeChunk`, 53 tài liệu, 53 nguồn, 26 `ClinicalFacet` |
| Vector Dense | `models/gemini-embedding-2`, **3.072 chiều**, khoảng cách cosine |
| Vector Sparse | BM25 gốc của Qdrant (tokenizer `word`, lowercase + ASCII folding) |
| Alias | `acne_knowledge`, `acne_entities` |

Nguồn gồm hướng dẫn lâm sàng và tài liệu cho người bệnh từ **EuroGuiDerm, NICE NG198, AAD/JAAD, Bộ Y tế Việt Nam, các bệnh viện da liễu, FDA, Cochrane, BAD, DailyMed, MotherToBaby, DermNet, Cleveland Clinic, MedlinePlus và NIAMS**. Metadata chi tiết: [`data/sources/manifest.yaml`](data/sources/manifest.yaml).

> [!TIP]
> Máy đã có sẵn dữ liệu trong `data/` chỉ cần kiểm tra tính toàn vẹn, không chạy lại `build`:
>
> ```powershell
> .\.venv\Scripts\python.exe scripts\knowledge_build.py status
> .\.venv\Scripts\python.exe scripts\knowledge_build.py validate
> ```
>
> Dựng lại đồ thị Neo4j từ dữ liệu Qdrant đã kích hoạt (không gọi Embedding API). Lệnh từ chối chạy nếu dữ liệu Qdrant không thuộc build trong manifest:
>
> ```powershell
> .\.venv\Scripts\python.exe scripts\sync_knowledge_graph.py
> ```

---

## 5. Cài đặt & chạy

### 5.1. Yêu cầu

- **Git** và **Docker Desktop** (Linux containers / WSL 2 trên Windows).
- **Python 3.11.9** (theo [`.python-version`](.python-version)) và **Node.js 24** nếu chạy trực tiếp trên máy hoặc phát triển code.
- **Bắt buộc:** `GOOGLE_API_KEY` (Google AI Studio) cho `gemini-3.5-flash-lite` và `models/gemini-embedding-2`.
- **Tùy chọn:** `NVIDIA_API_KEY` để chạy đánh giá RAGAS; `LLAMA_CLOUD_API_KEY` để parse PDF bằng LlamaParse (thiếu khóa thì PDF được đọc cục bộ bằng `pypdf`); Ollama + `qwen3:8b` để dùng model cục bộ; Google OAuth Client để bật đăng nhập.
- **Phần cứng:** khuyến nghị RAM 16 GB. GPU NVIDIA có CUDA giúp reranker nhanh hơn; không có GPU thì đặt `RERANKER_DEVICE=cpu`.

### 5.2. Cách 1 — Docker Compose (khuyên dùng)

Khởi chạy đủ 6 container: `frontend`, `backend`, `postgres`, `redis`, `qdrant`, `neo4j`.

**Bước 1 — Clone và tạo `.env`:**

```powershell
git clone https://github.com/MinhHoang1403/Acne_Advisor_AI.git
Set-Location Acne_Advisor_AI
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Điền `GOOGLE_API_KEY` vào `.env`. Giữ nguyên `EMBEDDING_MODEL=models/gemini-embedding-2` và `EMBEDDING_DIMENSIONS=3072` để khớp chỉ mục Qdrant.

**Bước 2 — Tải model reranker một lần.** Backend đọc model từ cache Hugging Face trên máy (`${USERPROFILE}/.cache/huggingface/hub`, đổi được qua `HF_MODEL_CACHE_PATH`) ở chế độ chỉ đọc, không tự tải khi chạy:

```powershell
py -3.11 -m pip install huggingface-hub
py -3.11 -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

**Bước 3 — Build và khởi động:**

```powershell
docker compose config --quiet
docker compose build backend frontend
docker compose up -d
docker compose ps
```

> [!IMPORTANT]
> **Máy có GPU NVIDIA:** thêm `COMPOSE_FILE=docker-compose.yml;docker/compose.gpu.yml` vào `.env` (Linux/macOS dùng `:` thay `;`) để mọi lệnh `docker compose` tự gộp file GPU. Thiếu dòng này, backend chạy reranker trên CPU, dễ vượt timeout và quay về thứ tự RRF. Sau khi khởi động, `/health` → `checks.reranker` phải là `ok` với `device: cuda`.
>
> **Langfuse (tùy chọn):** trace gửi tới Langfuse tự host trên máy (không thuộc repo). Xem mục AI Observability trong [docs/OPERATIONS.md](docs/OPERATIONS.md).

Khi các container ở trạng thái `Up (healthy)`:

| Địa chỉ | Chức năng |
| --- | --- |
| <http://127.0.0.1:8088> | Giao diện chat |
| <http://127.0.0.1:8000/docs> | Tài liệu API (Swagger / OpenAPI); bị chặn qua đường `/api/docs` của web |
| <http://127.0.0.1:8088/api/live> | Tiến trình API còn sống |
| <http://127.0.0.1:8088/api/ready> | Các phụ thuộc cốt lõi đã sẵn sàng |
| <http://127.0.0.1:8088/api/health> | Trạng thái chi tiết từng dịch vụ |

Xem log hoặc dừng hệ thống (dữ liệu trong `data/` được giữ nguyên):

```powershell
docker compose logs --tail 80 backend frontend
docker compose stop
```

### 5.3. Cách 2 — Môi trường phát triển trên máy

**Bước 1 — Tạo `.venv` và cài thư viện.** Dự án có 2 file khóa phụ thuộc:

- [`requirements.txt`](requirements.txt): khóa chính xác **186 gói** (backend, ingestion, kiểm thử, đánh giá), là bộ CI dùng; chạy trên Windows và Linux/macOS.
- [`requirements-runtime.txt`](requirements-runtime.txt): bộ tối giản **127 gói** cho image Docker backend.

Phụ thuộc trực tiếp theo dải phiên bản nằm trong [`pyproject.toml`](pyproject.toml) (nhóm `ingestion`, `evaluation`, `dev`).

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip==26.1.2
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

Push-Location src\frontend
npm.cmd ci
Pop-Location
```

> [!TIP]
> **Windows có GPU NVIDIA:** `torch==2.13.0` trên PyPI là bản CPU (để chạy được trên mọi máy, kể cả CI). Muốn reranker chạy GPU thì cài đè bản CUDA:
>
> ```powershell
> .\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
> .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
> ```

**Bước 2 — Mở workspace.** Mở [`acne-advisor.code-workspace`](acne-advisor.code-workspace) trong VS Code để IDE dùng đúng `.venv\Scripts\python.exe`, UTF-8 và cấu hình Ruff.

**Bước 3 — Chạy chế độ phát triển:**

```powershell
docker compose stop backend frontend
.\scripts\start_local_dev.ps1
```

- Launcher bật 4 datastore Docker (`postgres`, `redis`, `qdrant`, `neo4j`), API FastAPI ở cổng **8000** (`--reload`) và Vite ở **5173**; log ghi vào `logs/local-dev/`.
- Chạy song song với backend Docker trên cổng khác: `.\scripts\start_local_dev.ps1 -ApiPort 8001`.
- Với PostgreSQL mới chưa có bảng, khởi tạo schema trước:

  ```powershell
  .\.venv\Scripts\python.exe scripts\init_schema.py
  .\.venv\Scripts\python.exe scripts\init_chat_schema.py
  ```

---

## 6. Cấu hình `.env`

[`.env.example`](.env.example) liệt kê đầy đủ biến môi trường với giá trị an toàn (không chứa khóa thật). Các nhóm chính:

| Nhóm | Biến chính | Ghi chú |
| --- | --- | --- |
| LLM (Gemini) | `GOOGLE_API_KEY`, `GOOGLE_MODEL`, `GOOGLE_FALLBACK_MODELS` | Mặc định `gemini-3.5-flash-lite`, dự phòng `gemini-3.1-flash-lite` |
| Embedding | `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Phải là `models/gemini-embedding-2` và `3072` để khớp chỉ mục |
| LLM cục bộ (Ollama) | `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `OLLAMA_NUM_GPU`, `OLLAMA_KEEP_ALIVE` | Mặc định `qwen3:8b`, ngữ cảnh 8.192; `OLLAMA_NUM_GPU` để trống = Ollama tự chia lớp lên GPU |
| Chuyển model dự phòng | `LLM_PROVIDER`, `LLM_PROVIDER_FALLBACK_ENABLED`, `LLM_FALLBACK_PROVIDER`, `DOCKER_LLM_PROVIDER_FALLBACK_ENABLED` | Provider chính và provider dự phòng khi lỗi tạm thời |
| Reranker & GraphRAG | `RERANKER_MODEL`, `RERANKER_DEVICE`, `RERANKER_PRECISION`, `GRAPH_RAG_ENABLED` | `BAAI/bge-reranker-v2-m3`, `cuda` / `bfloat16`; kênh Neo4j bật mặc định |
| Prompt | `PROMPT_VERSION` | Thuộc fingerprint pipeline; đổi giá trị thì cache câu trả lời được tách riêng |
| Datastore | `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL`, `NEO4J_URI` | Compose tự thay bằng địa chỉ mạng nội bộ Docker |
| Docker Compose | `COMPOSE_FILE`, `COMPOSE_PROFILES` | Máy có GPU: `docker-compose.yml;docker/compose.gpu.yml`; `COMPOSE_PROFILES=public` chạy thêm Cloudflare Tunnel |
| Deploy công khai | `CLOUDFLARE_TUNNEL_TOKEN` | Token tunnel, chỉ đặt trong `.env`. Xem [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) |
| Frontend & CORS | `VITE_API_URL`, `CORS_ALLOW_ORIGINS` | `VITE_API_URL=/api` (cùng origin để cookie đăng nhập hoạt động) |
| Đăng nhập & khách | `GOOGLE_OAUTH_CLIENT_ID`, `GOOGLE_OAUTH_CLIENT_SECRET`, `GOOGLE_OAUTH_REDIRECT_URI`, `GOOGLE_OAUTH_REDIRECT_URIS`, `AUTH_PUBLIC_ORIGINS`, `AUTH_SECRET_KEY`, `LOCAL_AUTH_ENABLED`, `HIBP_CHECK_ENABLED`, `GUEST_LIMITS_ENABLED`, `GUEST_QUESTION_LIMIT`, `GUEST_IP_DAILY_LIMIT` | Hướng dẫn tạo OAuth Client: [docs/AUTH.md](docs/AUTH.md) |
| Quản trị | `ADMIN_OWNER_EMAIL` | Email Google của admin chính; chỉ đặt trong `.env`, không commit |
| Đánh giá RAGAS | `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `RAGAS_JUDGE_MODEL` | Judge mặc định `nvidia/nemotron-3.5-super-vl-120b-a12b`, cố định trong cả lần chạy |
| Giám sát & parse | `OBSERVABILITY_ENABLED`, `LANGFUSE_ENABLED`, `LLAMA_CLOUD_API_KEY` | Trace Langfuse tùy chọn; LlamaParse khi nhập PDF mới (không bắt buộc) |

---

## 7. HTTP API

Entrypoint: `src.api.app:app`. Qua Nginx trong Docker, mọi đường dẫn có thêm tiền tố `/api`.

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| `GET` | `/live`, `/ready`, `/health` | Tiến trình còn sống, phụ thuộc sẵn sàng, trạng thái chi tiết |
| `GET` | `/models` | Danh sách provider/model khả dụng |
| `POST` | `/chat` | Hỏi đáp, trả JSON một lần |
| `POST` | `/chat/stream` | Hỏi đáp qua SSE (`stage` → `delta` → `complete`) |
| `GET` | `/chat/sessions` | Phiên chat của tài khoản đang đăng nhập |
| `GET` | `/chat/sessions/{session_id}/messages` | Tin nhắn của một phiên thuộc chính mình |
| `PATCH` | `/chat/sessions/{session_id}/rename`, `/chat/sessions/{session_id}/hide` | Đổi tên hoặc ẩn phiên |
| `DELETE` | `/chat/sessions/{session_id}`, `/chat/sessions` | Xóa một phiên hoặc toàn bộ lịch sử của mình |
| `GET` / `PATCH` | `/auth/me` | Trạng thái đăng nhập, hạn mức khách; sửa hồ sơ |
| `GET` | `/auth/google/login`, `/auth/google/callback` | Đăng nhập Google (OpenID Connect) |
| `POST` | `/auth/register`, `/auth/login`, `/auth/recover`, `/auth/password`, `/auth/recovery-code` | Tài khoản riêng: đăng ký, đăng nhập, khôi phục bằng mã, đổi mật khẩu, tạo mã khôi phục mới |
| `POST` | `/auth/logout` | Đăng xuất |
| `GET` / `PUT` / `DELETE` | `/admin/users...` | Quản lý tài khoản (admin) |
| `GET` / `POST` / `PATCH` / `DELETE` | `/admin/knowledge...` | Quản lý bộ tài liệu (admin; sửa/xóa chỉ admin chính) |
| `GET` | `/retrieve?q=...` | Chẩn đoán truy xuất (tắt mặc định, chỉ dùng nội bộ) |

Payload tối thiểu cho `POST /chat`:

```json
{
  "message": "Mụn đầu trắng và mụn đầu đen khác nhau ở điểm nào?",
  "conversation_history": [],
  "allow_model_fallback": false
}
```

Phản hồi gồm `answer`, `session_id`, `sources`, `source_metadata` và `metadata` (hành động đã chọn, thời gian, model thực tế).

- Mọi request `POST` / `PATCH` / `DELETE` cần header `X-Acne-CSRF: 1` và cookie phiên (đã đăng nhập) hoặc cookie khách (lấy qua `GET /auth/me`).
- Lỗi tạm thời của Gemini (timeout, `429`, `5xx`) trả HTTP **`503` / `504`** kèm `detail.code` và `retryable`; không ghi gì vào lịch sử, giao diện cho gửi lại.
- Câu trả lời dự phòng chỉ dùng khi hệ thống chạy được nhưng không thể trả lời: thiếu bằng chứng, ngoài phạm vi, hoặc sự cố truy xuất.

---

## 8. Kiểm thử & đánh giá

### Kiểm tra tự động (giống CI)

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts\check_reproducible_environment.py
.\.venv\Scripts\python.exe -m ruff check src scripts evaluation tests
.\.venv\Scripts\python.exe -m pytest -q -m "" --cov=src --cov-fail-under=70

Push-Location src\frontend
npm.cmd test
npm.cmd run lint
npm.cmd run build
Pop-Location
```

Chạy nhanh khi phát triển: `pytest -q` (bỏ test nặng đánh dấu `slow`) hoặc `pytest -q tests/retrieval` (một phân hệ).

**Khóa mã nguồn đường trả lời:** `tests/test_answer_source_lock.py` so mã băm các thư mục quyết định câu trả lời (`src/agent`, `src/retrieval`, `src/knowledge`, `src/quality`, `src/cache`, `src/integrations`, `src/resilience`, `versioning.py`) với [`data/answer_source_lock.json`](data/answer_source_lock.json). Sửa các file này thì test báo lỗi cho tới khi bạn quyết định: đổi hành vi trả lời → đổi version trong `src/observability/versioning.py`; không đổi hành vi (comment, đổi tên nội bộ) → giữ version. Cả hai trường hợp đều chạy lại `python scripts/lock_answer_sources.py`. Nhờ vậy fingerprint luôn phản ánh đúng hệ thống đang chạy.

### Đánh giá định lượng

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_all
```

Lệnh này chạy 4 bước chính: đo luật an toàn (offline), thu thập câu trả lời, chấm RAGAS và viết `REPORT.md` vào `evaluation/results/`. Ablation truy xuất chạy riêng bằng `--stages ablation`. Tinh chỉnh trên bộ phát triển bằng `--dataset evaluation/datasets/dev.json`. Chi tiết: [evaluation/README.md](evaluation/README.md).

---

## 9. Cấu trúc thư mục

```text
acne-agent-system/
├── src/
│   ├── frontend/         # Giao diện React 19 / Vite
│   ├── api/              # FastAPI: app.py (khởi tạo, health, models), chat_routes.py (hỏi đáp/SSE),
│   │                     # session_routes.py (lịch sử chat), auth_routes.py, admin_routes.py
│   ├── auth/             # Google OpenID Connect, tài khoản riêng (Argon2id), cookie phiên, CSRF, hạn mức khách, vai trò admin
│   ├── agent/            # LangGraph 8 node, quyết định hành động, prompt, luật an toàn
│   ├── retrieval/        # Dense + BM25 + Graph, RRF, BGE reranker, đóng gói ngữ cảnh
│   ├── ingestion/        # Parse, chia đoạn, provenance, nạp Qdrant/Neo4j, job quản lý bộ tài liệu
│   ├── knowledge/        # Taxonomy, EntityCards, phiên bản build tri thức
│   ├── integrations/     # Adapter Gemini, Ollama, LlamaParse
│   ├── database/         # Repository PostgreSQL và vector store Qdrant
│   ├── cache/            # Redis exact cache theo fingerprint pipeline
│   ├── quality/          # Kiểm tra cấu trúc câu trả lời và nguồn trích dẫn
│   ├── resilience/       # DeadlineBudget, timeout, retry có kiểm soát
│   └── observability/    # Trace, fingerprint pipeline, Langfuse tùy chọn
├── evaluation/           # Bộ đánh giá: datasets/ (bộ đề), mã chấm điểm, results/ (kết quả)
├── scripts/              # CLI build tri thức, khởi tạo DB, kiểm tra môi trường, launcher dev
├── tests/                # Pytest theo phân hệ
├── data/                 # Manifest nguồn, taxonomy, build manifest, nguồn phương pháp
│                         # (dữ liệu Qdrant/Neo4j/PostgreSQL/Redis và cache không đưa lên Git)
├── docs/                 # Tài liệu kỹ thuật
├── docker/               # Dockerfile backend, compose.gpu.yml
├── docker-compose.yml    # Stack 6 container (+ Cloudflare Tunnel khi bật profile public)
├── requirements.txt      # Khóa 186 gói (CI)
├── requirements-runtime.txt  # Khóa 127 gói cho image backend
├── pyproject.toml        # Phụ thuộc trực tiếp, cấu hình Ruff/Pytest
└── .env.example          # Mẫu biến môi trường
```

**Thứ tự đọc code của một lượt chat:**
`src/frontend/src/App.jsx` → `src/frontend/src/api/chatApi.js` → `src/api/chat_routes.py` → `src/agent/graph.py` → `src/agent/nodes/workflow.py` → `src/retrieval/service.py` → `src/agent/nodes/reason.py`.

---

## 10. Xử lý sự cố

| Hiện tượng | Cách xử lý |
| --- | --- |
| IDE dùng nhầm Python ngoài `.venv` | Mở lại [`acne-advisor.code-workspace`](acne-advisor.code-workspace) hoặc chọn `.venv\Scripts\python.exe` |
| PowerShell chặn `npm` / `.ps1` | Dùng `npm.cmd` thay cho `npm` |
| `torch.cuda.is_available()` trả `False` | Kiểm tra driver (`nvidia-smi`), cài bản PyTorch `cu130` (Mục 5.3) hoặc đặt `RERANKER_DEVICE=cpu` |
| Backend báo thiếu model BGE | Tải `BAAI/bge-reranker-v2-m3` (Mục 5.2) và kiểm tra `HF_MODEL_CACHE_PATH` |
| `/ready` trả `503` | Mở `/health` xem dịch vụ nào chưa sẵn sàng (Qdrant, alias `acne_knowledge`, `GOOGLE_API_KEY`). Nếu `checks.ollama` báo `unavailable` khi đang bật `LLM_PROVIDER_FALLBACK_ENABLED=true` (thường gặp sau khi khởi động lại máy): mở ứng dụng Ollama, backend tự chuyển `healthy` ở lần kiểm tra kế tiếp |
| Khách nhận `guest_limit_reached` | Đã hết 3 câu (hoặc IP hết 20 câu/ngày): đăng nhập Google, hoặc khi chạy riêng trên máy đặt `GUEST_LIMITS_ENABLED=false` rồi `docker compose up -d backend` |
| Trang quản trị báo đang có job (`job_running`) | Mỗi lần chỉ một job cập nhật kho; đợi job hiện tại xong (theo dõi tiến trình trong tab Bộ tài liệu) |
| `429 RESOURCE_EXHAUSTED` | Gemini Free Tier giới hạn số request mỗi phút và mỗi ngày (mỗi câu hỏi tốn khoảng 3 request); đợi rồi gửi lại |
| `checks.reranker` báo `degraded` (`device: cpu`) | Backend chưa được cấp GPU: đặt `COMPOSE_FILE` (Mục 5.2) rồi `docker compose up -d backend` |
| Domain báo lỗi Cloudflare 1033/502 | Máy, Docker hoặc container `acne_cloudflared` chưa chạy: `docker compose up -d` (cần `COMPOSE_PROFILES=public` và `CLOUDFLARE_TUNNEL_TOKEN` trong `.env`), xem `docker compose logs cloudflared` |
| Đăng nhập trên domain báo `redirect_uri_mismatch` | Thêm `https://acneadvisorai.xyz/api/auth/google/callback` vào OAuth client trên Google Console và vào `GOOGLE_OAUTH_REDIRECT_URIS` |
| Docker Desktop treo | Thường do thiếu RAM (backend khoảng 1,8 GB); đóng bớt ứng dụng rồi khởi động lại Docker Desktop |

---

## 11. Giới hạn & tài liệu chuyên sâu

- **Dữ liệu:** kho tri thức gồm 53 nguồn chọn lọc về mụn và chăm sóc da, không bao phủ toàn bộ chuyên ngành da liễu.
- **Triển khai:** Compose chỉ mở cổng trên `127.0.0.1`; truy cập từ Internet đi qua Cloudflare Tunnel tới máy cá nhân, nên web chỉ hoạt động khi máy và Docker đang chạy. Bản deploy thử nghiệm tắt giới hạn khách và không có CAPTCHA ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).
- **Độ trễ:** mỗi câu hỏi gọi LLM trung bình 2,62 lần (quyết định → truy xuất → quyết định lần 2 → sinh). Đo thật qua domain ngày 2026-12-07: chữ đầu tiên hiện sau khoảng 7–10 s (n = 4, Gemini Free Tier; cách đo ở [docs/OPERATIONS.md](docs/OPERATIONS.md)).
- **Quy mô:** backend chạy 1 worker; khóa chống gửi trùng và hàng đợi job quản trị nằm trong bộ nhớ của process, reranker BGE chiếm GPU trong cùng process. Phù hợp nhóm người dùng nhỏ trên một máy; muốn chạy nhiều worker phải chuyển khóa sang Redis và tách reranker ra dịch vụ riêng.
- **Kênh Graph (Neo4j):** trong ablation, cấu hình không Graph (`dense_bm25_rerank`, Recall@3 0.738) và đầy đủ (`full`, 0.713) có khoảng tin cậy 95% chồng nhau, nên Graph **chưa tạo khác biệt có ý nghĩa thống kê** trên kho 965 đoạn; reranker mới là thành phần tăng Recall@3 rõ (0.600 → 0.738). Graph được giữ như kênh cấu trúc fail-open đã đo lường ([evaluation/results/REPORT.md](evaluation/results/REPORT.md)).
- **Giấy phép:** mã nguồn theo MIT (`pyproject.toml`); nội dung tài liệu y khoa thuộc bản quyền của từng nhà xuất bản gốc.

| Tài liệu | Nội dung |
| --- | --- |
| [RULES.md](RULES.md) | Quy tắc chất lượng code, Docker, Git, chống bịa số liệu |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Kiến trúc thành phần, luồng 8 node, quy trình build tri thức |
| [docs/METHODS_AND_FORMULAS.md](docs/METHODS_AND_FORMULAS.md) · [`data/method_sources.json`](data/method_sources.json) | Công thức Dense, BM25, RRF, reranking và căn cứ khoa học |
| [docs/CODE_GUIDE_VI.md](docs/CODE_GUIDE_VI.md) | Hướng dẫn đọc từng module bằng tiếng Việt |
| [docs/SAFETY.md](docs/SAFETY.md) | Luật an toàn lâm sàng |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | Kiểm tra, vận hành Docker, giám sát Langfuse |
| [docs/AUTH.md](docs/AUTH.md) | Đăng nhập Google và tài khoản riêng, phân quyền, chế độ khách |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Kế hoạch và quy trình deploy công khai qua Cloudflare Tunnel |
| [evaluation/README.md](evaluation/README.md) | Bộ đánh giá, chỉ số và cách chạy |
