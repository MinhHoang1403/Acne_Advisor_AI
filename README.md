<!-- markdownlint-configure-file
{"MD013":{"tables":false,"code_blocks":false}}
-->

# Acne Advisor AI

**Trợ lý tra cứu thông tin về mụn trứng cá và chăm sóc da liên quan bằng tiếng Việt, vận hành theo kiến trúc Agentic RAG có kiểm chứng nguồn bằng chứng.**

Hệ thống tiếp nhận câu hỏi tiếng Việt qua giao diện web, thực hiện truy xuất lai 3 kênh (**Hybrid GraphRAG**: ngữ nghĩa Dense + từ khóa BM25 + đồ thị y khoa Neo4j) trên kho tài liệu chuẩn hóa, xếp hạng lại bằng Cross-Encoder và tự đánh giá mức độ đầy đủ bằng chứng trước khi tổng hợp câu trả lời kèm trích dẫn nguồn rõ ràng. Nếu bằng chứng chưa đủ hoặc câu hỏi thuộc tình huống cần thăm khám/cấp cứu, hệ thống có thể tìm bổ sung tối đa một lần hoặc chủ động từ chối an toàn (*safe abstention*) thay vì suy đoán.

> [!NOTE]
> **Phạm vi sử dụng:** Đây là hệ thống hỗ trợ tra cứu thông tin và nghiên cứu phát triển cục bộ, **chưa được kiểm định lâm sàng**; hệ thống **không** chẩn đoán bệnh lý, **không** kê đơn/tính liều thuốc cá nhân hóa và **không** phân tích ảnh da.

---

## Mục lục

- [1. Tính năng chính](#1-tính-năng-chính)
- [2. Kết quả đánh giá định lượng (RAGAS)](#2-kết-quả-đánh-giá-định-lượng-ragas)
- [3. Kiến trúc hệ thống & luồng xử lý](#3-kiến-trúc-hệ-thống--luồng-xử-lý)
- [4. Kho tri thức & dữ liệu](#4-kho-tri-thức--dữ-liệu)
- [5. Hướng dẫn cài đặt & sử dụng cho người mới](#5-hướng-dẫn-cài-đặt--sử-dụng-cho-người-mới)
  - [5.1. Yêu cầu tiên quyết](#51-yêu-cầu-tiên-quyết)
  - [5.2. Cách 1 — Chạy nhanh trọn bộ bằng Docker Compose (Khuyên dùng)](#52-cách-1--chạy-nhanh-trọn-bộ-bằng-docker-compose-khuyên-dùng)
  - [5.3. Cách 2 — Cài đặt môi trường phát triển cục bộ trên host](#53-cách-2--cài-đặt-môi-trường-phát-triển-cục-bộ-trên-host)
- [6. Cấu hình biến môi trường (`.env`)](#6-cấu-hình-biến-môi-trường-env)
- [7. Tham chiếu HTTP API](#7-tham-chiếu-http-api)
- [8. Kiểm thử phần mềm & chạy đánh giá RAGAS](#8-kiểm-thử-phần-mềm--chạy-đánh-giá-ragas)
- [9. Cấu trúc mã nguồn](#9-cấu-trúc-mã-nguồn)
- [10. Xử lý sự cố thường gặp](#10-xử-lý-sự-cố-thường-gặp)
- [11. Giới hạn & tài liệu chuyên sâu](#11-giới-hạn--tài-liệu-chuyên-sâu)

---

## 1. Tính năng chính

- **Tra cứu y khoa bám sát bằng chứng:** Trả lời các câu hỏi về phân loại tổn thương mụn, cơ chế bệnh sinh, so sánh hoạt chất, nguyên tắc điều trị, an toàn thuốc (mang thai, xét nghiệm theo dõi, tương tác) và chăm sóc da kèm nguồn trích dẫn minh bạch.
- **Hỏi tiếp nối theo ngữ cảnh hội thoại:** Tận dụng lịch sử hội thoại có kiểm soát độ dài để hiểu đúng câu hỏi nối tiếp của người dùng.
- **Kiểm soát Agentic RAG hữu hạn:** Cho phép mô hình chọn hành động (`retrieve`, `retry`, `generate`, `abstain`) ở định dạng JSON có ràng buộc; tầng Python xác thực chặt chẽ số vòng lặp, ngân sách thời gian, danh sách nguồn hợp lệ (`source_allowlist`) và điều kiện lưu cache.
- **Từ chối an toàn & phát hiện tình huống khẩn cấp:** Tự động chặn và khuyến cáo đi cấp cứu/thăm khám bác sĩ với các triệu chứng nguy hiểm hoặc yêu cầu kê đơn/tính liều thuốc cá nhân hóa, đồng thời từ chối lịch sự các câu hỏi ngoài miền da liễu.
- **Linh hoạt nhà cung cấp LLM:** Hỗ trợ Gemini (mặc định `gemini-3.5-flash-lite`) và Ollama cục bộ (như `qwen3:8b`), kèm tùy chọn fallback an toàn khi cấu hình cho phép.
- **Quản lý phiên trò chuyện đầy đủ:** Tạo mới, đổi tên, ẩn và đồng bộ lịch sử trò chuyện trong PostgreSQL; tối ưu tốc độ phản hồi bằng Redis exact cache.

---

## 2. Kết quả đánh giá định lượng (RAGAS)

Hệ thống tích hợp bộ benchmark chuẩn **100 kịch bản tiếng Việt** tại [`evaluation/dataset.json`](evaluation/dataset.json) (80 ca trả lời dựng từ đoạn kho được bốc ngẫu nhiên có phân tầng theo 53 nguồn, mỗi ca gắn một đoạn chuẩn `reference_context_ids`; 20 ca không được trả lời: 8 an toàn có mức độ kỳ vọng, 6 thiếu bằng chứng, 6 ngoài phạm vi; gồm câu đơn lượt, văn nói người bệnh, tên biệt dược và hội thoại đa lượt) theo khung **RAGAS** (*Retrieval Augmented Generation Assessment*, Es et al., 2023, `arXiv:2309.15217`).

Để tránh thiên vị tự chấm, quá trình đánh giá tách biệt hoàn toàn giữa **System LLM** (`gemini-3.5-flash-lite`) và **Judge LLM độc lập** qua NVIDIA NIM (judge chính `nvidia/nemotron-3.5-super-vl-120b-a12b`; dự phòng `mistralai/mistral-large-4-1t-a52b` → `nvidia/nemotron-3-ultra-550b-a55b`), embedding `models/gemini-embedding-2`, trên Knowledge Build **`7f5511b8dda3979a5552`**.

> **Chưa có kết quả hiện hành.** Kết quả cũ (chạy ngày 2026-11-27) đã được gỡ vì hệ thống đã thay đổi sau đó (thứ tự luật an toàn, định danh pipeline) nên không còn đại diện cho code hiện tại. Bảng điểm sẽ được cập nhật sau **một lần chạy đánh giá đầy đủ duy nhất** khi việc chỉnh sửa hệ thống hoàn tất, gồm bộ 100 ca RAGAS và các cấu hình ablation trong `evaluation/ablation.py`.

- **Quy ước chấm:** ca cần trả lời nhưng hệ thống từ chối/fallback bị tính `0.0` cho Faithfulness, Answer Relevancy và Answer Correctness (không loại khỏi mẫu số). Từ phiên bản runner hiện tại, file kết quả ghi rõ judge thực tế đã chấm từng metric (`metric_judge_models`, `judge_model_usage`).
- **Chỉ số không dùng LLM:** ID Context Recall/Precision (RAGAS `IDBasedContextRecall`/`IDBasedContextPrecision`) đo hệ thống có lấy đúng đoạn chuẩn không; ca từ chối được chấm đúng loại và đúng mức độ luật an toàn. Mỗi trung bình kèm khoảng tin cậy 95% bằng bootstrap.
- **Giới hạn cần lưu ý:** điểm LLM do judge chấm tự động, chưa được hiệu chuẩn với người chấm trên dữ liệu y khoa tiếng Việt; đáp án chuẩn do một người soạn từ đoạn hạt giống. Bộ 100 ca được dựng mới sau khi khóa hệ thống và không dùng để tinh chỉnh; không so sánh trực tiếp được với các bộ trước đây.
- **Hướng dẫn chạy bộ đánh giá 100 ca mới nhất:** xem [tài liệu đánh giá RAGAS](evaluation/README.md) và [notebook đánh giá 100 ca](evaluation/ragas_evaluation.ipynb).

---

## 3. Kiến trúc hệ thống & luồng xử lý

Hệ thống tách biệt rạch ròi giữa **quy trình chuẩn bị kho tri thức (ngoại tuyến)** và **quy trình hỏi-đáp trực tuyến**. Khi người dùng chat, API chỉ đọc chỉ mục Qdrant đã được kiểm định và kích hoạt; không tự crawl web hay thay đổi dữ liệu nền.

### Thành phần công nghệ

| Thành phần | Công nghệ sử dụng | Vai trò trong hệ thống |
| --- | --- | --- |
| **Giao diện web** | React 19, Vite, Nginx | Chat SSE thời gian thực (tiến trình từng bước + streaming 60fps), quản lý phiên, chọn model, trích dẫn nguồn |
| **Backend API** | FastAPI, Uvicorn | Kiểm tra hợp lệ đầu vào, điều phối Agent, quản lý HTTP và lịch sử |
| **Điều phối Agent** | LangGraph (8 node) | Vòng lặp truy xuất hữu hạn, thực thi chuyển trạng thái |
| **Sinh ngôn ngữ** | Google Gemini / Ollama | Chọn bước xử lý (`action_decision`) và tổng hợp câu trả lời |
| **Truy xuất kết hợp (3 kênh)** | Qdrant Dense + BM25 + Neo4j GraphRAG | Tìm kiếm đồng thời theo ngữ nghĩa, từ khóa và đồ thị thực thể/khía cạnh lâm sàng |
| **Xếp hạng lại (Reranker)** | `BAAI/bge-reranker-v2-m3` | Chấm điểm cặp câu hỏi–đoạn văn & mở rộng bảng kế cận (`NEXT_CHUNK`) trên GPU/CPU |
| **Lưu trữ hội thoại** | PostgreSQL | Lưu phiên chat và nội dung tin nhắn |
| **Cache phản hồi** | Redis (v10) | Exact cache câu trả lời đủ điều kiện theo phiên bản pipeline |
| **Đồ thị tri thức 2 tầng** | Neo4j, EntityCards | Đồ thị chuẩn hóa 32 thực thể thuốc + đồ thị từ vựng/lâm sàng 965 đoạn tri thức |

> [!IMPORTANT]
> Mọi đoạn chứng cứ từ kênh đồ thị Neo4j (`KnowledgeChunk`) đều được đồng bộ 1-1 từ đúng các đoạn văn bản đã kiểm duyệt trong Qdrant (`point_id == chunk_id`), đi qua RRF và BGE Reranker trước khi đóng gói ngữ cảnh; hệ thống **tuyệt đối không** dùng siêu dữ liệu rời rạc chưa có nguồn để tự suy diễn y khoa.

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

- Mỗi đoạn kiến thức giữ đầy đủ `source_id`, `document_id`, vị trí và mã băm SHA-256 nội dung để truy vết ngược.
- Chia đoạn bảo toàn tiêu đề, danh sách, bảng biểu với giới hạn `2.400` ký tự Unicode (không chồng lặp).
- Kích hoạt build mới luôn kiểm tra đa tầng (`status` / `validate`) và yêu cầu điểm khôi phục (*rollback point*).

### Luồng B — Xử lý câu hỏi trực tuyến (LangGraph 8 node)

```mermaid
flowchart TD
    U["Người dùng gửi câu hỏi"] --> API["React → FastAPI"]
    API --> P["prepare: chuẩn hóa câu hỏi, giới hạn lịch sử"]
    P --> G["guard: kiểm tra quy tắc an toàn, tra Redis exact cache"]
    G --> D["decide: chọn bước tiếp theo"]
    D -->|"retrieve / retry"| R["retrieve: Dense + BM25 + Neo4j Graph → RRF → BGE + NEXT_CHUNK → đóng gói"]
    R --> A["assess: kiểm tra văn bản & định danh nguồn"]
    A --> D
    D -->|"generate"| L["generate: tổng hợp câu trả lời từ bằng chứng"]
    D -->|"abstain"| N["abstain: thông báo giới hạn an toàn, không phỏng đoán"]
    D -->|"cảnh báo an toàn / cache hit"| F["finalize: định dạng, kiểm tra cấu trúc/nguồn, xét cache"]
    L --> F
    N --> F
    F --> O["Lưu lịch sử PostgreSQL → Trả về giao diện"]
```

### Chính sách & giới hạn mặc định

| Tham số kỹ thuật | Giá trị mặc định | Ý nghĩa vận hành |
| --- | :---: | --- |
| Số lần truy xuất tối đa | **2 lần** | 1 lần tìm chính + tối đa 1 lần tìm bổ sung (`retry`) |
| Số ứng viên mỗi kênh | **16 đoạn** | Đầu vào từ mỗi kênh Dense, BM25 và Neo4j Graph trước khi hợp nhất |
| Ngữ cảnh đưa vào LLM | **Tối đa 9 đoạn / 10.000 ký tự** | Giữ nguyên vẹn đoạn văn kèm metadata nguồn; hỗ trợ nối bảng liền kề (`NEXT_CHUNK`) |
| Thuật toán hợp nhất | **Tri-Channel RRF (`k=60`, `1.0 : 1.0 : 0.85`)** | Kết hợp thứ hạng từ Dense, BM25 và Neo4j Graph độc lập với thang điểm |
| Timeout mỗi kênh truy xuất | **20 giây (Qdrant) / 8 giây (Neo4j)** | Ba kênh chạy song song độc lập; lỗi 1 kênh tự động fail-open giữ kết quả còn lại |
| Tổng ngân sách xử lý Agent | **210 giây** | Dùng chung `DeadlineBudget` xuyên suốt toàn bộ 8 node |

---

## 4. Kho tri thức & dữ liệu

Thông tin build đang kích hoạt được lưu trong [`data/knowledge_build_manifest.json`](data/knowledge_build_manifest.json) với mã định danh **`7f5511b8dda3979a5552`**:

| Tài sản tri thức | Quy mô / cấu hình hiện hành |
| --- | --- |
| **Gói nguồn chuẩn hóa** | 1 gói nguồn tổng hợp ([`Acne_data_source.json`](sample_data/Acne_data_source.json), quy tụ **53 nguồn y khoa**) |
| **Knowledge chunks** | **965 đoạn** văn bản y khoa chuẩn hóa |
| **EntityCards** | **32 thẻ** thực thể |
| **Đồ thị Neo4j (2 tầng)** | **1.129 node / 5.281 quan hệ** (gồm **32 node / 27 quan hệ** thực thể gốc + **965 `KnowledgeChunk`**, **53 nguồn/tài liệu**, **26 `ClinicalFacet`**) |
| **Vector Dense** | `models/gemini-embedding-2`, **3.072 chiều**, khoảng cách `cosine` |
| **Vector Sparse** | **BM25 gốc của Qdrant** (tokenizer `word`, lowercase + ASCII folding) |
| **Alias logic** | `acne_knowledge`, `acne_entities` |

Các nguồn y khoa trong bộ dữ liệu gồm hướng dẫn lâm sàng và tài liệu giáo dục bệnh nhân từ **EuroGuiDerm, NICE NG198, AAD/JAAD, Bộ Y tế Việt Nam, các Bệnh viện Da liễu, FDA, Cochrane, BAD, DailyMed, MotherToBaby, DermNet, Cleveland Clinic, MedlinePlus và NIAMS**. Chi tiết metadata nằm tại [`data/sources/manifest.yaml`](data/sources/manifest.yaml).

> [!TIP]
> Với máy đã có sẵn kho dữ liệu `data/`, luôn kiểm tra tính toàn vẹn bằng hai lệnh sau (không chạy lại `build` một cách không cần thiết):
> ```powershell
> .\.venv\Scripts\python.exe scripts\knowledge_build.py status
> .\.venv\Scripts\python.exe scripts\knowledge_build.py validate
> ```
>
> Khi cần dựng lại đồ thị 2 tầng trên Neo4j từ dữ liệu Qdrant đã kích hoạt (không gọi Embedding API), chạy `scripts\sync_knowledge_graph.py`. Lệnh này **ghi** vào Neo4j, từ chối chạy nếu điểm Qdrant không thuộc build trong manifest, và lưu số nút/quan hệ cùng hash bộ luật đồ thị (`catalog_hash`) vào `activation.lexical_graph` của [`data/knowledge_build_manifest.json`](data/knowledge_build_manifest.json).
>
> ```powershell
> .\.venv\Scripts\python.exe scripts\sync_knowledge_graph.py
> ```

---

## 5. Hướng dẫn cài đặt & sử dụng cho người mới

### 5.1. Yêu cầu tiên quyết

- **Git** và **Docker Desktop** (đã bật Linux containers / WSL 2 trên Windows).
- **Python 3.11** (khuyên dùng đúng bản **`3.11.9`** theo [`.python-version`](.python-version)) và **Node.js 24** (`npm`) nếu chạy trực tiếp trên máy host hoặc phát triển code.
- **API Key bắt buộc:** `GOOGLE_API_KEY` (từ Google AI Studio để dùng `gemini-3.5-flash-lite` và `models/gemini-embedding-2`).
- **API Key tùy chọn:** `NVIDIA_API_KEY` (nếu chạy đánh giá RAGAS 100 ca bằng Judge NIM), `LLAMA_CLOUD_API_KEY` (nếu parse PDF nguồn mới).
- **Phần cứng:** RAM tối thiểu 16 GB khuyến nghị; có GPU NVIDIA hỗ trợ CUDA giúp reranker BGE chạy nhanh hơn (tự động fallback về CPU/FP32 nếu không có GPU).

---

### 5.2. Cách 1 — Chạy nhanh trọn bộ bằng Docker Compose (Khuyên dùng)

Cách này khởi chạy toàn bộ 6 container (`frontend`, `backend`, `postgres`, `redis`, `qdrant`, `neo4j`) mà không cần tự cấu hình dịch vụ rời rạc.

#### Bước 1: Clone mã nguồn và tạo file `.env`

```powershell
git clone https://github.com/MinhHoang1403/Acne_Advisor_AI.git
Set-Location Acne_Advisor_AI
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Mở file `.env` và điền **`GOOGLE_API_KEY`** của bạn (giữ nguyên `EMBEDDING_MODEL=models/gemini-embedding-2` và `EMBEDDING_DIMENSIONS=3072` để khớp với chỉ mục Qdrant).

#### Bước 2: Chuẩn bị cache model Reranker (`BAAI/bge-reranker-v2-m3`)

Container backend nạp model reranker từ cache cục bộ gắn read-only tại `${USERPROFILE}/.cache/huggingface/hub` (có thể đổi qua `HF_MODEL_CACHE_PATH` trong `.env`), không tự tải lúc runtime. Nếu máy chưa từng tải model này, hãy tải trước một lần bằng Python 3.11:

```powershell
py -3.11 -m pip install huggingface-hub
py -3.11 -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-v2-m3')"
```

#### Bước 3: Build image và khởi động hệ thống

```powershell
docker compose config --quiet
docker compose build backend frontend

# Nếu máy chạy CPU thông thường:
docker compose up -d

# HOẶC nếu máy có GPU NVIDIA hỗ trợ Docker GPU (dùng thay lệnh trên):
docker compose -f docker-compose.yml -f docker/compose.gpu.yml up -d

# Kiểm tra trạng thái toàn bộ container:
docker compose ps
```

> [!IMPORTANT]
> **Máy có GPU:** thêm dòng `COMPOSE_FILE=docker-compose.yml;docker/compose.gpu.yml` vào `.env` (Linux/macOS dùng dấu `:` thay `;`) để mọi lệnh `docker compose` tự gộp file GPU. Thiếu dòng này, `docker compose up -d` tạo backend không có GPU: reranker chạy CPU, vượt timeout và âm thầm quay về thứ tự RRF. Sau khi khởi động, mở `/health` → `checks.reranker` phải là `ok` với `device: cuda`; `degraded` nghĩa là reranker đang không chạy trên GPU.
>
> **Langfuse (tùy chọn):** trace gửi tới bộ Langfuse dùng chung trên máy (`C:\Langfuse`, <http://localhost:3000>, không thuộc repo); điền khóa của project "Acne Advisor AI" vào `.env`. Xem [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).

Khi toàn bộ 6 container chuyển sang trạng thái `Up (healthy)`, truy cập các địa chỉ sau:

| Đường dẫn | Chức năng |
| --- | --- |
| <http://127.0.0.1:8088> | **Giao diện chat Acne Advisor AI** |
| <http://127.0.0.1:8000/docs> | Tài liệu API tương tác (Swagger / OpenAPI) |
| <http://127.0.0.1:8088/api/live> | Kiểm tra tiến trình API đang chạy |
| <http://127.0.0.1:8088/api/ready> | Kiểm tra các phụ thuộc cốt lõi đã sẵn sàng |
| <http://127.0.0.1:8088/api/health> | Xem chi tiết trạng thái từng dịch vụ (Qdrant, DB, LLM, Redis...) |

Để xem log hoặc dừng hệ thống an toàn (vẫn giữ nguyên dữ liệu trong `data/`):

```powershell
docker compose logs --tail 80 backend frontend
docker compose stop
```

---

### 5.3. Cách 2 — Cài đặt môi trường phát triển cục bộ trên host

#### Bước 1: Tạo môi trường ảo `.venv` và cài đúng bộ thư viện

Dự án có đúng 2 file phụ thuộc:

- **[`requirements.txt`](requirements.txt):** khóa phiên bản chính xác toàn bộ 196 gói (backend, ingestion, kiểm thử, đánh giá RAGAS/Jupyter) đã qua GitHub Actions CI. Hỗ trợ Windows và Linux/macOS (có marker `sys_platform == "win32"` cho `pywin32`).
- **[`requirements-runtime.txt`](requirements-runtime.txt):** bộ khóa tối giản cho riêng image Docker backend trên Linux (không có công cụ test/parse/notebook).

Danh sách phụ thuộc trực tiếp theo dải phiên bản nằm trong [`pyproject.toml`](pyproject.toml) (nhóm tùy chọn `ingestion`, `evaluation`, `dev`).

Chạy lệnh sau tại thư mục gốc để cài đặt chuẩn xác:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip==26.1.2

# Cài chính xác bộ thư viện đã kiểm chứng CI:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Cài đặt thư viện giao diện Frontend:
Push-Location src\frontend
npm.cmd ci
Pop-Location
```

> [!TIP]
> **Dành cho máy Windows có GPU NVIDIA:** Gói `torch==2.13.0` mặc định trên PyPI là bản CPU để đảm bảo tương thích trên mọi máy không có GPU (kể cả runner CI). Nếu bạn muốn reranker `BAAI/bge-reranker-v2-m3` chạy tăng tốc bằng GPU CUDA trên Windows, cài đè PyTorch bản CUDA sau bước trên:
> ```powershell
> .\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
> .\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
> ```
> Nếu không dùng GPU, đặt `RERANKER_DEVICE=cpu` trong `.env`.

#### Bước 2: Mở Workspace chuẩn trong VS Code / Antigravity

Chọn **File → Open Workspace from File…** và mở [`acne-advisor.code-workspace`](acne-advisor.code-workspace) để IDE tự trỏ đúng `.venv\Scripts\python.exe`, UTF-8 và cấu hình Ruff/Jupyter.

#### Bước 3: Khởi động ứng dụng ở chế độ phát triển

Dừng 2 container `backend` và `frontend` (nếu đang chạy bằng Docker) rồi chạy launcher phát triển cục bộ:

```powershell
docker compose stop backend frontend
.\scripts\start_local_dev.ps1
```

- Launcher tự động bật 4 datastore Docker (`postgres`, `redis`, `qdrant`, `neo4j`), API FastAPI tại cổng **`8000`** (`--reload`) và Frontend Vite tại **`5173`**; ghi log tại `logs/local-dev/`.
- Có thể chạy song song với backend Docker trên cổng khác: `.\scripts\start_local_dev.ps1 -ApiPort 8001`.
- Nếu chạy trên một PostgreSQL hoàn toàn mới chưa có bảng, khởi tạo schema trước:
  ```powershell
  .\.venv\Scripts\python.exe scripts\init_schema.py
  .\.venv\Scripts\python.exe scripts\init_chat_schema.py
  ```

---

## 6. Cấu hình biến môi trường (`.env`)

File [`.env.example`](.env.example) chứa đầy đủ toàn bộ mẫu biến môi trường an toàn (không chứa mật khẩu/API key thật). Các nhóm biến quan trọng nhất:

| Nhóm cấu hình | Biến chính | Mô tả ngắn gọn |
| --- | --- | --- |
| **LLM Hệ thống (Gemini)** | `GOOGLE_API_KEY`, `GOOGLE_MODEL`, `GOOGLE_FALLBACK_MODELS` | Model trả lời chính mặc định `gemini-3.5-flash-lite`; model dự phòng `gemini-3.1-flash-lite` |
| **Embedding** | `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Phải giữ `models/gemini-embedding-2` và `3072` để khớp với chỉ mục Qdrant |
| **Đánh giá RAGAS (NVIDIA NIM)** | `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`, `RAGAS_JUDGE_PROVIDER`, `RAGAS_JUDGE_MODEL`, `RAGAS_FALLBACK_JUDGE_MODELS` | Judge độc lập mặc định `nvidia/nemotron-3.5-super-vl-120b-a12b` (dự phòng `mistralai/mistral-large-4-1t-a52b`, `nvidia/nemotron-3-ultra-550b-a55b`) |
| **LLM Cục bộ (Ollama)** | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Mặc định `qwen3:8b`; tùy chọn thay thế hoặc fallback khi cài Ollama trên host |
| **Reranker & GraphRAG** | `RERANKER_MODEL`, `RERANKER_DEVICE`, `GRAPH_RAG_ENABLED`, `GRAPH_RAG_WEIGHT`, `GRAPH_RAG_NEIGHBOR_EXPANSION_ENABLED` | Cross-Encoder `BAAI/bge-reranker-v2-m3` (`cuda`/`bfloat16`) kết hợp kênh đồ thị Neo4j (trọng số `0.85`, fail-open) |
| **Datastore** | `DATABASE_URL`, `REDIS_URL`, `QDRANT_URL`, `NEO4J_URI` | Kết nối PostgreSQL, Redis, Qdrant và Neo4j (Compose tự override URL nội bộ Docker) |
| **Docker Compose** | `COMPOSE_FILE` | Máy có GPU đặt `docker-compose.yml;docker/compose.gpu.yml` để backend luôn được cấp GPU |
| **Frontend & CORS** | `VITE_API_URL`, `CORS_ALLOW_ORIGINS` | Không đưa thông tin mật vào biến `VITE_*` |
| **Giám sát & Parse** | `OBSERVABILITY_ENABLED`, `LANGFUSE_ENABLED`, `LLAMA_CLOUD_API_KEY` | Trace nội bộ JSONL / Langfuse tùy chọn; LlamaParse dùng khi nhập tài liệu PDF mới |

---

## 7. Tham chiếu HTTP API

Entrypoint chính: `src.api.app:app` (qua Nginx Docker thêm tiền tố `/api`).

| Method | Endpoint | Chức năng |
| --- | --- | --- |
| `GET` | `/live`, `/ready`, `/health` | Liveness, kiểm tra phụ thuộc cốt lõi và báo cáo chi tiết |
| `GET` | `/models` | Danh sách provider/model khả dụng |
| `POST` | `/chat` | Gửi câu hỏi + lịch sử hội thoại để nhận tư vấn có nguồn (JSON đồng bộ) |
| `POST` | `/chat/stream` | Gửi câu hỏi nhận luồng SSE thời gian thực (`stage` → `delta` → `complete`) |
| `GET` | `/chat/sessions` | Liệt kê danh sách phiên trò chuyện |
| `GET` | `/chat/sessions/{session_id}/messages` | Lấy lịch sử tin nhắn theo phiên |
| `PATCH` | `/chat/sessions/{session_id}/rename`, `/chat/sessions/{session_id}/hide` | Đổi tên hoặc ẩn phiên chat |
| `POST` | `/chat/sessions/sync` | Đồng bộ lịch sử trò chuyện |
| `DELETE` | `/chat/sessions` | Xóa lịch sử chat và cache câu trả lời liên quan |
| `GET` | `/retrieve?q=...` | Chẩn đoán truy xuất (mặc định tắt, dành cho kiểm tra nội bộ) |

Ví dụ payload tối thiểu cho `POST /chat`:

```json
{
  "message": "Mụn đầu trắng và mụn đầu đen khác nhau ở điểm nào?",
  "conversation_history": [],
  "allow_model_fallback": false
}
```

Phản hồi trả về gồm `answer`, `session_id`, `sources`, `source_metadata` và `metadata` (chi tiết hành động, thời gian, model thực tế đã sinh câu trả lời).

- **Lỗi tạm thời của Gemini** (timeout, `429`, `5xx`, hết hạn mức) ở bước chọn hành động hay bước sinh câu trả lời đều trả HTTP **`503`/`504`** kèm `detail.code` và `retryable`; không có gì được lưu vào lịch sử, giao diện cho phép gửi lại cùng câu hỏi.
- **Câu trả lời dự phòng** chỉ dùng khi hệ thống có phản hồi nhưng không thể trả lời: thiếu bằng chứng ("chưa đủ cơ sở y khoa"), ngoài phạm vi, hoặc sự cố truy xuất/câu sinh bị hỏng ("hệ thống đang gặp sự cố kỹ thuật tạm thời").
- **`/health`** có thêm `checks.reranker` (thiết bị/độ chính xác thật của BGE reranker) bên cạnh Qdrant, Neo4j, PostgreSQL, Redis, Ollama, embedding, generation và Langfuse.

---

## 8. Kiểm thử phần mềm & chạy đánh giá RAGAS

### Kiểm tra tự động (Backend, Contract & Frontend)

```powershell
# Kiểm tra phụ thuộc, lint, unit test và hợp đồng release
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check src scripts evaluation tests
.\.venv\Scripts\python.exe -m pytest -q                 # nhanh, bỏ test nặng đánh dấu slow
.\.venv\Scripts\python.exe -m pytest -q -m "" --cov=src --cov-fail-under=70  # đầy đủ như CI
.\.venv\Scripts\python.exe -m pytest -q tests/retrieval  # chỉ một phân hệ
.\.venv\Scripts\python.exe scripts\check_reproducible_environment.py
.\.venv\Scripts\python.exe scripts\check_release_readiness.py --mode offline
.\.venv\Scripts\python.exe scripts\inspect_runtime_readiness.py

# Kiểm tra Frontend
Push-Location src\frontend
npm.cmd test
npm.cmd run lint
npm.cmd run build
Pop-Location
```

### Đo luật an toàn và Ablation tầng truy xuất

```powershell
# Bộ đo độc lập (held-out 57 ca), chạy offline < 0.5 giây, 0 tốn quota
.\.venv\Scripts\python.exe -m evaluation.safety_adversarial

# Ablation tầng truy xuất tất định (Recall@K, MRR, NDCG@K trên 8 cấu hình, ~35 giây)
.\.venv\Scripts\python.exe -m evaluation.ablation
```

### Chạy lại bộ đánh giá 100 ca RAGAS

1. Đảm bảo 4 container datastore (`acne_qdrant`, `acne_postgres`, `acne_redis`, `acne_neo4j`) đang hoạt động và `.env` đã có đủ `GOOGLE_API_KEY` + `NVIDIA_API_KEY`.
2. Mở [`evaluation/ragas_evaluation.ipynb`](evaluation/ragas_evaluation.ipynb), chọn kernel **`Python 3 (.venv)`**.
3. Chạy tuần tự tất cả các cell (**Run All**). Báo cáo Markdown và JSON chi tiết sẽ tự động xuất vào `evaluation/results/`.

> [!NOTE]
> Gemini Free Tier giới hạn **15 request/phút** cho mỗi model; runner tự động điều tiết khoảng chờ theo đúng số lượt gọi LLM thực tế trên cửa sổ trượt 62 giây (ca an toàn 0 lượt gọi đi qua tức thì; ca retry 4 lượt không vượt trần 15 RPM) và điều tiết HTTP transport cho Judge NVIDIA NIM để triệt tiêu lỗi 429.

---

## 9. Cấu trúc mã nguồn

```text
acne-agent-system/
├── src/
│   ├── frontend/          # Giao diện React 19 / Vite và HTTP client
│   ├── api/               # FastAPI app, schema request/response, health preflight
│   ├── agent/             # LangGraph 8 node, action selector, prompt, formatting, safety
│   ├── retrieval/         # Dense + BM25 (Qdrant) + Graph (Neo4j), RRF, BGE reranker, context packer
│   ├── ingestion/         # Parse, chuẩn hóa, chia đoạn, provenance, indexing Qdrant/Neo4j
│   ├── knowledge/         # Taxonomy, EntityCards, quản lý phiên bản KB build
│   ├── integrations/      # Adapter gọi Gemini, Ollama, LlamaParse
│   ├── database/          # Repository PostgreSQL và Qdrant vector store
│   ├── cache/             # Redis exact cache theo pipeline fingerprint
│   ├── quality/           # Kiểm tra cấu trúc câu trả lời, nguồn trích dẫn, fallback
│   ├── resilience/        # DeadlineBudget, timeout, retry có kiểm soát
│   └── observability/     # Trace cục bộ, fingerprint, Langfuse sink tùy chọn
├── evaluation/            # Bộ benchmark 100 câu hỏi RAGAS (dataset, runner, notebook)
├── research/              # Các nghiên cứu và thực nghiệm ngoại tuyến lưu trữ lịch sử
├── scripts/               # CLI vận hành, khởi tạo DB, kiểm tra readiness/reproducibility
├── tests/                 # Pytest theo phân hệ: agent, answer, retrieval, knowledge, api, observability, eval
├── data/                  # Manifest nguồn, taxonomy, build manifest (dữ liệu DB bỏ qua Git)
├── docs/                  # Tài liệu kỹ thuật chi tiết
├── docker/                # Dockerfile backend, compose.gpu.yml (bật GPU), compose.observability.yml (Langfuse riêng cho smoke test)
├── requirements.txt       # Khóa chính xác 196 gói đã qua CI
├── requirements-runtime.txt # Khóa tối giản cho image Docker backend
├── pyproject.toml         # Phụ thuộc trực tiếp, cấu hình Ruff/Pytest
├── docker-compose.yml     # Stack 6 container mặc định (chạy được trên CPU)
└── .env.example           # Mẫu cấu hình biến môi trường an toàn
```

**Gợi ý thứ tự đọc code một lượt chat:**
`src/frontend/src/App.jsx` → `src/frontend/src/api/chatApi.js` → `src/api/app.py` → `src/agent/graph.py` → `src/agent/nodes/workflow.py` → `src/retrieval/service.py` → `src/agent/nodes/reason.py`.

---

## 10. Xử lý sự cố thường gặp

| Hiện tượng | Cách kiểm tra & khắc phục nhanh |
| --- | --- |
| IDE chọn nhầm Python ngoài `.venv` | Mở lại [`acne-advisor.code-workspace`](acne-advisor.code-workspace) hoặc chọn thủ công `.venv\Scripts\python.exe` (Python 3.11) |
| PowerShell chặn chạy `npm` / `.ps1` | Dùng `npm.cmd` thay cho `npm` trong PowerShell |
| `torch.cuda.is_available()` trả `False` trên Windows | Kiểm tra driver NVIDIA (`nvidia-smi`) và cài lại bản PyTorch `cu130` theo Mục 5.3, hoặc đặt `RERANKER_DEVICE=cpu` |
| Backend báo lỗi thiếu model BGE khi khởi động | Tải model `BAAI/bge-reranker-v2-m3` về cache Hugging Face và kiểm tra `HF_MODEL_CACHE_PATH` trong `.env` |
| `/ready` trả mã `503` | Mở `/health` để xem dịch vụ nào chưa sẵn sàng (Qdrant chưa bật, thiếu alias `acne_knowledge`, hoặc thiếu `GOOGLE_API_KEY`) |
| Lỗi `429 RESOURCE_EXHAUSTED` khi chat hoặc chấm RAGAS | Free Tier giới hạn 15 request/phút mỗi model (mỗi câu hỏi tốn khoảng 3 request) và hạn mức theo ngày (xem trong AI Studio); API trả `503` để thử lại sau ít phút. Bộ chấm RAGAS có dự phòng `RAGAS_FALLBACK_JUDGE_MODELS` trên NVIDIA NIM |
| `/health` → `checks.reranker` báo `degraded` (`device: cpu`) | Backend không được cấp GPU: đặt `COMPOSE_FILE` như Mục 5.2 rồi `docker compose up -d backend`; trên máy chỉ có CPU đặt `RERANKER_DEVICE=cpu` |
| Docker Desktop treo, backend không trả lời | Thường do thiếu RAM (backend ~1,8 GB, Langfuse ~2,5 GB); đóng bớt ứng dụng hoặc tạm dừng stack Langfuse rồi khởi động lại Docker Desktop |

---

## 11. Giới hạn & tài liệu chuyên sâu

- **Giới hạn dữ liệu & phạm vi:** Kho tri thức hiện tại gồm 53 nguồn da liễu chọn lọc (không bao phủ toàn bộ chuyên ngành da liễu). Triển khai Compose mặc định phục vụ **cục bộ một người dùng tin cậy** trên `127.0.0.1`; nếu triển khai công khai cần bổ sung xác thực người dùng, TLS và kiểm soát truy cập.
- **Giấy phép:** `pyproject.toml` khai báo MIT cho mã nguồn phần mềm; bản quyền nội dung các tài liệu y khoa thuộc từng nhà xuất bản gốc.

| Tài liệu chi tiết | Nội dung |
| --- | --- |
| [RULES.md](RULES.md) | Quy tắc chất lượng code, quản lý Docker, Git và chống bịa đặt số liệu |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) & [docs/AGENT_WORKFLOW.md](docs/AGENT_WORKFLOW.md) | Kiến trúc thành phần và luồng thực thi 8 node LangGraph |
| [docs/CODE_GUIDE_VI.md](docs/CODE_GUIDE_VI.md) | Hướng dẫn đọc chi tiết từng module bằng tiếng Việt |
| [docs/DATA_PIPELINE.md](docs/DATA_PIPELINE.md) & [docs/OPERATIONS.md](docs/OPERATIONS.md) | Quy trình build kho tri thức, kiểm tra và vận hành Docker |
| [docs/METHODS_AND_FORMULAS.md](docs/METHODS_AND_FORMULAS.md) & [docs/METHOD_TRACEABILITY.md](docs/METHOD_TRACEABILITY.md) | Công thức Dense, BM25, RRF, Reranking và căn cứ khoa học |
| [docs/SAFETY.md](docs/SAFETY.md) & [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md) | Quy tắc an toàn lâm sàng và giám sát trace / Langfuse |
| [docs/REFERENCES.md](docs/REFERENCES.md) & [`data/method_sources.json`](data/method_sources.json) | Danh mục tài liệu tham khảo học thuật & kỹ thuật |
| [evaluation/README.md](evaluation/README.md) & [research/README.md](research/README.md) | Quy trình đánh giá RAGAS 100 ca và lưu trữ nghiên cứu ngoại tuyến |
