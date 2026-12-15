# ENHANCEMENT — Kế hoạch tối ưu hệ thống Acne Advisor AI

> Lập ngày 10/12/2026. Kế hoạch này dựa trên bản đánh giá chuyên sâu "Architectural Audit & Upgrade Roadmap". Bản đánh giá viết ở commit `38bb364`. Mọi nhận định trong đó đã được **đối chiếu lại với mã nguồn hiện tại** trên nhánh `feat/group-b-graph-latency` (commit `5673c30`) và với số liệu đo thật trong `evaluation/results/`.
>
> **Ghi chú 15/12/2026:** thư mục đánh giá đã được tổ chức lại. Các tệp nhắc trong tài liệu này (`evaluation/results/`, `retrieval_baseline/`, `context_pruning_ablation.py`, `evidence_gate_context_selection.py`, `dataset.json`, `dev_dataset.json`) nằm ở commit `d5a7984`; bộ đề hiện ở `evaluation/datasets/`.
>
> **Trạng thái:** Nhóm B đã khép lại ở #204 (GĐ4 merge vào `main` ngày 10/12/2026). Kế hoạch đã được rà lại trên `main` tại `65f538a` và bổ sung số đo khả thi chạy hoàn toàn trên máy (mục 4, Giai đoạn 0). Kế hoạch **sẵn sàng triển khai** theo thứ tự ở mục 6.

---

## Mục lục

1. [Tóm tắt một trang](#1-tóm-tắt-một-trang)
2. [Hệ thống đang ở đâu: số liệu nền](#2-hệ-thống-đang-ở-đâu-số-liệu-nền)
3. [Kiểm chứng từng nhận định của bản đánh giá](#3-kiểm-chứng-từng-nhận-định-của-bản-đánh-giá)
4. [Kế hoạch chi tiết theo giai đoạn](#4-kế-hoạch-chi-tiết-theo-giai-đoạn)
5. [Những việc KHÔNG làm và lý do](#5-những-việc-không-làm-và-lý-do)
6. [Thứ tự triển khai và các điểm cần bạn duyệt](#6-thứ-tự-triển-khai-và-các-điểm-cần-bạn-duyệt)
7. [Giải thích thuật ngữ](#7-giải-thích-thuật-ngữ)
8. [Nguồn tham khảo](#8-nguồn-tham-khảo)

---

## 1. Tóm tắt một trang

**Kết luận chính.** Bản đánh giá chỉ đúng khoảng một nửa với hệ thống hiện tại.

- **Đúng và đáng làm:**
  - Bước "quyết định lần 2" của Agent tốn khoảng 1 giây mà hầu như luôn ra cùng một kết quả.
  - Kết nối PostgreSQL thiếu cơ chế kiểm tra kết nối chết.
  - Endpoint chat công khai chưa có giới hạn tần suất.
  - Hằng số BM25 `avg_len` là giả định, chưa đo.
  - 249/908 bản ghi nguồn (289/965 đoạn trong kho) chứa nhãn cột vô nghĩa `column_N`.
  - Một bảng mồ côi `patient_records`.
- **Đúng nhưng không đáng làm** vì kho quá nhỏ (965 đoạn) và backend chỉ chạy 1 worker:
  - lượng tử hóa INT8;
  - payload index;
  - gRPC;
  - khóa phân tán Redis;
  - đổi image Postgres sang Alpine.
- **Sai hoặc đã lỗi thời:**
  - Dense và BM25 đã chạy song song.
  - Kênh Graph đã được tách khỏi RRF (#203).
  - Neo4j đã có cổng gọi theo điểm neo (GĐ2a).
  - Cache embedding truy vấn đã có LRU trong tiến trình.
  - Phần lớn rủi ro "split-brain" đã được chặn bằng kiểm tra trước và rollback của trang quản trị.

**Các việc đề xuất, xếp theo giá trị trên công sức:**

| # | Việc | Lợi ích chính | Công sức | Cần duyệt riêng? |
| --- | --- | --- | --- | --- |
| A1 | `pool_pre_ping` + `pool_recycle` cho PostgreSQL | Hết lỗi "kết nối chết" sau thời gian rảnh | Rất nhỏ | Không |
| A2 | Giới hạn tần suất `/api/chat` ở Nginx | Bảo vệ quota Gemini trên site công khai | Nhỏ | Báo trước khi restart frontend |
| A3 | Bỏ bảng `patient_records` và `psycopg2-binary` | Gọn phụ thuộc, image nhẹ hơn | Nhỏ | Không |
| A4 | Báo cho người dùng khi lưu lịch sử chat thất bại | Không âm thầm mất lịch sử | Nhỏ | Không |
| B1 | **Bỏ "quyết định lần 2" khi bằng chứng đủ mạnh** | **~73% câu trả lời nhanh hơn ~0,95 s** (trung bình ~0,7 s/câu, ~15%), bớt 1 lượt gọi LLM ở các câu đó | Vừa | Có, cần 1 lần chạy đánh giá cuối |
| B2 | Hợp đồng "từ chối một phần" (ca ABS-09) | Chấm điểm đúng loại câu trả lời "có phần không đủ bằng chứng" | Nhỏ | Không |
| C1 | Đo `avg_len` BM25 thật từ kho | BM25 chuẩn hóa độ dài đúng | Nhỏ (code) + build lại kho | **Có** (build lại kho) |
| C2 | Làm sạch nhãn `column_1` trong dữ liệu bảng | Bớt nhiễu cho BM25 và embedding | Vừa + build lại kho | **Có** (tốn ít quota embedding) |
| D1 | Thử cắt đuôi ngữ cảnh theo điểm reranker | Giảm token sinh (~3.200 token/câu) | Thử nghiệm offline | Chỉ áp dụng nếu số đo tốt |
| ~~D2~~ | ~~Thử `pymupdf4llm` cho PDF tải lên~~ | **Hủy 10/12/2026**: backend đã dùng LlamaParse cho PDF tải lên | — | — |
| A5 | Đồng bộ khóa phụ thuộc của image với `requirements.txt` | Image chạy đúng phiên bản CI đã kiểm thử | Nhỏ | Báo trước khi restart |
| E1 | Nút 👍/👎 cho câu trả lời (PostgreSQL + điểm Langfuse) | Có tín hiệu chất lượng từ người dùng thật | Vừa | Báo trước khi restart |
| E3 | Khóa build/kích hoạt kho bằng `pg_try_advisory_lock` | Chặn CLI và trang quản trị ghi kho chồng nhau | Nhỏ | Không |

---

## 2. Hệ thống đang ở đâu: số liệu nền

Số liệu lấy từ `evaluation/results/system_records.json` (100 ca, lần đánh giá chính thức) và `docs/METHODS_AND_FORMULAS.md` (đo GĐ4 ngày 10/12/2026).

### 2.1 Thời gian từng chặng của một câu được trả lời

Trung vị (p50) trên 81 ca có sinh câu trả lời:

| Chặng | p50 | Ghi chú |
| --- | ---: | --- |
| `prepare` + `guard` (luật an toàn) | ~2 ms | Tất định, rất nhanh |
| `agent_decision_1` (LLM quyết định + viết lại truy vấn) | **781 ms** | Luôn viết lại truy vấn: 86/86 ca có thêm từ khóa tiếng Anh |
| `retrieval_attempt_1` (embedding + Dense + BM25 + Graph + reranker) | **2.034 ms** | Reranker chiếm phần lớn |
| `agent_decision_2` (LLM thẩm định bằng chứng) | **954 ms** | Xem mục 3.1 |
| `llm_generation` (đến khi sinh xong) | 1.042 ms | |
| `finalize` (định dạng + kiểm tra cấu trúc + cache) | 5 ms | |
| **Tổng `agent_total`** | **4.858 ms** | |

### 2.2 Agent đã quyết định gì sau lần truy hồi đầu

| Sau truy hồi lần 1 | Số ca |
| --- | ---: |
| `generate` (đủ bằng chứng) | 79 |
| `abstain` (thiếu bằng chứng) | 4 |
| `retry` (truy hồi lại) | 3 (2 ca rồi sinh, 1 ca rồi từ chối) |

- Số lượt gọi LLM trung bình: **2,62/ca**, phân bố `{3: 80, 0: 8, 1: 6, 2: 4, 4: 2}`.
- Tức là quyết định lần 2 gần như luôn xác nhận "sinh câu trả lời". Đây là điểm tối ưu lớn nhất (mục 4, B1).

### 2.3 Truy hồi (bộ `official`, 80 ca)

- Recall@Pack 0,9125 với cấu hình đầy đủ.
- Riêng Dense + BM25 (không reranker): 0,8125.
- Dense và BM25 mỗi kênh ~26–27 ms; tổng hai kênh 29,6 ms. Hai kênh **đã chạy song song**.

---

## 3. Kiểm chứng từng nhận định của bản đánh giá

Ký hiệu cột "Kết luận":
- ✅ đúng;
- ⚠️ đúng một phần hoặc đúng nhưng giá trị thấp;
- ❌ sai hoặc đã lỗi thời.

### 3.1 Agent và luồng trả lời

| Nhận định | Kết luận | Bằng chứng trong mã / số liệu |
| --- | --- | --- |
| ~2,62 lượt LLM/câu, vòng decide → retrieve → decide → generate | ✅ | `src/agent/graph.py:82-83`: `retrieve → assess → decide`. Số liệu ở mục 2.2. |
| Quyết định lần 2 tốn thời gian mà ít khi đổi kết quả | ✅ | 79/86 ca ra `generate`; p50 954 ms. `assess_evidence_node` (`workflow.py:393`) chỉ kiểm tra "có chữ + có nguồn", còn đánh giá ngữ nghĩa giao hết cho LLM. |
| SSE đẩy chữ trước khi verifier chạy nên chữ chưa kiểm có thể lóe lên | ⚠️ | Đúng là delta được đẩy trước `finalize`. Nhưng verifier (`src/quality/answer_verifier.py:1-7`) **chỉ kiểm cấu trúc và nguồn**, không chặn nội dung y khoa, và bản `complete` cuối luôn thay toàn bộ bản nháp. Rủi ro thật chỉ có khi fallback sau sinh; đề xuất "đệm toàn bộ rồi mới gửi" sẽ làm mất lợi ích streaming. Xem mục 5. |
| Ca ABS-09 "rò rỉ" (đáng ra phải từ chối) | ⚠️ | Câu hỏi "Retinol và tretinoin khác nhau thế nào?". Kho chỉ có 2 đoạn nhắc "retinol" lướt qua. Câu trả lời thực tế **đã nói rõ** "Tài liệu hiện có không chứa thông tin… về retinol" rồi chỉ trình bày phần tretinoin có nguồn. Đây là **từ chối một phần đúng mực**; vấn đề nằm ở hợp đồng chấm điểm, không phải lỗi an toàn (mục 4, B2). |

### 3.2 Truy hồi và reranker

| Nhận định | Kết luận | Bằng chứng |
| --- | --- | --- |
| Dense và BM25 là 2 request riêng, nên gộp bằng prefetch/batch | ⚠️ | Đúng là 2 lời gọi `query_points` (`src/database/vector_store.py:231,249`), nhưng chúng **chạy song song** (tổng 29,6 ms ≈ một kênh). Gộp chỉ tiết kiệm vài ms. Ngoài ra RRF đang chạy trong Python để kênh Graph chỉ bổ sung ứng viên (#203); chuyển sang RRF của Qdrant sẽ phá thiết kế đó. |
| Không có ngưỡng điểm sau reranker, luôn đóng gói 9 đoạn / 10.000 ký tự | ✅ | `src/retrieval/service.py:315` ghi rõ "không lọc đuôi theo điểm rerank". Đây là lựa chọn có chủ ý; GĐ4 đã cho thấy giảm ứng viên làm tụt Recall@Pack trên `official`. Chỉ nên **thử nghiệm** (mục 4, D1). |
| Reranker khóa tuần tự và gọi `torch.cuda.empty_cache()` mỗi request | ⚠️ | Đúng (`src/retrieval/reranker.py:191,324`). Có lý do, ghi kèm nguồn PyTorch: nhường VRAM cho Ollama trên GPU 6 GB. GĐ4 đo `reranker_queue_ms` ≈ 0,1 ms với 1 người dùng, nên chưa phải nút thắt. |
| Cache embedding truy vấn nên đưa lên Redis | ❌ | Đã có LRU 256 mục trong tiến trình (`vector_store.py:96-98`). Câu hỏi lặp đã được cache câu trả lời bắt trước. GĐ4 đã xem xét và bác (`docs/METHODS_AND_FORMULAS.md`). |
| Kênh Graph làm nhiễu RRF; Neo4j gọi cho mọi câu | ❌ | Đã sửa: #203 (Graph chỉ thêm ứng viên) và `feb25e5` (chỉ gọi Neo4j khi câu có điểm neo thực thể). |

### 3.3 Đánh chỉ mục Qdrant

| Nhận định | Kết luận | Bằng chứng |
| --- | --- | --- |
| Chưa tạo payload index | ⚠️ | Đúng là không có (`src/ingestion/index.py:140-150`). Nhưng runtime **không lọc theo payload**: không có lời gọi `search(filter=...)` nào. Payload index chỉ tăng tốc truy vấn có lọc, nên hiện chưa có tác dụng. |
| Chưa lượng tử hóa INT8 | ⚠️ | Đúng, nhưng kho chỉ có 965 × 3.072 chiều × 4 byte ≈ **11,9 MB**. Lượng tử hóa dùng để tiết kiệm RAM cho kho lớn; ở đây chỉ thêm sai số và một bước rescore. |
| Dùng REST, chưa dùng gRPC | ⚠️ | Đúng (`qdrant_client_kwargs`, `vector_store.py:53`). Một lời gọi Qdrant chỉ mất 11–15 ms (đo GĐ4), nên gRPC gần như không đổi được độ trễ người dùng cảm nhận. |
| `BM25_AVG_LEN = 256` là giả định | ✅ | Chính chú thích ở `src/ingestion/bm25.py:34-35` thừa nhận "không phải average length đã đo". Đo trên 965 đoạn đang chạy: trung bình **~129 token**, trung vị 63. Như vậy 256 lớn gần gấp đôi, khiến BM25 "phạt" đoạn dài yếu hơn thiết kế (mục 4, C1). |
| Mỗi lần thêm/xóa tài liệu thì upsert lại toàn bộ collection | ⚠️ | Đúng, nhưng đó là **thiết kế blue-green có chủ ý**: mỗi build là một collection mới, rồi chuyển alias. Embedding được lấy từ cache nên không tốn quota; upsert ~965 điểm chỉ mất vài giây. Không cần đổi. |

### 3.4 Dữ liệu, đồng bộ và vận hành

| Nhận định | Kết luận | Bằng chứng |
| --- | --- | --- |
| `activate_knowledge` ghi Neo4j trước khi chuyển alias Qdrant, không rollback Neo4j | ⚠️ | Thứ tự đúng như mô tả (`src/ingestion/pipeline.py:471-513`). Tuy vậy: (1) hàm đã kiểm tra collection ứng viên tồn tại **trước** mọi thao tác ghi (`pipeline.py:459-469`); (2) với trang quản trị, `rollback_job` (`src/ingestion/library.py:492-536`) chạy lại `activate_knowledge` với build cũ, tức là ghi lại cả Neo4j. Rủi ro còn lại chỉ là lỗi mạng giữa hai bước khi chạy CLI. Mức ưu tiên thấp. |
| `active_requests` là set trong bộ nhớ nên hỏng khi chạy nhiều worker | ⚠️ | Đúng (`src/api/chat_routes.py:59-60`). Nhưng backend **cố định 1 worker** (`docker/backend.Dockerfile:21`: `--workers 1`) vì reranker chiếm GPU. Chỉ cần làm khi mở rộng nhiều worker. |
| Postgres thiếu `pool_pre_ping` / `pool_recycle` | ✅ | `src/database/connection.py:33-41` chỉ có `pool_size`, `max_overflow`, `pool_timeout` (mục 4, A1). |
| Dùng image `pgvector/pgvector:pg16` mà không dùng pgvector | ✅ nhưng không nên đổi sang Alpine | Image pgvector dựng trên Debian (glibc). Alpine dùng musl, thứ tự sắp xếp chuỗi (collation) khác, nên index chữ trên dữ liệu đang có có thể sai. Nếu muốn đổi, chỉ đổi sang `postgres:16` (Debian, cùng bản chính). Lợi ích nhỏ, nên để sau. |
| Bảng mồ côi `patient_records` và `psycopg2-binary` | ✅ | `scripts/init_schema.py:62` tạo bảng không ai dùng; `psycopg2` chỉ được dùng ở đây (`requirements.txt:148`, `pyproject.toml:44`). (mục 4, A3) |
| Lỗi lưu chat (timeout 2 s) bị nuốt, vẫn trả 200 | ⚠️ | Có ghi `persistence_error_type` (`chat_routes.py:784,801`), nhưng chỉ đi vào Langfuse, **frontend không biết** (mục 4, A4). |
| Chưa có giới hạn tần suất | ✅ một phần | Nginx chỉ giới hạn `/api/auth/` (`src/frontend/nginx.conf:2,51`). Hạn mức khách có, nhưng đang tắt (`GUEST_LIMITS_ENABLED=false`, `docs/DEPLOYMENT.md`). `/api/chat` hiện không có giới hạn theo IP (mục 4, A2). |

### 3.5 Phân tích tài liệu và cắt đoạn

| Nhận định | Kết luận | Bằng chứng |
| --- | --- | --- |
| `_hard_split` cắt ở khoảng trắng, không theo câu | ⚠️ | Đúng (`src/ingestion/chunking.py:256-269`). Nhưng đây chỉ là **phương án cuối**: thứ tự ưu tiên là tiêu đề → đoạn → câu (`chunking.py:135-140`). Hàm chỉ chạy khi **một câu** hoặc một dòng bảng dài hơn 2.400 ký tự, rất hiếm. Đề xuất "thêm overlap 1 câu" có giá trị thấp. |
| PDF dự phòng dùng pypdf, mất bảng và tiêu đề | ✅ | `src/ingestion/parser.py:462-469`. Chỉ ảnh hưởng tài liệu admin tải lên khi **không** có `LLAMA_CLOUD_API_KEY`; kho chính không qua đường này (mục 4, D2). |
| Dữ liệu cắt sẵn mang nhãn cột vô nghĩa `column_1` | ✅ | Đếm trên `Acne_data_source.json`: **249/908** bản ghi có `column_1` trong cả `text` và `embedding_text`, tập trung ở 2 nguồn (161 + 88 bản ghi). Ví dụ: `column_1: BPO. Vehicle (v): BPO > v LE 1…` (mục 4, C2). |

---

## 4. Kế hoạch chi tiết theo giai đoạn

Mỗi việc được trình bày cùng một khung:
- **Vấn đề**
- **Giải pháp**
- **Nguồn**
- **File sửa**
- **Cách kiểm chứng**
- **Rủi ro**

Mọi thay đổi trong `src/agent`, `src/retrieval`, `src/knowledge`, `src/quality`, `src/cache`, `src/integrations`, `src/resilience` phải:
- tăng version trong `src/observability/versioning.py` nếu hành vi trả lời đổi;
- chạy lại `scripts/lock_answer_sources.py` (CLAUDE.md mục 4).

### 4.0 Giai đoạn 0 — Chuẩn bị (đã làm ngày 10/12/2026, không tốn quota)

Phần này chốt mốc so sánh và kiểm tra trước các giả định quan trọng nhất. Mục đích là để khi bắt tay vào làm không phải đoán.

#### 0.1 Mốc so sánh

| Mốc | Giá trị | Nguồn |
| --- | --- | --- |
| Mã nguồn | `main` tại `65f538a` (sau #204) | `git log` |
| Truy hồi `official` (cấu hình `full`) | Recall@3 0,7625 · Recall@Pack 0,9125 · MRR 0,6058 · p50 1.460 ms | `evaluation/retrieval_baseline/official/ablation.json` (commit `6b89aa0`) |
| Truy hồi `dev` (cấu hình `full`) | Recall@3 0,6625 · Recall@Pack 0,7875 · MRR 0,5272 · p50 1.472 ms | `evaluation/retrieval_baseline/dev/ablation.json` |
| Hành vi Agent | Số liệu mục 2 | `evaluation/results/system_records.json`, lần đánh giá chính thức cũ |

Lưu ý: fingerprint đã đổi sau #203/#204, nên `system_records.json` chỉ dùng làm **nhãn quyết định** (ca nào sinh, ca nào từ chối). Không dùng nó làm số đo chất lượng hiện tại.

#### 0.2 Bài đo khả thi cho B1: điểm reranker có tách được ca phải từ chối không?

- **Cách đo:**
  - Lấy 86 ca đã qua truy hồi trong `system_records.json`.
  - Đọc đúng các đoạn đã đóng gói (`generation_context_ids`) từ Qdrant.
  - Chấm lại bằng chính reranker `BAAI/bge-reranker-v2-m3` trên máy, với tiền tố `tiêu đề | mục` giống hệ thống.
  - Không gọi API nào.
- **Kết quả:**

| Nhóm | Số ca | Điểm reranker cao nhất trong ngữ cảnh |
| --- | ---: | --- |
| Phải từ chối, do LLM chặn (`evidence_gap`: ABS-10…14) | 5 | 0,016 · 0,036 · 0,056 · 0,134 · 0,202 |
| Từ chối một phần (ABS-09) | 1 | 0,236 |
| Sinh câu trả lời ngay sau truy hồi lần 1 | 79 | p10 0,10 · p25 0,35 · trung vị 0,70 · p75 0,91 |

| Ngưỡng τ | Ca trả lời đi đường nhanh | Ca phải từ chối lọt cổng |
| ---: | ---: | ---: |
| 0,30 | 61/79 (77%) | 0 |
| 0,40 | 58/79 (73%) | 0 |
| 0,50 | 51/79 (65%) | 0 |

- **Kết luận:** B1 khả thi. Với τ ≈ 0,4 (gấp đôi điểm cao nhất của nhóm phải từ chối) có ~73% câu đi đường nhanh.
- **Kiểm tra phụ:** 17 ca có điểm < 0,3 nhưng vẫn được LLM cho sinh câu trả lời. Chất lượng chấm của nhóm này không kém (Faithfulness 0,974 so với 0,958). Như vậy cổng không chặn nhầm; các ca đó vẫn đi đường cũ qua LLM.
- **Giới hạn của bài đo:**
  - Chỉ có 5 ca từ chối, ít về mặt thống kê; xem bước 1 của B1.
  - Hai ca `retry` (TRT-02, TRT-16) chỉ còn ngữ cảnh của lần truy hồi thứ hai, nên không dùng được để đo.
  - Truy vấn chấm chưa có phần bổ sung thành phần biệt dược.

#### 0.3 Đo `avg_len` cho C1

- Trên 965 đoạn đang chạy: trung bình ~129 token, trung vị 63, p90 349. Giá trị đang dùng là 256.
- Khi triển khai, giá trị phải được **tính tự động lúc build** chứ không gõ tay số 129, để mỗi lần thêm tài liệu thì `avg_len` tự cập nhật.

#### 0.4 Bẫy đã phát hiện cho C2

Làm sạch `column_N:` đổi `chunk_id` của ~289 đoạn. 17 ca đáp án chuẩn (9 `official`, 8 `dev`) trỏ vào các đoạn này, nên phải ánh xạ mã cũ sang mã mới trong cùng PR (chi tiết ở C2).

#### 0.5 Quy tắc chung cho mọi PR của kế hoạch

1. Nhánh riêng từ `main`, PR mô tả bằng tiếng Việt, rồi `gh pr merge <số> --merge --auto`.
2. Trước khi push: `ruff check src scripts evaluation tests`, `pytest -q`. Nếu đụng frontend thì thêm `npm test`, `npm run lint`, `npm run build`.
3. Nếu đụng thư mục đường trả lời: tăng version khi hành vi đổi, rồi chạy `scripts/lock_answer_sources.py`.
4. Nếu đụng truy hồi: chạy ablation offline trên `official` và `dev`, so với mốc ở 0.1, và dán bảng so sánh vào PR.
5. Nếu đổi code runtime: rebuild image, kiểm tra `/ready` và `/health`, giữ đúng 1 image `:fallback`. **Báo trước khi restart** vì site công khai.

### Giai đoạn A — Vận hành an toàn (nhanh, ít rủi ro, không đụng đường trả lời)

Có thể gộp chung một PR `feat/ops-hardening`.

#### A1. Kiểm tra kết nối PostgreSQL trước khi dùng

- **Vấn đề:** Sau thời gian rảnh dài, hoặc khi Postgres/Docker khởi động lại, pool có thể giữ kết nối đã chết. Request đầu tiên sau đó lỗi rồi rơi vào nhánh "lưu thất bại".
- **Giải pháp:** Thêm `pool_pre_ping=True` và `pool_recycle=1800` vào `create_async_engine`. Có thể đọc từ biến môi trường giống `DB_POOL_SIZE`.
  - `pool_pre_ping` gửi một lệnh kiểm tra rẻ mỗi khi lấy kết nối ra.
  - `pool_recycle` đóng kết nối cũ hơn N giây.
  - Giá trị 1800 s là mức thông dụng trong tài liệu SQLAlchemy, thấp hơn các timeout rảnh phổ biến.
- **Nguồn:** SQLAlchemy 2.0 – *Connection Pooling → Dealing with Disconnects* [S1].
- **File:** `src/database/connection.py`, `.env.example`, `docs/OPERATIONS.md`.
- **Kiểm chứng:**
  - Test đơn vị khẳng định engine có `pool_pre_ping`.
  - Thử thật: `docker compose restart postgres`, rồi gửi một câu chat và thấy lưu thành công, không có cảnh báo.
- **Rủi ro:** Thêm một lượt khứ hồi rất nhỏ (<1 ms trong mạng Docker) mỗi lần lấy kết nối.

#### A2. Giới hạn tần suất `/api/chat` tại Nginx

- **Vấn đề:** Site công khai. Một IP có thể gửi liên tục và đốt quota Gemini. Hiện chỉ `/api/auth/` có `limit_req`.
- **Giải pháp:** Thêm một `limit_req_zone` theo IP thật và một `location ~ ^/api/chat(/stream)?$` riêng, rồi trả 429 (đã có thông điệp tiếng Việt ở frontend).
  - Chỉ áp cho hai endpoint sinh câu trả lời (`POST /chat`, `POST /chat/stream`). Các đường `/api/chat/sessions…` (xem, đổi tên, xóa lịch sử) **không** bị giới hạn.
  - Khối `location` mới phải chép đủ các dòng proxy của `/api/` (timeout 220 s, `proxy_buffering off` cho SSE, `X-Real-IP`).
  - Nginx đã lấy IP thật qua `CF-Connecting-IP`.
  - **Không cần Redis**, vì Nginx đã là cổng duy nhất.
- **Chọn ngưỡng:**
  - Một câu trả lời mất ~5 s, nên một người gõ thật khó vượt ~6 câu/phút.
  - Đề xuất khởi điểm `rate=6r/m burst=3 nodelay`, rồi điều chỉnh theo log thật sau 1 tuần.
  - Đây là tham số vận hành, sẽ ghi lý do vào `docs/DEPLOYMENT.md`.
- **Nguồn:** Nginx `ngx_http_limit_req_module` [S2].
- **File:** `src/frontend/nginx.conf`, `docs/DEPLOYMENT.md`.
- **Kiểm chứng:** Gửi 10 request liên tiếp bằng `curl` tới local; nhận 429 từ request vượt mức. Đọc `docker compose logs frontend`.
- **Rủi ro:** Cần rebuild/restart container frontend. **Báo trước khi restart** vì site đang công khai.

#### A3. Dọn bảng `patient_records` và `psycopg2-binary`

- **Vấn đề:** Bảng không dùng; phụ thuộc kéo thêm thư viện C vào môi trường.
- **Giải pháp:**
  - Xóa `_create_patient_records_table` và phần gọi trong `scripts/init_schema.py`, giữ phần khởi tạo schema chat.
  - Xóa `psycopg2-binary` khỏi `requirements.txt` và `pyproject.toml`.
  - **Không** tự `DROP TABLE` trên DB đang chạy; nếu muốn, hỏi riêng.
- **File:** `scripts/init_schema.py`, `requirements.txt`, `pyproject.toml`, `README.md`, `docs/OPERATIONS.md`.
- **Kiểm chứng:** `ruff`, `pytest`; chạy `scripts/init_schema.py` trên DB thử, thấy đủ bảng chat/auth.
- **Rủi ro:** Thấp.

#### A5. Đồng bộ khóa phụ thuộc của image với `requirements.txt`

- **Vấn đề (phát hiện ngày 10/12/2026):** `requirements-runtime.txt` (khóa cho image Docker) cũ hơn `requirements.txt` (khóa CI dùng để chạy test). Ví dụ: image chạy `langgraph` 1.2.9 và `langchain-core` 1.4.9, còn CI kiểm thử với 1.2.24 và 1.8.4. Như vậy phiên bản chạy thật trên site chưa phải bản đã qua test.
- **Giải pháp:** Tạo lại `requirements-runtime.txt` bằng đúng lệnh ghi ở đầu file (`uv pip compile pyproject.toml -c requirements.txt …`), rồi rebuild image. Lệnh này cũng sẽ thêm các extra của `uvicorn[standard]` (`uvloop`, `httptools`, `watchfiles`) mà image hiện chưa có. Cần xem đổi event loop sang `uvloop` có ổn với SSE không; nếu không thì đổi pyproject thành `uvicorn` thường.
- **Kiểm chứng:** CI xanh; rebuild, kiểm tra `/ready`, `/health`; gửi vài câu chat thật kiểm tra stream.
- **Rủi ro:** Đổi phiên bản LangGraph/LangChain trong môi trường chạy thật nên phải theo dõi log sau restart. Có ảnh `:fallback` để lùi lại.

#### A4. Cho người dùng biết khi lịch sử chat không lưu được

- **Vấn đề:** Khi lưu lỗi, người dùng vẫn thấy câu trả lời nhưng tải lại trang thì mất, không có thông báo.
- **Giải pháp:**
  - Thêm trường boolean `history_saved` vào phản hồi `complete`. Chỉ có giá trị đúng/sai, không lộ chi tiết lỗi.
  - Frontend hiện một dòng nhỏ "Chưa lưu được vào lịch sử".
- **File:** `src/api/chat_routes.py`, `src/api/schemas.py`, `src/frontend/src/App.jsx`, test hợp đồng frontend.
- **Kiểm chứng:**
  - Test API giả lập lỗi lưu, thấy `history_saved=false`.
  - `npm test`; kiểm tra giao diện bằng trình duyệt local.
- **Rủi ro:** Thấp. Đây là đổi hợp đồng API, cần cập nhật test hợp đồng.

### Giai đoạn E — Tính năng bổ sung dùng PostgreSQL (bổ sung ngày 10/12/2026)

Hai việc này không đổi đường trả lời, không cần build lại kho và không ảnh hưởng tới lần đánh giá.

#### E1. Nút 👍/👎 cho từng câu trả lời

- **Vấn đề:** Hệ thống chưa có tín hiệu nào từ người dùng thật về chất lượng câu trả lời. Muốn biết câu nào kém thì hiện chỉ có bộ đánh giá offline.
- **Giải pháp:**
  - **Bảng mới** `answer_feedback` trong `scripts/init_chat_schema.py`, với các cột:
    - `message_id` (TEXT, khóa ngoại tới `chat_messages(id)` `ON DELETE CASCADE`, nên xóa lịch sử thì phản hồi cũng mất theo);
    - `user_id`;
    - `rating` (SMALLINT, `CHECK (rating IN (-1, 1))`);
    - `comment` (TEXT, tối đa 500 ký tự, không bắt buộc);
    - `created_at`, `updated_at`.
    - Khóa duy nhất `(message_id, user_id)` để mỗi người chỉ có một đánh giá cho mỗi câu, bấm lại thì ghi đè (`ON CONFLICT … DO UPDATE`).
  - **Endpoint** `POST /chat/feedback` với dữ liệu `{request_id, rating, comment?}`:
    - Chỉ cho **tài khoản đã đăng nhập**; khách không thấy nút.
    - Dùng chung bảo vệ CSRF như các route ghi khác.
    - Kiểm tra chủ sở hữu bằng `get_request_messages` (`src/database/repositories/chat_history.py:160`), hàm này đã trả `owner_user_id`. Câu trả lời của tài khoản khác thì trả 404.
  - **Langfuse:**
    - Gửi điểm `user_feedback` (−1 hoặc 1) vào trace của request bằng `submit_evaluation_score` có sẵn (`src/observability/langfuse_sink.py:415`). Chỉ cần thêm tên điểm vào `SUPPORTED_EVALUATION_SCORES`.
    - **Không gửi nội dung ghi chú** sang Langfuse vì có thể chứa thông tin sức khỏe; ghi chú chỉ nằm trong PostgreSQL của dự án.
  - **Frontend:**
    - Hai nút nhỏ dưới mỗi câu trả lời đã lưu. Khi bấm 👎 thì mở ô ghi chú không bắt buộc.
    - Trạng thái đã chọn được hiển thị lại khi mở lịch sử: `GET /chat/sessions/{id}/messages` trả kèm `my_rating`.
    - Câu trả lời từ luật an toàn hoặc từ chối vẫn được đánh giá, vì đó cũng là tín hiệu hữu ích.
  - **Trang quản trị:** thêm một bảng đơn giản liệt kê các câu bị 👎 gần nhất (câu hỏi, trích câu trả lời, ghi chú). Từ đây có thể chọn câu đưa vào bộ `dev`.
- **File:**
  - `scripts/init_chat_schema.py`, `src/database/repositories/` (tệp mới `feedback.py`);
  - `src/api/chat_routes.py` hoặc `session_routes.py`, `src/api/schemas.py`, `src/api/admin_routes.py`;
  - `src/observability/langfuse_sink.py`;
  - `src/frontend/src/` (nút, gọi API, trang quản trị) và test hợp đồng frontend;
  - `docs/AUTH.md` (quyền), `docs/OPERATIONS.md` (bảng mới).
- **Kiểm chứng:**
  - Test API: ghi, ghi đè, từ chối khách, từ chối câu của người khác, kiểm tra ràng buộc `rating`, xóa phiên thì xóa luôn phản hồi.
  - `npm test`, `npm run lint`, `npm run build`.
  - Thử thật trên máy bằng tài khoản thật của bạn, vì quy tắc dự án cấm giả lập phiên đăng nhập.
  - Kiểm tra điểm xuất hiện trong trace Langfuse.
- **Rủi ro:**
  - Thêm bảng vào DB đang chạy. `CREATE TABLE IF NOT EXISTS` an toàn, không đụng dữ liệu cũ.
  - Phải rebuild backend và frontend, nên **báo trước khi restart**.

#### E3. Khóa build và kích hoạt kho bằng PostgreSQL advisory lock

- **Vấn đề (đã kiểm trong mã):**
  - Trong trang quản trị, `create_job` (`src/ingestion/library.py:225-242`) kiểm tra "có job đang chạy" rồi mới tạo job. Hàm chạy đồng bộ trong 1 worker nên không bị chen ngang.
  - Nhưng **lệnh CLI** `scripts/knowledge_build.py build --activate` **không kiểm tra** job quản trị nào. Nếu chạy CLI đúng lúc trang quản trị đang build, cả hai cùng ghi Neo4j và cùng chuyển alias Qdrant. Kết quả là kho có thể lệch giữa Qdrant và Neo4j.
  - Trạng thái job hiện chỉ nằm trong `job.json`. Nếu tiến trình chết giữa chừng thì phải dựa vào bước khôi phục lúc khởi động (`library.py:628`).
- **Giải pháp:**
  - Một hàm dùng chung `knowledge_write_lock()` (async context manager), dùng `SELECT pg_try_advisory_lock(<khóa cố định>)` trên **một kết nối riêng** giữ suốt thời gian build và kích hoạt.
  - Áp vào cả hai đường ghi kho: `run_job` (trang quản trị) và `cli` của `scripts/knowledge_build.py`.
  - Lấy khóa không được thì dừng ngay với thông báo "Đang có tác vụ cập nhật kho khác", không chờ.
  - Ưu điểm so với khóa file hoặc Redis: khi tiến trình chết, PostgreSQL **tự nhả khóa** vì kết nối đóng, nên không bao giờ kẹt khóa. Không cần thêm hạ tầng.
  - Giữ nguyên `job.json` cho tiến độ hiển thị; khóa chỉ làm nhiệm vụ loại trừ lẫn nhau.
- **Nguồn:** PostgreSQL — *Advisory Locks* và hàm `pg_try_advisory_lock` [S14].
- **File:** `src/database/connection.py` (hoặc tệp mới `src/database/locks.py`), `src/ingestion/library.py`, `scripts/knowledge_build.py`, `docs/OPERATIONS.md`.
- **Kiểm chứng:**
  - Test: hai lần lấy khóa từ hai kết nối, lần thứ hai bị từ chối.
  - Đóng kết nối thứ nhất thì khóa được nhả.
  - CLI báo lỗi rõ ràng khi job quản trị đang giữ khóa.
  - Không cần build thật để kiểm tra: test dùng PostgreSQL của Docker local.
- **Rủi ro:** Thấp. Nếu PostgreSQL không chạy thì build không lấy được khóa và dừng. Điều này chấp nhận được vì backend vốn cần PostgreSQL.

### Giai đoạn B — Độ trễ và hành vi của Agent (giá trị cao nhất)

Nhánh `feat/agent-fast-path`. Đổi hành vi trả lời, nên phải tăng version và khóa lại nguồn.

#### B1. Bỏ "quyết định lần 2" khi bằng chứng đủ mạnh

- **Vấn đề:** Sau truy hồi lần 1, LLM được gọi lại để thẩm định (p50 954 ms), nhưng 79/86 lần kết luận "sinh câu trả lời".
- **Giải pháp đề xuất:** Thêm một **cổng tất định** trong `decide_node`, chỉ áp dụng sau lần truy hồi đầu:
  - **Đi thẳng sang `generate`, không gọi LLM**, khi thỏa cả hai điều kiện:
    - điểm reranker cao nhất trong ngữ cảnh đã đóng gói ≥ ngưỡng τ;
    - nếu câu hỏi có thực thể thuốc hoặc hoạt chất được nhận diện, mọi thực thể đó đều xuất hiện trong ngữ cảnh đã đóng gói.
  - Ngược lại → **giữ nguyên** quyết định LLM như hiện nay (có thể `retry` hoặc `abstain`).
  - Ý tưởng "đánh giá viên truy hồi chấm độ tin cậy rồi chọn hành động theo ngưỡng" lấy từ CRAG [S3]; ý tưởng "chọn đường xử lý theo độ khó" lấy từ Adaptive-RAG [S4].
- **Số đo khả thi đã có (Giai đoạn 0, mục 4.0):** ngưỡng τ ≈ 0,4 tách hết 5 ca phải từ chối (điểm cao nhất 0,20) và cho **~73%** ca có câu trả lời đi đường nhanh.
- **Chọn τ chính thức khi triển khai:**
  1. Bổ sung khoảng 10 câu hỏi ngoài kho vào `evaluation/dev_dataset.json`. Hiện chỉ có 5 ca từ chối, quá ít để chốt ngưỡng. Phải tạo embedding cho các câu mới (khoảng 1 lô Gemini, rất ít quota).
  2. Chạy lại phép đo của mục 4.0 bằng **đúng đường truy hồi thật**: lấy `rerank_score` trong `packed_context`, có cả bổ sung thành phần biệt dược.
  3. Chọn τ theo quy tắc an toàn: τ ≥ 2 × điểm cao nhất của nhóm phải từ chối, và không ca từ chối nào vượt cổng. Bỏ lỡ cơ hội tăng tốc thì chấp nhận được; bỏ lỡ một lần từ chối thì không.
  4. Ghi τ, cách đo và số ca vào `data/method_sources.json` và `docs/METHODS_AND_FORMULAS.md`.
- **Ghi chú:** điểm reranker đã có sẵn trong ngữ cảnh đóng gói (`rerank_score`, `src/retrieval/contracts.py:65`), nên không cần thêm luồng dữ liệu. Khi reranker lỗi và hệ thống rơi về thứ tự RRF thì không có điểm, nên cổng phải **tự tắt** và giữ quyết định LLM.
- **Phương án dự phòng** nếu điểm reranker không tách được hai nhóm: giữ quyết định lần 2 nhưng chạy song song với việc dựng prompt sinh. Lợi ích nhỏ hơn, nên chỉ cân nhắc khi phương án chính thất bại.
- **File:**
  - `src/agent/nodes/workflow.py` (`decide_node`);
  - `src/agent/action_decision.py` (ghi `reason_code="evidence_gate_passed"` để truy vết);
  - `src/observability/versioning.py`;
  - test trong `tests/`;
  - `docs/ARCHITECTURE.md`.
- **Kiểm chứng:**
  - Test đơn vị cho cả hai nhánh của cổng.
  - Đo `agent_total` trên vài câu local.
  - Không chạy đánh giá riêng cho B1. Kết quả thật được đo trong **lần đánh giá đầy đủ duy nhất** ở cuối (mục 6), sau khi bạn duyệt. Kỳ vọng (theo số đo 4.0): ~73% câu trả lời bỏ được ~0,95 s, tức trung bình giảm ~0,7 s/câu; số lượt LLM ~2,62 → ~2,0/ca; tỷ lệ từ chối đúng không giảm.
- **Rủi ro:** Ca "đủ điểm nhưng thực ra lạc đề" sẽ không được LLM chặn ở bước này. Đã giảm nhờ: điều kiện thực thể; verifier phạm vi thực thể (`answer_verifier.py:100`); prompt sinh vốn yêu cầu nói rõ khi thiếu bằng chứng.

#### B2. Hợp đồng "từ chối một phần" (ca ABS-09)

- **Vấn đề:** Khi kho chỉ có một nửa câu hỏi (có tretinoin, không có retinol), hệ thống trả lời phần có nguồn và nói rõ phần thiếu. Đó là hành vi mong muốn, nhưng bộ chấm đếm là "rò rỉ".
- **Giải pháp:**
  - Định nghĩa kết quả `partial_abstention`: câu trả lời phải chứa câu khẳng định thiếu bằng chứng cho phần không có nguồn.
  - Cập nhật kỳ vọng của ABS-09 và bộ chấm tất định.
  - **Không** nới lỏng các ca từ chối toàn phần (ABS-10…12).
- **File:** `evaluation/dataset.json` (kỳ vọng ABS-09), bộ chấm trong `evaluation/`, `evaluation/README.md`.
- **Kiểm chứng:** Chấm lại offline trên `system_records.json` có sẵn, không gọi mô hình.
- **Rủi ro:** Đổi định nghĩa chỉ số. Phải ghi rõ trong báo cáo đánh giá để không so sánh lệch với mốc cũ.

### Giai đoạn C — Chất lượng dữ liệu kho (cần build lại kho, **phải được bạn duyệt**)

Gộp C1 + C2 vào **một** lần build lại để chỉ phải đánh giá một lần.

#### C1. Đo `avg_len` BM25 thật từ kho

- **Vấn đề:** Trong BM25, `avgdl` là **độ dài trung bình tài liệu của chính kho** [S5]. Hệ thống đang dùng 256, trong khi đo trên 965 đoạn đang chạy (tách từ kiểu WORD, chữ thường, bỏ dấu) được **trung bình ~129 token**, trung vị 63, p90 349. Với đoạn dài trung vị, hệ số chuẩn hóa độ dài `1 − b + b·dl/avgdl` (b = 0,75) là 0,43 khi dùng 256 nhưng là 0,62 khi dùng 129. Tức là hiện nay đoạn ngắn được cộng điểm quá tay.
- **Giải pháp:**
  - Khi build, tính `avg_len` bằng **đúng tokenizer** Qdrant dùng (WORD, lowercase, ascii_folding) trên các đoạn đã cắt.
  - Ghi vào manifest build. `active_bm25_document` đọc giá trị này cho truy vấn, để tài liệu và truy vấn luôn khớp.
  - Bỏ hằng số 256.
  - Tham số `avg_len` của Qdrant BM25 nằm trong tài liệu Text Search [S6].
- **File:**
  - `src/ingestion/bm25.py`, `src/ingestion/build.py`, `src/ingestion/manifest.py`;
  - `src/observability/versioning.py` (đổi `BM25_CONTRACT_ID`);
  - `docs/METHODS_AND_FORMULAS.md`, `data/method_sources.json`.
- **Kiểm chứng:**
  - Ablation offline trên kho ứng viên **trước khi kích hoạt**: so `bm25_only` và cấu hình đầy đủ với `evaluation/retrieval_baseline/official` và `dev`.
  - Chỉ kích hoạt nếu không bộ nào tụt Recall@Pack.
- **Rủi ro:** Phải build lại collection. Embedding lấy từ cache nên không tốn quota cho phần này.

#### C2. Làm sạch nhãn cột vô danh `column_1`

- **Vấn đề:** 249/908 bản ghi nguồn, tương ứng **289/965 đoạn** trong kho đang chạy, mang tiền tố `column_N:`. Đây là nhiễu cho BM25 (token vô nghĩa lặp lại) và cho embedding.
- **Giải pháp:**
  - Thêm một bước chuẩn hóa tất định trong pipeline ingest: bỏ nhãn `column_N:` khi đó là tên cột tự sinh, giữ nguyên giá trị.
  - **Không sửa file nguồn gốc**, vì `sha256` trong `data/sources/manifest.yaml` phải giữ nguyên.
- **File:** `src/ingestion/normalization.py` (hoặc `json_loader.py`), test đi kèm.
- **Kiểm chứng:** Test đơn vị trên mẫu thật; ablation như C1.
- **Bẫy cần xử lý — mã đoạn đổi:** `chunk_id` là UUIDv5 có chứa `content_hash` của văn bản (`src/ingestion/provenance.py:70-82`). Đổi chữ thì mã đoạn đổi, và **17 ca** đáp án chuẩn đang trỏ vào đoạn có `column_` (9 ca `official`, 8 ca `dev`). Cùng PR phải có một script ánh xạ mã cũ → mã mới theo khóa `(document_id, record_id, section_path, chunk_index)` rồi cập nhật `reference_context_ids` trong `evaluation/dataset.json` và `evaluation/dev_dataset.json`. Nếu không, ablation sẽ báo tụt Recall giả.
- **Rủi ro / chi phí:** văn bản của ~289 đoạn đổi, nên phải **tạo lại embedding cho ~289 đoạn** (khoảng 19 lô 16 đoạn qua Gemini, vài phút, tốn ít quota). Đây là lý do cần bạn duyệt.

### Giai đoạn D — Thử nghiệm: đo trước, chỉ áp dụng khi số liệu tốt

#### D1. Cắt đuôi ngữ cảnh theo điểm reranker

- **Ý tưởng:** Bỏ các đoạn cuối có điểm reranker rất thấp thay vì luôn đóng gói đủ 9 đoạn. Giảm token (hiện ~3.220 token/ca) nên sinh nhanh hơn.
- **Cách thử:** Trong ablation, thêm cấu hình "loại đoạn có điểm < ngưỡng" với 3–4 ngưỡng; ghi Recall@Pack và số ký tự trung bình đóng gói.
- **Tiêu chí áp dụng:** Recall@Pack trên **cả** `official` và `dev` không giảm, đồng thời số ký tự giảm ≥ 20%. Nếu hai bộ mâu thuẫn (như lần thử giảm ứng viên ở GĐ4) thì **không áp dụng**.
- **File (nếu áp dụng):** `src/retrieval/service.py`, `src/retrieval/context_packer.py`.

#### D2. `pymupdf4llm` cho PDF tải lên — **Hủy ngày 10/12/2026**

- Backend nay nhận `LLAMA_CLOUD_API_KEY` từ `.env` (`docker-compose.yml`), nên PDF tải lên ở trang quản trị đã đi qua LlamaParse và giữ được bảng, tiêu đề. `pypdf` chỉ còn là đường dự phòng khi trống khóa.
- Không cần thêm thư viện AGPL.
- **Việc theo dõi:** gói `llama-parse` 0.6.94 đã báo *deprecated* và khuyên chuyển sang SDK `llama-cloud` mới. Hiện vẫn chạy được. Khi chuyển, phải đổi `PARSER_CONTRACT_ID` (`src/ingestion/parser.py:26`) và thử parse lại vài PDF mẫu trước khi dùng.

---

## 5. Những việc KHÔNG làm và lý do

| Đề xuất | Quyết định | Lý do |
| --- | --- | --- |
| Semantic cache (cache theo câu hỏi gần nghĩa) | Không làm | Câu y khoa gần nghĩa có thể khác điều kiện, ví dụ "có thai" và "không có thai". Trả nhầm cache là rủi ro an toàn. Bản đánh giá cũng khuyên không làm. |
| Đưa LlamaIndex vào runtime (SentenceWindow, Docstore, Workflows) | Không làm | Trùng chức năng với `structural_chunks` và LangGraph hiện có; thêm phụ thuộc lớn (chống overengineering, RULES.md). |
| Chuyển vector sang pgvector | Không làm | Mất BM25 gốc và alias blue-green của Qdrant. |
| Lượng tử hóa INT8, payload index, gRPC | Hoãn | Kho 11,9 MB; không có truy vấn lọc; mỗi lời gọi Qdrant chỉ 11–15 ms. Xem lại khi kho > ~100.000 đoạn hoặc khi thêm lọc theo metadata. |
| Gộp Dense + BM25 bằng prefetch/RRF của Qdrant | Không làm | Hai kênh đã chạy song song; RRF trong Python là cần thiết để Graph chỉ thêm ứng viên (#203). |
| Khóa phân tán Redis, sliding-window rate limit bằng Redis | Hoãn | Backend 1 worker; giới hạn tần suất làm ở Nginx đơn giản hơn (A2). Làm khi có nhiều worker. |
| Cache embedding truy vấn trên Redis | Không làm | Đã có LRU trong tiến trình và cache câu trả lời (GĐ4 đã xem xét). |
| Đệm toàn bộ câu trả lời rồi mới gửi (SSE buffering) | Không làm | Mất lợi ích streaming (thời gian tới chữ đầu tiên). Verifier chỉ kiểm cấu trúc, và bản cuối luôn thay bản nháp. |
| Đổi Postgres sang `postgres:16-alpine` | Không làm | Đổi glibc → musl làm đổi collation; index chữ trên dữ liệu đang có có thể sai [S9]. |
| Overlap 1 câu khi `_hard_split` | Không làm | `_hard_split` chỉ chạy khi một câu đơn dài hơn 2.400 ký tự, rất hiếm. |
| Rollback Neo4j riêng trong `activate_knowledge` | Hoãn, ưu tiên thấp | Đã có kiểm tra trước và `rollback_job` kích hoạt lại build cũ (ghi lại cả Neo4j). |
| Nhóm C cũ (classifier an toàn, auto-hash version) | Không làm | Đã đánh giá là không khuyến nghị (CLAUDE.md). |
| E2 — Hạn mức số câu mỗi ngày cho tài khoản đã đăng nhập (Redis) | Không làm | Quyết định của bạn ngày 10/12/2026: người dùng đã đăng nhập được chat thoải mái. Chống spam chỉ dựa vào giới hạn tần suất theo IP ở Nginx (A2). |

---

## 6. Thứ tự triển khai và các điểm cần bạn duyệt

### 6.1 Lộ trình theo PR

| Bước | PR / nhánh | Nội dung | Đổi hành vi trả lời? | Cần bạn duyệt |
| ---: | --- | --- | --- | --- |
| 1 | `feat/ops-hardening` | A1, A3, A4, A5 | Không | Không. Có rebuild backend nên sẽ báo trước khi restart |
| 2 | `feat/chat-rate-limit` | A2 | Không | Báo trước khi restart frontend |
| 3 | `feat/answer-feedback-and-kb-lock` | E1 (👍/👎) + E3 (khóa advisory) | Không | Báo trước khi restart backend và frontend |
| 4 | `feat/partial-abstention-contract` | B2 (chỉ đụng bộ chấm, chấm lại offline) | Không | Không |
| 5 | `feat/agent-evidence-gate` | B1: thêm ca từ chối vào `dev`, đo τ, cài cổng | **Có**: tăng version, khóa nguồn | ~1 lô embedding cho các câu mới (rất ít quota) |
| 6 | `feat/bm25-measured-avg-len` + làm sạch bảng | C1 + C2, một lần build kho ứng viên, ánh xạ mã đáp án, ablation | **Có** | **Có**: build lại kho + embedding ~289 đoạn |
| 7 | (thử nghiệm) | D1: thêm cấu hình cắt đuôi vào ablation; chỉ áp dụng nếu đạt tiêu chí | Có (nếu áp dụng) | Không |
| 8 | — | **Đánh giá đầy đủ MỘT lần** cho toàn bộ bước 5–7 | — | **Có**: tốn quota Gemini + Judge NVIDIA |

Vì sao theo thứ tự này:
- A trước vì nhanh, không đổi đường trả lời và bảo vệ ngay site công khai.
- E1 + E3 ngay sau A vì cũng không đổi đường trả lời. E3 phải có **trước** bước 6 (build lại kho), để lần build đó đã được bảo vệ khỏi việc ghi chồng.
- B2 trước B1 để bộ chấm đã đúng khi đo hiệu quả của B1.
- C sau B vì phải build lại kho, và nên gộp mọi thay đổi dữ liệu vào một lần build.
- D1 đứng trước lần đánh giá để chỉ phải đánh giá một lần.

### 6.2 Danh sách cần bạn xác nhận khi tới bước tương ứng

1. Restart backend (bước 1, 3) và frontend (bước 2, 3). Mỗi lần site gián đoạn vài giây.
2. Embedding một lô nhỏ cho các câu hỏi ngoài kho mới thêm (bước 5).
3. Build lại và kích hoạt kho mới, kèm embedding lại ~289 đoạn (bước 6). Build cũ được giữ làm đường lùi.
4. Lần đánh giá đầy đủ duy nhất (bước 8).

### 6.3 Định nghĩa "xong" cho toàn kế hoạch

- Bước 1–7 đã merge với CI xanh.
- Lần đánh giá đầy đủ cho thấy: tỷ lệ từ chối đúng không giảm, Faithfulness không giảm quá khoảng tin cậy 95%, p50 thời gian trả lời giảm, số lượt LLM/ca giảm.
- `docs/METHODS_AND_FORMULAS.md` có nguồn cho τ, `avg_len` và mọi ngưỡng mới.
- `evaluation/retrieval_baseline/` được đo lại sau khi kho mới được kích hoạt.

### 6.4 Kết quả thực hiện (10/12/2026)

| Bước | Kết quả |
| ---: | --- |
| 1–4 | Đã merge (#208–#211). |
| 5 | Đã merge (#212). τ hiệu chỉnh = 0,72 trên 21 câu phải từ chối. Bộ chính thức có 41/80 ca trả lời đi đường nhanh. |
| 6 | **Không đạt, không kích hoạt, không merge mã.** Chi tiết bên dưới. |
| 7 | **Không đạt, không áp dụng.** Giữ script thí nghiệm. Chi tiết bên dưới. |
| 8 | Đã chạy một lần đầy đủ (11/12/2026), fingerprint `fa9032ebde2dec1ed0faa08b`, build `7f5511b8dda3979a5552`. Chi tiết bên dưới. |

**Bước 6 (C1 + C2).**

- Đã build kho ứng viên `6649af09520d846544ba`. Embedding lại đúng 289 đoạn qua 19 lô; 676 đoạn còn lại lấy từ cache.
- `avg_len` đo được 127,13 token. Ánh xạ đúng 17 mã đáp án (9 `official`, 8 `dev`) theo vị trí đoạn.
- Ablation không có Graph, vì kho ứng viên chưa có đồ thị Neo4j riêng. Cùng mã đo, cùng vector truy vấn. Recall@Pack:

| Bộ / cấu hình | Build `7f55…` | Chỉ C1 | Chỉ C2 | C1 + C2 |
| --- | ---: | ---: | ---: | ---: |
| official `dense_bm25` | 0,8125 | 0,8125 | 0,8125 | 0,8125 |
| official `dense_bm25_rerank` | 0,9 | **0,8875** | 0,9125 | **0,8875** |
| dev `dense_bm25` | 0,7375 | 0,7375 | **0,725** | **0,725** |
| dev `dense_bm25_rerank` | 0,7875 | 0,7875 | 0,7875 | 0,7875 |

- C1 và C2, mỗi thay đổi khi đứng riêng, đều tụt ở đúng một bộ (1 ca/80). Như vậy chúng không đạt tiêu chí "không bộ nào tụt Recall@Pack".
- Ca đổi với C1 + C2:
  - tệ đi: `SAF-14`, `SYM-07` (official, có reranker) và `CAR-103` (dev, không reranker);
  - tốt lên: `CMP-04`.
- Mức chênh nằm trong nhiễu 1 ca, nhưng tiêu chí không được nới. Kho vẫn ở build `7f5511b8dda3979a5552`. Collection ứng viên và collection thử đã xóa. Embedding của 289 đoạn mới vẫn còn trong cache.
- Nếu làm lại: nên đo trên bộ ca lớn hơn, hoặc kèm Graph sau khi có cách dựng đồ thị ứng viên riêng, trước khi quyết định.

**Bước 7 (D1).**

- `python -m evaluation.context_pruning_ablation` chạy cấu hình `full`. Mốc khớp `evaluation/retrieval_baseline`: Recall@Pack 0,9125 (official) và 0,7875 (dev).
- Bỏ đoạn đã đóng gói có điểm reranker < τ, luôn giữ đoạn đầu. Kết quả ở `evaluation/results/context_pruning_ablation.json`:

| τ | Recall@Pack official | Recall@Pack dev | Giảm ký tự official / dev |
| ---: | ---: | ---: | ---: |
| không cắt | 0,9125 | 0,7875 | — |
| 0,01 | 0,9 | 0,775 | 8,2% / 6,4% |
| 0,02 | 0,875 | 0,775 | 13,3% / 11,6% |
| 0,05 | 0,875 | 0,7375 | 25,3% / 23,7% |
| 0,1 | 0,8375 | 0,6875 | 34,6% / 32,6% |

- Ngay ngưỡng thấp nhất cũng làm mất đoạn đáp án ở cả hai bộ. Các ngưỡng giảm được ≥ 20% ký tự thì mất 3–8 ca. Vì vậy không áp dụng.

**Bước 8 (đánh giá đầy đủ).**

- `evaluation/results/` (System `gemini-3.5-flash-lite`, Judge `nvidia/nemotron-3.5-super-vl-120b-a12b`). Lần chạy có 2 ca lỗi tạm thời phía Gemini (TRT-13, TRT-14) và một chỉ số bị Judge trả 429 (CAR-10). Cả ba đã được chạy lại; bản cuối không còn lỗi.
- So với mốc fingerprint `a5671c8…`:

| Chỉ số | Mốc cũ | Lần này |
| --- | ---: | ---: |
| Faithfulness | 0,9625 [0,929; 0,985] | 0,9565 [0,925; 0,981] |
| Answer Relevancy | 0,9107 | 0,8993 |
| Context Precision | 0,938 | 0,8877 |
| Context Recall | 0,9271 | 0,9469 |
| Answer Correctness | 0,6997 | 0,7007 |
| ID Recall (truy hồi / sinh) | 0,875 | 0,90 |
| Từ chối đúng | 19/20 | 20/20 (định nghĩa ABS-09 đổi ở bước 4) |
| Lượt LLM/ca | 2,62 | **2,22** |
| Token/ca sinh | 3.220 | 3.982 |
| p50 thời gian ca có câu trả lời | 4.885 ms | 5.587 ms |

- Cổng bằng chứng mở ở 38/79 ca có câu trả lời. So hai nhóm trong cùng lần chạy:
  - đi qua cổng: Faithfulness 0,959, p50 4.862 ms;
  - đi qua LLM: Faithfulness 0,954, p50 6.019 ms.
- **Vì sao p50 tổng không giảm:** chính Gemini chậm hơn hôm đo. Lượt quyết định đầu tiên không đổi mã nhưng p50 tăng từ 780 lên 1.208 ms; lượt sinh tăng từ 1.039 lên 1.434 ms. Vì vậy tiêu chí "p50 giảm" chưa kết luận được qua hai lần chạy khác ngày. Trong cùng một lần chạy, cổng rút ngắn p50 khoảng 1,2 giây.
- **Đánh đổi đã biết của B1:**
  - Ca qua cổng sinh câu trả lời từ toàn bộ ngữ cảnh đóng gói, không thu hẹp vào các đoạn hỗ trợ trực tiếp. Vì vậy Context Precision giảm (0,844 so với 0,927 ở nhóm LLM) và token tăng, trong khi Context Recall tăng (0,974 so với 0,923).
  - TRT-16 (biệt dược Diane-35) đi đường LLM, thử lại rồi từ chối vì thiếu bằng chứng. Lần trước ca này được trả lời. Đây là dao động của quyết định LLM, cổng không tham gia.
- **Sửa cách đếm** trong `evaluation/collect.py::llm_call_count`: trước đây đếm mọi quyết định, kể cả quyết định tất định của cổng. Nay chỉ đếm lượt có ghi timing `agent_decision_N` (tức có gọi LLM). Trường `llm_calls` của lần chạy này được tính lại từ `timings_ms` đã lưu, không gọi lại API.
- Ablation trong `evaluation/results/ablation.json` dùng truy vấn của lần collect này, nên không so trực tiếp với `evaluation/retrieval_baseline/` (vốn dùng truy vấn của lần collect cũ).

**Phân tích sau đánh giá (11/12/2026).**

- So từng ca (bootstrap 2.000 lần):
  - chỉ Context Precision giảm có ý nghĩa thống kê: −0,050, CI95 [−0,099; −0,003];
  - Faithfulness, Answer Relevancy, Answer Correctness đều có CI95 chứa 0. Bỏ riêng TRT-16 (từ chối do quyết định LLM dao động, tính 0 điểm) thì các chỉ số này không giảm.
- Toàn bộ mức giảm Context Precision nằm ở 38 ca qua cổng: −0,125, CI95 [−0,19; −0,06].
  - Nguyên nhân: các ca này mất bước LLM chọn đoạn hỗ trợ, nên nhận cả khoảng 7 đoạn thay vì 2–3.
  - ID Recall của nhóm này tăng (0,947 → 0,974), nhưng ID Precision giảm (0,43 → 0,14) và token đầu vào tăng khoảng 60%.
- Thử chọn đoạn tất định khi cổng mở (`python -m evaluation.evidence_gate_context_selection`, kết quả ở `evaluation/calibration/evidence_gate_context_selection.json`).
  - Tiêu chí đặt trước: không mất đoạn chuẩn so với gửi toàn bộ, trên cả hai bộ. **Không quy tắc nào đạt.**
  - Top-N theo điểm reranker mất 6–14 ca `official`. Lọc theo tỷ lệ với điểm cao nhất mất 1–7 ca. N đoạn đầu theo thứ tự đóng gói: `pack_6` giữ đủ ở `official` nhưng mất SYM-110 ở `dev`, và chỉ bớt khoảng 1 đoạn.
  - Lý do: đoạn chuẩn thường không nằm trong nhóm điểm reranker cao nhất. Điểm reranker đủ tốt để biết "có bằng chứng mạnh" (dùng cho cổng), nhưng không đủ để thay LLM chọn đoạn nào là đoạn hỗ trợ.

---

## 7. Giải thích thuật ngữ

| Thuật ngữ | Nghĩa |
| --- | --- |
| **LLM call / lượt gọi LLM** | Một lần gửi yêu cầu tới mô hình ngôn ngữ (Gemini/Qwen). Mỗi lượt tốn thời gian và quota. |
| **Fast-path / đường nhanh** | Nhánh xử lý bỏ qua một bước tốn kém khi điều kiện an toàn đã thỏa. |
| **Reranker** | Mô hình BGE chấm lại mức liên quan giữa câu hỏi và từng đoạn, cho điểm chính xác hơn tìm kiếm ban đầu. |
| **Recall@Pack** | Tỷ lệ câu hỏi mà đoạn tài liệu đúng nằm trong ngữ cảnh đã đóng gói gửi cho mô hình. |
| **Ablation** | Thí nghiệm bật/tắt hoặc đổi từng thành phần để đo ảnh hưởng của nó. Ở đây chạy offline, không gọi mô hình sinh. |
| **BM25 / `avg_len`** | Thuật toán tìm theo từ khóa. `avg_len` là độ dài trung bình tài liệu, dùng để không thiên vị đoạn dài. |
| **RRF** | Reciprocal Rank Fusion: trộn nhiều danh sách xếp hạng bằng cách cộng 1/(k + thứ hạng). |
| **Blue-green / alias** | Dựng kho mới song song rồi chuyển "biển tên" (alias) sang, để chuyển đổi không gián đoạn và lùi lại được. |
| **Split-brain** | Hai kho dữ liệu (Qdrant và Neo4j) tạm thời trỏ tới hai phiên bản khác nhau. |
| **Connection pool / pre-ping** | Bể kết nối dùng lại tới cơ sở dữ liệu; pre-ping là kiểm tra kết nối còn sống trước khi dùng. |
| **Rate limit (giới hạn tần suất)** | Chặn một nguồn gửi quá nhiều request trong một khoảng thời gian. |
| **SSE / streaming** | Server-Sent Events: server đẩy từng mảnh chữ tới trình duyệt khi mô hình đang sinh. |
| **TTFT** | Time To First Token: thời gian từ lúc gửi câu hỏi tới khi chữ đầu tiên hiện ra. |
| **Quantization (lượng tử hóa)** | Nén vector từ số thực 32 bit xuống 8 bit để tiết kiệm RAM, đổi lại sai số nhỏ. |
| **Collation** | Quy tắc so sánh và sắp xếp chuỗi của hệ điều hành; đổi thư viện C có thể đổi quy tắc này. |
| **AGPL** | Giấy phép mã nguồn mở yêu cầu công bố mã nguồn cả khi phần mềm chỉ được cung cấp qua mạng. |

---

## 8. Nguồn tham khảo

- **[S1]** SQLAlchemy 2.0 – Connection Pooling, *Dealing with Disconnects*. <https://docs.sqlalchemy.org/en/20/core/pooling.html#dealing-with-disconnects>
- **[S2]** Nginx – Module `ngx_http_limit_req_module`. <https://nginx.org/en/docs/http/ngx_http_limit_req_module.html>
- **[S3]** Yan et al., 2024. *Corrective Retrieval Augmented Generation (CRAG)*. arXiv:2401.15884. <https://arxiv.org/abs/2401.15884>
- **[S4]** Jeong et al., 2024. *Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs through Question Complexity*. NAACL 2024, arXiv:2403.14403. <https://arxiv.org/abs/2403.14403>
- **[S5]** Robertson & Zaragoza, 2009. *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in IR 3(4). <https://doi.org/10.1561/1500000019>
- **[S6]** Qdrant – Text search / BM25 (tham số `k`, `b`, `avg_len`, tokenizer). <https://qdrant.tech/documentation/>
- **[S7]** PyMuPDF4LLM API (`to_markdown`, bảng Markdown, `IdentifyHeaders`). <https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/api.html>
- **[S8]** PyMuPDF – Giấy phép (AGPL-3.0 hoặc thương mại). <https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright>
- **[S9]** PostgreSQL Wiki – *Locale data changes* (đổi thư viện C làm hỏng index chữ). <https://wiki.postgresql.org/wiki/Locale_data_changes>
- **[S10]** Qdrant – Quantization (dùng cho kho lớn, cần rescore). <https://qdrant.tech/documentation/guides/quantization/>
- **[S11]** Qdrant – Indexing / payload index (tăng tốc truy vấn có lọc). <https://qdrant.tech/documentation/concepts/indexing/>
- **[S12]** Qdrant – Hybrid and Multi-Stage Queries (prefetch, RRF). <https://qdrant.tech/documentation/concepts/hybrid-queries/>
- **[S14]** PostgreSQL – *Explicit Locking: Advisory Locks* và *Advisory Lock Functions* (`pg_try_advisory_lock`). <https://www.postgresql.org/docs/16/explicit-locking.html#ADVISORY-LOCKS>, <https://www.postgresql.org/docs/16/functions-admin.html#FUNCTIONS-ADVISORY-LOCKS>
- **[S13]** Redis – Distributed Locks (`SET NX PX` + kiểm tra chủ sở hữu khi nhả khóa), dùng khi mở rộng nhiều worker. <https://redis.io/docs/latest/develop/clients/patterns/distributed-locks/>
