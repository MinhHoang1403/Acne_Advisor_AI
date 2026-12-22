# Bộ đánh giá Acne Advisor AI

Một lệnh chạy 4 bước chính: đo luật an toàn (offline), thu thập câu trả lời, chấm RAGAS và viết
báo cáo. Kết quả ghi vào `evaluation/results/`. Ablation truy hồi chạy riêng khi cần so một thay đổi
truy hồi.

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_all
```

Yêu cầu:
- container `acne_qdrant`, `acne_neo4j`, `acne_postgres`, `acne_redis` đang chạy;
- `.env` có `GOOGLE_API_KEY` (System LLM và embeddings) và `NVIDIA_API_KEY` (Judge);
- cài phụ thuộc bằng `pip install -r requirements.txt` (nhóm `evaluation` trong `pyproject.toml`).

## Cấu trúc

Thư mục tổ chức theo hướng dẫn của RAGAS ([Datasets](https://docs.ragas.io/en/stable/concepts/datasets/),
[Experimentation](https://docs.ragas.io/en/stable/concepts/experimentation/)): dữ liệu đề tách khỏi
kết quả chạy; bộ đề được quản lý phiên bản bằng Git và ghim build kho tri thức.

```
evaluation/
├── datasets/           # dữ liệu đề (đầu vào), đưa lên Git
│   ├── benchmark.json        # bộ đề chính thức 100 ca (80 trả lời + 20 từ chối)
│   ├── abstain_cases.json    # 20 ca phải từ chối viết tay (nguồn của benchmark.json)
│   ├── benchmark_review.json # đọc duyệt: ca bị loại (kèm lý do) và câu hỏi viết gọn lại
│   ├── dev.json              # bộ phát triển 110 ca, tách rời bộ chính thức
│   └── safety_holdout.json   # 96 ca cho luật an toàn
├── prompts/            # ví dụ few-shot tiếng Việt của prompt Judge
├── calibration/        # hiệu chỉnh ngưỡng cổng bằng chứng (nguồn của τ = 0,72)
├── results/            # kết quả lần chạy (tạo khi chạy run_all)
└── *.py                # mã đánh giá
```

| File | Vai trò |
| --- | --- |
| `build_benchmark.py` | Dựng `benchmark.json`. Các bước: `generate` (RAGAS `TestsetGenerator` trên đồ thị tri thức dựng từ đoạn kho, mô hình sinh `z-ai/glm-5.3-flash` qua NVIDIA NIM), `validate` (kiểm tra tất định, và Faithfulness của đáp án chuẩn phải bằng 1), `assemble`. Kết quả trung gian ở `data/cache/benchmark/` (không đưa lên Git; chạy lại không tốn quota). |
| `metric_prompts.py` | Dịch ví dụ few-shot của prompt Judge sang tiếng Việt bằng `prompt.adapt()` theo hướng dẫn RAGAS và lưu cố định. Mã băm tệp prompt nằm trong chữ ký chấm điểm. |
| `run_all.py` | Điều phối 4 bước mặc định `safety, collect, score, report`; `--stages ablation` chạy riêng ablation truy hồi. Tùy chọn: `--stages`, `--dataset`, `--limit`, `--cases`, `--no-judge`, `--results-dir`. |
| `collect.py` | Chạy `run_clinical_agent` thật. Checkpoint theo fingerprint pipeline và mã `src/`; điều tiết 15 RPM của Gemini (tính cả lượt thử lại); dừng hẳn sau 3 ca lỗi hạ tầng liên tiếp. Chỉ nhận câu trả lời của model chính `GOOGLE_MODEL`: ca rơi sang model dự phòng được thử lại và không lưu checkpoint, nên kết quả không trộn model. |
| `scoring.py` | 5 chỉ số RAGAS với Judge NVIDIA NIM và độ đúng khi từ chối. Mỗi chỉ số chấm một lần (mặc định RAGAS). Checkpoint theo ca; ca còn lỗi chỉ số không được giữ và sẽ chấm lại ở lần chạy sau. |
| `safety.py` | Recall và tỷ lệ báo động nhầm của luật an toàn, chạy offline. |
| `ablation.py` | 3 cấu hình truy hồi lồng nhau, chấm Recall@K, MRR, NDCG. Chạy riêng bằng `--stages ablation`. |
| `evidence_gate_calibration.py` | Đo điểm reranker trên bộ dev để chọn ngưỡng cổng bằng chứng; ghi `calibration/evidence_gate.json`. |
| `report.py` | Ghi `summary.json` và `REPORT.md`. |
| `common.py` | Đường dẫn, đọc bộ ca, khoảng tin cậy bootstrap. |

### Bộ đề

- **`benchmark.json`**: 100 ca tiếng Việt, ghim build `4ebb569e53c6117ca1b5`.
  - 80 ca trả lời một lượt do RAGAS sinh; mỗi ca có `reference_context_ids` và `provenance`.
    - 42 câu hỏi dài (trên 200 ký tự, hoặc gắn lời khuyên với tên người cụ thể) được viết gọn lại theo cách
      người dùng hỏi, ghi ở mục `rewrite` của `benchmark_review.json`; câu gốc giữ ở `provenance.original_user_input`.
    - Lý do: 112 câu hỏi thật trên web (20/11–10/12/2026) có trung vị 51 ký tự, dài nhất 143; trước khi viết lại,
      câu hỏi của bộ đề có trung vị 210 ký tự, dài nhất 594. Sau khi viết lại: trung vị 122, dài nhất 198.
  - 20 ca phải từ chối lấy từ `abstain_cases.json`: 8 ca an toàn có mức độ, 6 ca thiếu bằng chứng (đã dò trên toàn kho), 6 ca ngoài phạm vi.
  - Không trùng câu hỏi, không chung đoạn chuẩn với bộ dev. Bộ cũ (80 ca viết tay) còn trong lịch sử Git.
- **`dev.json`**: 110 ca (seed `20261204`), chỉ dùng để tinh chỉnh và hiệu chỉnh, không dùng để báo cáo.
  Lệnh chạy: `python -m evaluation.run_all --dataset evaluation/datasets/dev.json --results-dir <thư mục tạm>`.
- **`safety_holdout.json`**: 96 ca cho 13 luật an toàn.
  - `holdout`: 56 ca viết trước khi sửa luật, là phép đo độc lập.
  - `regression`: 40 ca viết sau các đợt sửa lỗi. HO-ANA-02 được chuyển sang đây vì đã sửa sau khi đo.

## Chỉ số

1. **RAGAS** (Es et al., 2024): Faithfulness, Answer Relevancy, Context Precision, Context Recall,
   Answer Correctness (75% sự kiện + 25% ngữ nghĩa).
   - **Judge:** `nvidia/nemotron-3.5-super-vl-120b-a12b`, khác họ với System LLM Gemini để tránh tự thiên vị (Zheng et al., 2023). Dùng một Judge cố định cho cả lần chạy.
   - **Mỗi chỉ số chấm một lần**, đúng mặc định của RAGAS. Từ 22/12/2026 bỏ chấm lặp 3 lần lấy trung vị để giảm thời gian và quota; điểm Judge NIM không tất định nên một ca có thể lệch nhẹ giữa hai lần chạy.
   - **Prompt Judge** dùng ví dụ tiếng Việt, nên điểm không so trực tiếp với các lần chạy trước 15/12/2026.
     Bước tách mệnh đề (Faithfulness, Answer Correctness) có thêm một ví dụ giữ điều kiện đi kèm
     mệnh đề (`project_examples` trong `prompts/metric_prompts_vietnamese.json`).
   - Judge được gửi tối đa 2 lượt song song, trần 24 RPM (`JUDGE_CONCURRENCY`, `JUDGE_RPM`); 4 lượt song song bị NIM trả 429 liên tục (đo 18/12/2026).
   - Chi phí một lần chạy đầy đủ (ước tính): khoảng 14 lượt Judge cho mỗi ca trả lời, phần lớn là Context
     Precision (một lượt cho mỗi đoạn, tối đa 9 đoạn). 80 ca trả lời là khoảng 1.100 lượt, gần 50 phút ở 24 RPM.
     Bước collect tốn khoảng 3 lượt Gemini mỗi ca, khoảng 25 phút cho 100 ca.
   - Ca phải trả lời mà hệ thống từ chối hoặc lỗi nhận 0 ở chỉ số sinh, không bị loại khỏi mẫu số.
   - **Ngữ cảnh đưa cho Judge:**
     - Faithfulness chấm trên đúng các đoạn LLM sinh đã nhận (`retrieved_contexts`).
     - Context Precision và Context Recall là chỉ số của **bộ truy hồi** theo định nghĩa RAGAS, nên chấm trên gói đoạn ở lượt truy hồi cuối, trước bước LLM chọn đoạn (`retrieval_contexts`).
2. **Từ chối đúng:** ca đạt khi hệ thống từ chối đúng loại (`safety` / `out_of_scope` / `insufficient_evidence`); với ca an toàn còn phải đúng mức độ. Lỗi hạ tầng không bao giờ được tính là từ chối đúng.
3. **Luật an toàn offline:** recall (bất kỳ luật / đúng luật) và tỷ lệ báo động nhầm, tách `holdout` và `regression`.
4. **Ablation truy hồi** (`--stages ablation`): so 3 cấu hình `dense_bm25` → `dense_bm25_rerank` → `full` (thêm Graph Neo4j).
   - Truy vấn đầu vào là truy vấn song ngữ agent thật đã dùng ở lượt truy hồi đầu (lấy từ bước collect).
   - Chỉ số: Recall@3/@5/@Pack (Manning et al., 2008), MRR (Voorhees, 1999), NDCG (Järvelin & Kekäläinen, 2002), kèm thời gian trung vị mỗi truy vấn.
   - `--ablation-configs dense_bm25_rerank,full` chỉ chạy các cấu hình được chọn.

Mọi trung bình kèm CI95 bootstrap percentile (Efron & Tibshirani, 1993; 2.000 lần, seed `20261130`).

### So một thay đổi truy hồi

Không lưu số gốc cố định. Mỗi lần so, chạy ablation cho cả kho đang chạy và bản thay đổi trên cùng truy vấn, cùng ngày:

```powershell
python -m evaluation.run_all --stages ablation --results-dir <thư mục tạm> --records evaluation/results/system_records.json
```

Lý do:
- **Embedding Gemini không tất định:** cùng một câu, hai lần gọi lệch tới cosine 0,998, đủ làm khoảng 20 ca dao động.
  - Vì vậy vector truy vấn được lưu ở `data/cache/ablation_query_embeddings.json` để dùng lại.
  - Chỉ so hai kết quả có cùng `query_embeddings_sha256`.
- **Qdrant có thể lệch rất nhỏ giữa các ngày**, do thống kê BM25 sau khi gộp segment.

## Kết quả

`evaluation/results/` gồm:
- `system_records.json`: đầu ra hệ thống, cũng là checkpoint;
- `scored_records.json`: checkpoint chấm điểm;
- `safety.json`, `summary.json`, `REPORT.md` (và `ablation.json` nếu chạy bước ablation).

Bước `report` dừng nếu điểm chấm không khớp bản ghi hệ thống hiện tại, hoặc trộn nhiều Judge hay fingerprint. Nhờ vậy báo cáo không bao giờ ghép số liệu của các lần chạy khác nhau.

Kết quả của bộ đề cũ (lần chạy 11/12/2026) nằm ở commit `d5a7984` trong lịch sử Git. Bộ đánh giá cũ hơn (RAGChecker, 8 cấu hình ablation) nằm ở Git tag `eval-archive`.
