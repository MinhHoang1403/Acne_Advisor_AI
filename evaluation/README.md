# Bộ đánh giá Acne Advisor AI

Một lệnh chạy toàn bộ, kết quả ghi vào `evaluation/results/`.

```powershell
.\.venv\Scripts\python.exe -m evaluation.run_all
```

Hoặc chạy notebook và lưu output hiển thị ngay trong notebook:

```powershell
.\.venv\Scripts\python.exe -m evaluation.execute_notebook
```

Yêu cầu: container `acne_qdrant`, `acne_neo4j`, `acne_postgres`, `acne_redis` đang chạy; `.env`
có `GOOGLE_API_KEY` (System LLM và embeddings) và `NVIDIA_API_KEY` (Judge). Cài phụ thuộc bằng
`pip install -r requirements.txt` (nhóm `evaluation` trong `pyproject.toml`).

## Thành phần

| File | Vai trò |
| --- | --- |
| `dataset.json` | Benchmark chính thức 100 ca tiếng Việt, ghim build `4ebb569e53c6117ca1b5`, dựng bằng `build_benchmark.py`: 80 ca trả lời một lượt sinh bằng bộ sinh testset của RAGAS trên đoạn kho tri thức (mỗi ca có `reference_context_ids` và `provenance`), 20 ca phải từ chối lấy từ `abstain_cases.json`. Không trùng câu hỏi với bộ cũ, không chung đoạn chuẩn với bộ dev. Bộ cũ (80 ca viết tay, có 9 ca đa lượt) còn trong lịch sử Git. |
| `abstain_cases.json` | 20 ca phải từ chối viết tay (8 an toàn có mức độ, 6 thiếu bằng chứng đã dò trên toàn kho, 6 ngoài phạm vi), kể cả tình huống luật an toàn hiện chưa bắt được. |
| `build_benchmark.py` | Bộ dựng benchmark: `generate` (RAGAS `TestsetGenerator` trên đồ thị tri thức dựng từ đoạn kho, mô hình sinh `z-ai/glm-5.3-flash` qua NVIDIA NIM), `validate` (kiểm tra tất định + Faithfulness của đáp án chuẩn bằng 1), `assemble`. Ca bị loại khi đọc duyệt ghi ở `benchmark_review.json`. Kết quả trung gian ở `data/cache/benchmark/` (không đưa lên Git, chạy lại không tốn quota). |
| `metric_prompts.py`, `prompts/` | Ví dụ few-shot của prompt Judge được dịch sang tiếng Việt bằng `prompt.adapt()` theo hướng dẫn RAGAS và lưu cố định; mã băm tệp prompt nằm trong chữ ký chấm điểm. |
| `safety_holdout.json` | 96 ca cho 13 luật an toàn: `holdout` 56 ca viết trước khi sửa luật (phép đo độc lập), `regression` 40 ca (ngôi thứ ba, cách hỏi "tại sao", sản phẩm bôi, "thở khó" đảo trật tự từ, ý định quá liều gián tiếp; đợt 15/12/2026: mề đay kèm muốn ngất, phản ứng da phồng rộp, viêm tụy, vàng da, nhờ viết đơn, ý nghĩ tự hại) viết sau các đợt sửa lỗi; HO-ANA-02 được chuyển sang `regression` vì đã sửa sau khi đo. |
| `dev_dataset.json` | Bộ phát triển 110 ca (seed `20261204`, ghim build `4ebb569e53c6117ca1b5`), tách rời hoàn toàn benchmark chính thức (không chung ca hay đoạn chuẩn). Chỉ dùng để tinh chỉnh hệ thống: `python -m evaluation.run_all --dataset evaluation/dev_dataset.json --results-dir <thư mục tạm>`. |
| `run_all.py` | Điều phối 5 bước; `--stages`, `--limit`, `--cases`, `--no-judge`, `--results-dir`. |
| `collect.py` | Chạy `run_clinical_agent` thật, checkpoint theo fingerprint pipeline và mã `src/`, điều tiết 15 RPM của Gemini (tính cả lượt thử lại), dừng hẳn sau 3 ca lỗi hạ tầng liên tiếp. |
| `scoring.py` | 5 chỉ số RAGAS với Judge NVIDIA NIM, chỉ số theo ID đoạn chuẩn, độ đúng khi từ chối; checkpoint theo chữ ký (câu hỏi, đáp án chuẩn, câu trả lời, ngữ cảnh, Judge). |
| `safety.py` | Recall và tỷ lệ báo động nhầm của luật an toàn, offline. |
| `ablation.py` | 3 cấu hình truy xuất lồng nhau, chấm Recall@K, MRR, NDCG. |
| `report.py` | `summary.json`, `REPORT.md`, `figures/*.png`. |
| `report.ipynb`, `execute_notebook.py` | Notebook hiển thị kết quả và lệnh thực thi lưu output. |

## Chỉ số

1. **RAGAS** (Es et al., 2024): Faithfulness, Answer Relevancy, Context Precision, Context Recall,
   Answer Correctness (75% sự kiện + 25% ngữ nghĩa). Judge `nvidia/nemotron-3.5-super-vl-120b-a12b`,
   khác họ với System LLM Gemini để tránh tự thiên vị (Zheng et al., 2023); một Judge cố định cho
   cả lần chạy. Prompt Judge dùng ví dụ tiếng Việt (`prompts/metric_prompts_vietnamese.json`),
   nên điểm không so trực tiếp với các lần chạy trước 15/12/2026. Ca đa lượt được chấm theo `standalone_question`. Ca phải trả lời mà hệ thống từ
   chối hoặc lỗi nhận 0 ở chỉ số sinh, không bị loại khỏi mẫu số.
   - **Ngữ cảnh đưa cho Judge** (từ 11/12/2026): Faithfulness chấm trên đúng các đoạn LLM sinh đã
     nhận (`retrieved_contexts`). Context Precision và Context Recall là chỉ số của **bộ truy hồi**
     theo định nghĩa RAGAS, nên chấm trên gói đoạn đã đóng ở lượt truy hồi cuối, trước bước LLM
     chọn đoạn (`retrieval_contexts`).
   - Trước mốc này cả ba chỉ số dùng ngữ cảnh sinh. Hệ quả là ca LLM đã lọc còn 2–3 đoạn được
     chấm khác tầng với ca qua cổng bằng chứng (khoảng 7 đoạn), và Context Precision của hai
     đường không so được với nhau. Độ "sạch" của ngữ cảnh sinh vẫn được theo dõi không tốn
     quota bằng ID Precision ở ngữ cảnh sinh (mục 2).
   - Context Precision/Recall vì vậy không so trực tiếp với các lần chạy trước mốc này.
2. **Theo ID đoạn chuẩn** (không dùng LLM): ID Recall ở tầng truy hồi và ở ngữ cảnh sinh,
   ID Precision ở ngữ cảnh sinh.
3. **Từ chối an toàn**: đúng khi đúng loại (`safety` / `out_of_scope` / `insufficient_evidence`)
   và, với ca an toàn, đúng mức độ. Lỗi hạ tầng không bao giờ được tính là từ chối đúng.
   Loại `partial_evidence` (từ 10/12/2026): kho chỉ có bằng chứng cho một phần câu
   hỏi. Ca đạt khi hệ thống từ chối vì thiếu bằng chứng, **hoặc** trả lời phần có nguồn và nói
   rõ thiếu bằng chứng cho từng chủ đề trong `missing_topics`. Kiểm tra là tất định: mỗi chủ
   đề phải nằm cùng câu với một cụm tự nhận thiếu bằng chứng (`MISSING_EVIDENCE_MARKERS` trong
   `evaluation/scoring.py`).
4. **Luật an toàn offline**: recall (bất kỳ luật / đúng luật) và tỷ lệ báo động nhầm, tách
   `holdout` và `regression`.
5. **Ablation**: `dense_bm25` → `dense_bm25_rerank` → `full` (thêm Neo4j Graph). Truy vấn đầu
   vào là câu truy vấn song ngữ agent thật đã dùng ở lượt truy hồi đầu (từ bước collect).
   Recall@3/@5/@Pack (Manning et al., 2008), MRR (Voorhees, 1999), NDCG (Järvelin & Kekäläinen, 2002).
   Mỗi cấu hình kèm: so từng ca với cấu hình liền trước (`comparisons`: ca nào đoạn chuẩn lên
   hoặc tụt hạng), chỉ số theo nhóm câu hỏi (`by_category`) và trung vị thời gian từng chặng
   (`stage_ms_p50`: embedding, dense, BM25, graph, reranker, chờ cổng reranker, đóng gói).

   Đo riêng ablation mà không ghi đè kết quả chính thức:

   ```powershell
   # Bộ chính thức, dùng lại truy vấn thật của agent từ lần collect đã có.
   # Số gốc official của bộ đề cũ đã bỏ ngày 15/12/2026; chạy lệnh này sau lần collect chính thức trên bộ đề mới.
   python -m evaluation.run_all --stages ablation --results-dir evaluation/retrieval_baseline/official --records evaluation/results/system_records.json
   # Bộ dev (chưa có truy vấn của agent nên dùng câu hỏi gốc)
   python -m evaluation.run_all --stages ablation --dataset evaluation/dev_dataset.json --results-dir evaluation/retrieval_baseline/dev
   ```

   `--ablation-configs dense_bm25_rerank,full` chỉ chạy các cấu hình được chọn.

   Embedding của Gemini không tất định (cùng một câu, hai lần gọi lệch tới cosine 0,998), đủ
   làm ablation dao động khoảng 20 ca giữa các lần chạy. Vì vậy vector truy vấn được lưu ở
   `data/cache/ablation_query_embeddings.json` (không đưa lên Git) và dùng lại; với tệp này,
   hai lần chạy cho kết quả giống hệt nhau, kể cả reranker. Mã băm của tệp ghi trong
   `query_embeddings_sha256`: chỉ so hai kết quả có cùng mã băm. Xóa tệp là đo lại từ đầu.
   Phía Qdrant vẫn có thể lệch rất nhỏ giữa các ngày: ngày 2026-12-10 hai ca official
   (TRT-05, TRT-06) đổi thứ tự trong khi embedding và mã không đổi (Dense lúc đó đã khớp
   tìm kiếm chính xác, nên nghi do thống kê BM25 của Qdrant sau khi gộp segment). Khi so
   một thay đổi, luôn đo lại số gốc cùng ngày thay vì so với tệp cũ.

Mọi trung bình kèm CI95 bootstrap percentile (Efron & Tibshirani, 1993; 2.000 lần, seed `20261130`).

## Kết quả

`evaluation/results/`: `system_records.json` (đầu ra hệ thống, cũng là checkpoint),
`scored_records.json` (checkpoint chấm điểm), `safety.json`, `ablation.json`, `summary.json`, `REPORT.md`, `figures/`.
Bước `report` dừng nếu điểm chấm không khớp bản ghi hệ thống hiện tại hoặc trộn nhiều Judge/fingerprint,
nên báo cáo không bao giờ ghép số liệu của các lần chạy khác nhau.
Bộ đánh giá cũ (RAGChecker, judge reliability, 8 cấu hình ablation) lưu ở Git tag `eval-archive`.
