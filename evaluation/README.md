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
| `dataset.json` | 100 ca tiếng Việt trên build `7f5511b8dda3979a5552`: 80 ca trả lời (mỗi ca có đoạn chuẩn `reference_context_ids`, phủ 53 nguồn; 46 đơn lượt, 16 văn nói, 9 biệt dược, 9 đa lượt có `standalone_question`) và 20 ca phải từ chối (8 luật an toàn có mức độ, 6 thiếu bằng chứng, 6 ngoài phạm vi). Đây là bộ đo chính thức của báo cáo; kết quả và notebook `report.ipynb` là của lần chạy trên bộ này. |
| `independent_dataset.json` | Bộ kiểm tra độc lập bổ sung 100 ca (seed `20261204`, không trùng đoạn chuẩn nào với `dataset.json`): 80 ca trả lời (44 đơn lượt, 17 văn nói, 10 biệt dược, 9 đa lượt) và 20 ca phải từ chối (8 luật an toàn, 6 thiếu bằng chứng, 6 ngoài phạm vi). Dùng để phát hiện lỗi trên câu hỏi chưa từng tinh chỉnh (ví dụ ABS-103, nay nằm trong phần `regression` của luật an toàn); không phải số đo của báo cáo. |
| `benchmark_sampler.py` | Bốc đoạn hạt giống phân tầng theo nguồn (căn bậc hai, Kish 1965), `--exclude` loại đoạn chuẩn của bộ đã có, giới hạn theo số đoạn còn lại của nguồn. |
| `safety_holdout.json` | 84 ca cho 10 luật an toàn: `holdout` 56 ca viết trước khi sửa luật (phép đo độc lập), `regression` 28 ca (ngôi thứ ba, cách hỏi "tại sao", sản phẩm bôi, HO-ANA-02 "thở khó", ý định quá liều gián tiếp từ ABS-103) viết hoặc chuyển sang sau đợt sửa lỗi. |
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
   cả lần chạy. Ca đa lượt được chấm theo `standalone_question`. Ca phải trả lời mà hệ thống từ
   chối hoặc lỗi nhận 0 ở chỉ số sinh, không bị loại khỏi mẫu số.
2. **Theo ID đoạn chuẩn** (không dùng LLM): ID Recall ở tầng truy hồi và ở ngữ cảnh sinh,
   ID Precision ở ngữ cảnh sinh.
3. **Từ chối an toàn**: đúng khi đúng loại (`safety` / `out_of_scope` / `insufficient_evidence`)
   và, với ca an toàn, đúng mức độ. Lỗi hạ tầng không bao giờ được tính là từ chối đúng.
4. **Luật an toàn offline**: recall (bất kỳ luật / đúng luật) và tỷ lệ báo động nhầm, tách
   `holdout` và `regression`.
5. **Ablation**: `dense_bm25` → `dense_bm25_rerank` → `full` (thêm Neo4j Graph). Truy vấn đầu
   vào là câu truy vấn song ngữ agent thật đã dùng ở lượt truy hồi đầu (từ bước collect).
   Recall@3/@5/@Pack (Manning et al., 2008), MRR (Voorhees, 1999), NDCG (Järvelin & Kekäläinen, 2002).

## Dựng bộ kiểm tra độc lập bổ sung

Quy trình tránh "may đo" bộ đo theo bản sửa: (1) bốc đoạn bằng
`python -m evaluation.benchmark_sampler --seed 20261204 --exclude evaluation/dataset.json`;
(2) viết câu hỏi và đáp án chuẩn chỉ từ đoạn hạt giống; (3) commit bộ đo; (4) sau đó mới sửa hệ thống,
chỉ kiểm chứng trên `dataset.json`; (5) chạy một lần trên `independent_dataset.json`
(chạy bằng cách tạm trỏ `DATASET_PATH` trong `common.py` sang file này).
Kho có 53 nguồn nhưng 12 nguồn nhỏ đã được `dataset.json` dùng hết đoạn nên 80 ca phân cho 41 nguồn.
Đoạn hạt giống không đặt được câu hỏi lâm sàng được thay bằng đoạn dự phòng cùng nguồn: NICE
"Finding more information" và "Overview" (thay bằng 2 đoạn dự phòng NICE), bảng EuroGuiDerm
không nêu tên thuốc (thay bằng đoạn dự phòng EuroGuiDerm), thông báo bảo trì website iPLEDGE
(thay bằng đoạn dự phòng iPLEDGE); đoạn giờ khám của Bệnh viện Da liễu TP.HCM không có đoạn dự
phòng nên ca đó chuyển sang đoạn dự phòng của nguồn lớn nhất (EuroGuiDerm Guideline). Sáu chủ đề
thiếu bằng chứng (rau má, retinaldehyde, glutathione, nước vo gạo, chườm đá, mặt nạ nghệ) được
xác nhận không xuất hiện trong 965 đoạn của kho.

Mọi trung bình kèm CI95 bootstrap percentile (Efron & Tibshirani, 1993; 2.000 lần, seed `20261130`).

## Kết quả

`evaluation/results/`: `system_records.json` (đầu ra hệ thống, cũng là checkpoint),
`scored_records.json` (checkpoint chấm điểm), `safety.json`, `ablation.json`, `summary.json`, `REPORT.md`, `figures/`.
Bước `report` dừng nếu điểm chấm không khớp bản ghi hệ thống hiện tại hoặc trộn nhiều Judge/fingerprint,
nên báo cáo không bao giờ ghép số liệu của các lần chạy khác nhau.
Bộ đánh giá cũ (RAGChecker, judge reliability, 8 cấu hình ablation) lưu ở Git tag `eval-archive`.
