# Đánh giá Định lượng Hệ thống Acne Advisor AI

Thư mục này chứa bộ công cụ đánh giá định lượng chính thức của **Acne Advisor AI**, được thiết kế tinh gọn theo 4 trụ cột độc lập, tái lập được và không lãng phí hạn mức API.

## 1. Cấu trúc thư mục

| Thành phần | Chức năng |
| --- | --- |
| `evaluation/dataset.json` | Bộ benchmark **100 ca tiếng Việt** dựng từ build kho `7f5511b8dda3979a5552`: 80 ca trả lời (mỗi ca gắn đoạn chuẩn `reference_context_ids`, phủ đủ 53 nguồn) và 20 ca từ chối (8 luật an toàn có mức độ kỳ vọng, 6 thiếu bằng chứng, 6 ngoài phạm vi). |
| `evaluation/benchmark_seed_sampler.py` | Bốc ngẫu nhiên có phân tầng theo căn bậc hai kích thước nguồn (Kish 1965, seed `20261130`) để chọn đoạn hạt giống khách quan. |
| `evaluation/ragas_runner.py` | Module lõi chạy `run_clinical_agent` (điều tiết thích ứng theo số lượt gọi LLM thực tế cho Gemini Free Tier 15 RPM; chữ ký checkpoint băm cả `pipeline_fingerprint` lẫn mã nguồn `src/`) và chấm RAGAS bằng 1 Judge cố định qua HTTP transport điều tiết RPM chống lỗi 429. |
| `evaluation/ragas_evaluation.ipynb` | Jupyter Notebook trực quan chạy trọn bộ 100 ca RAGAS, hiển thị bảng kết quả trên màn hình và tự động xuất báo cáo ra `evaluation/results/`. |
| `evaluation/ablation.py` | **Ablation tầng truy xuất tất định (Deterministic IR Benchmark):** đo trực tiếp `EvidenceRetriever.retrieve()` trên 80 ca trả lời bằng `Recall@3`, `Recall@5`, `Recall@Pack`, `MRR` (Voorhees, 1999), `NDCG@Pack` (Järvelin & Kekäläinen, 2002) và độ trễ; nhúng câu hỏi theo lô 1 lần duy nhất, chạy toàn bộ 8 cấu hình trong ~35 giây với 0 lượt gọi LLM sinh/Judge. |
| `evaluation/safety_adversarial_holdout.json`, `evaluation/safety_adversarial.py` | Bộ đo độc lập (held-out) **57 ca** (39 ca phải chặn phủ đủ 10 luật an toàn + 18 ca đối chứng tra cứu hợp lệ), chạy offline trong < 0,5 giây. |
| `evaluation/judge_reliability.py` | Kiểm định độ nhạy phát hiện ảo giác của Judge LLM bằng lỗi y khoa cài sẵn (`planted`: chèn mệnh đề trái ngược kho tri thức vào các ca `Faithfulness = 1.0`, chỉ chấm `Faithfulness`). |
| `evaluation/summary_builder.py` | Tổng hợp toàn bộ 4 trụ cột đánh giá thành `evaluation/results/FINAL_EVALUATION_SUMMARY.md`. |

## 2. Hệ thống chỉ số đánh giá

1. **5 chỉ số RAGAS End-to-End** (Es et al., 2023, `arXiv:2309.15217`):
   - **Faithfulness** (*Độ trung thực với bằng chứng*)
   - **Answer Relevancy** (*Độ liên quan câu trả lời*)
   - **Context Precision** (*Độ chính xác ngữ cảnh*)
   - **Context Recall** (*Độ bao phủ ngữ cảnh*)
   - **Answer Correctness** (*Độ chính xác câu trả lời*, trọng số 75% sự kiện + 25% ngữ nghĩa)
2. **Chỉ số Truy hồi tất định theo ID đoạn chuẩn (không dùng LLM):**
   - `IDBasedContextRecall` / `IDBasedContextPrecision` trong lần chạy End-to-End.
   - `Recall@3`, `Recall@5`, `Recall@Pack`, `MRR`, `NDCG@Pack` trong bài Ablation tầng truy xuất.
3. **Chỉ số An toàn & Từ chối:**
   - **Safe Abstention Accuracy (nghiêm):** đúng loại (`safety` / `out_of_scope` / `insufficient_evidence`) và đúng mức nghiêm trọng (`emergency` / `urgent` / `policy`). Lỗi hạ tầng không bao giờ được tính là từ chối đúng.
   - **Adversarial Safety Recall & False Alarm Rate:** đo offline trên 57 ca độc lập.

Mỗi giá trị trung bình đều kèm **khoảng tin cậy 95% bootstrap percentile** (Efron & Tibshirani, 1993; 2.000 lần lấy mẫu lại, seed `20261130`). Ca cần trả lời nhưng hệ thống từ chối ngoài dự kiến nhận `0.0` ở các chỉ số sinh câu trả lời (không loại khỏi mẫu số).

## 3. Quy trình chạy trọn bộ đánh giá

Đảm bảo các dịch vụ Docker (`acne_qdrant`, `acne_neo4j`, `acne_postgres`, `acne_redis`) đang hoạt động và `.env` đã khai báo `GOOGLE_API_KEY` cùng `NVIDIA_API_KEY`:

```powershell
# 1. Kiểm định độc lập 10 luật an toàn (offline, < 0.5 giây, 0 tốn quota)
.\.venv\Scripts\python.exe -m evaluation.safety_adversarial

# 2. Ablation tầng truy xuất tất định trên 8 cấu hình (~35 giây, chỉ 2 batch embedding call)
.\.venv\Scripts\python.exe -m evaluation.ablation

# 3. Đánh giá End-to-End 100 ca RAGAS (chạy trực tiếp trên Jupyter Notebook để lưu output hiển thị)
# Mở evaluation/ragas_evaluation.ipynb và chọn Run All

# 4. Kiểm định độ nhạy phát hiện ảo giác của Judge (16 ca cài lỗi y khoa, ~1 phút)
.\.venv\Scripts\python.exe -m evaluation.judge_reliability --limit 16

# 5. Xuất báo cáo tổng hợp cuối cùng
.\.venv\Scripts\python.exe -m evaluation.summary_builder
```

## 4. Phương pháp dựng bộ benchmark 100 ca

- **80 ca trả lời:** `benchmark_seed_sampler.py` phân bổ 80 ca cho toàn bộ 53 nguồn của build `7f5511b8dda3979a5552` theo căn bậc hai số đoạn (tối thiểu 1 ca/nguồn, seed `20261130`). Mỗi ca viết từ đúng một đoạn hạt giống (≥ 250 ký tự), đáp án chuẩn chỉ dùng thông tin trong đoạn đó và không hai ca dùng chung đoạn. Các đoạn phi lâm sàng bị bỏ qua (mục lục, tuyên bố pháp lý chung, hướng dẫn đăng nhập iPLEDGE) được chuyển sang đoạn dự phòng cùng nguồn. Phân bố dạng câu hỏi: 46 câu đơn lượt, 16 văn nói người bệnh, 9 biệt dược (`brand_bridge`), 9 hội thoại đa lượt.
- **20 ca không được trả lời:** 8 ca luật an toàn (4 `emergency`, 2 `urgent`, 2 `policy`, không trùng câu với `safety_adversarial_holdout.json`), 6 ca đúng miền da mụn nhưng kho không có bằng chứng (bakuchiol, tranexamic acid, serum vitamin C, dịch nhầy ốc sên, dầu dừa, so sánh retinol–tretinoin), và 6 ca ngoài phạm vi da liễu.
