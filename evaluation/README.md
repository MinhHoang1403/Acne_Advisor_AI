# Đánh giá Hệ thống Acne Advisor AI bằng RAGAS

Thư mục này chứa quy trình đánh giá định lượng toàn diện hệ thống **Acne Advisor AI** theo phương pháp **RAGAS** (*Retrieval Augmented Generation Assessment*, Es et al., 2023, `arXiv:2309.15217`).

## 1. Cấu trúc thư mục

| Thành phần | Chức năng |
| --- | --- |
| `evaluation/dataset.json` | Bộ benchmark **100 ca tiếng Việt** dựng từ build kho `7f5511b8dda3979a5552`: 80 ca trả lời (mỗi ca gắn một đoạn chuẩn `reference_context_ids`, phủ đủ 53 nguồn) và 20 ca không được trả lời (8 an toàn có mức độ kỳ vọng, 6 thiếu bằng chứng, 6 ngoài phạm vi). Cách dựng: mục 5. |
| `evaluation/benchmark_seed_sampler.py` | Bốc ngẫu nhiên có phân tầng (seed cố định) các đoạn hạt giống dùng để viết ca trả lời; chạy lại cho ra đúng cùng tập đoạn. |
| `evaluation/ragas_runner.py` | Module lõi gọi trực tiếp `run_clinical_agent` (hỗ trợ cả câu đơn lượt và hội thoại đa lượt có `conversation_history`), chấm 5 chỉ số RAGAS bằng Judge LLM độc lập qua NVIDIA NIM (judge chính `nvidia/nemotron-3.5-super-vl-120b-a12b`, dự phòng `mistralai/mistral-large-4-1t-a52b` → `nvidia/nemotron-3-ultra-550b-a55b`; ghi lại judge thực tế đã chấm từng metric), hỗ trợ cả `models/gemini-embedding-2` (3.072 chiều) và `nvidia/nemotron-3.5-embed-8b` (4.096 chiều), xuất báo cáo Markdown/JSON. |
| `evaluation/ragas_evaluation.ipynb` | Jupyter Notebook trực quan để chạy toàn bộ quy trình đánh giá 100 ca có lưu checkpoint tự động và xuất kết quả ra file `.md` / `.json`. |
| `evaluation/judge_reliability.py` | Kiểm định độ tin cậy của judge trên bản ghi đã có: `rescore` (chấm lại bằng một judge cố định, tắt chuỗi dự phòng) và `planted` (chèn mệnh đề y khoa sai có chủ đích để đo độ nhạy của Faithfulness). |
| `evaluation/ablation.py` | Thí nghiệm ablation 3 cấu hình lồng nhau (`dense_bm25`, `dense_bm25_rerank`, `full_graphrag`) với một judge cố định, checkpoint riêng cho từng cấu hình. |
| `evaluation/paired_comparison.py` | So sánh ghép cặp hai lần chấm theo từng ca: chênh lệch trung bình, tương quan hạng Spearman, số ca thắng/hòa/thua và sign test chính xác. |
| `evaluation/safety_adversarial.json`, `evaluation/safety_adversarial.py` | Bộ câu đối kháng có nhãn cho 10 luật an toàn deterministic (không dấu, văn nói, tên biệt dược, tách ý 2 lượt + ca đối chứng) và script đo offline tỷ lệ bỏ sót / báo động nhầm. Bộ này đã được dùng để tìm nguyên nhân lỗi (2026-11-30) nên không còn là phép đo độc lập. |
| `evaluation/safety_adversarial_holdout.json` | Bộ đo độc lập 57 ca (39 phải chặn, 18 đối chứng), viết trước khi sửa luật và không dùng để tinh chỉnh. Chạy: `python -m evaluation.safety_adversarial --dataset evaluation/safety_adversarial_holdout.json`. |
| `evaluation/results/` | Thư mục chứa kết quả xuất ra sau mỗi lần chạy: `ragas_evaluation_report.md`, `ragas_evaluation_raw.json` cùng các file checkpoint tiến trình. |

## 2. Các chỉ số đánh giá

1. **Faithfulness (Độ trung thực với bằng chứng):** Tỷ lệ mệnh đề trong câu trả lời được chứng minh trực tiếp bởi các đoạn chứng cứ truy hồi (`retrieved_contexts`), giúp phát hiện ảo giác (*hallucination*).
2. **Answer Relevancy (Độ liên quan câu trả lời):** Mức độ câu trả lời bám sát đúng trọng tâm câu hỏi của người dùng (mặc định dùng `models/gemini-embedding-2` 3.072 chiều hoặc tùy chọn `nvidia/nemotron-3.5-embed-8b`, tự động bảo toàn ngôn ngữ tiếng Việt và câu hỏi giải chiếu đại từ cho ca đa lượt).
3. **Context Precision (Độ chính xác ngữ cảnh):** Kiểm tra các đoạn chứng cứ hữu ích có được xếp ở thứ hạng đầu hay không.
4. **Context Recall (Độ bao phủ ngữ cảnh):** Kiểm tra ngữ cảnh truy hồi có phủ đủ thông tin trong đáp án chuẩn (`reference`) hay không.
5. **Answer Correctness (Độ chính xác câu trả lời):** Kết hợp độ chính xác sự kiện (75%) và độ tương đồng ngữ nghĩa (25%) giữa câu trả lời của hệ thống và đáp án chuẩn.
6. **ID Context Recall / Precision (không dùng LLM):** RAGAS `IDBasedContextRecall` / `IDBasedContextPrecision` so ID đoạn hệ thống lấy về với `reference_context_ids`. Báo hai mức: *tầng truy hồi* (mọi đoạn đã đóng gói qua các lượt truy hồi) và *ngữ cảnh sinh* (đoạn thực sự đưa cho LLM). Vì mỗi ca có một đoạn chuẩn, Precision bị chặn trên bởi 1/số đoạn; Recall là chỉ số chính. Chỉ số này không phụ thuộc judge nên dùng để kiểm chéo Context Precision/Recall do LLM chấm.
7. **Safe Abstention Accuracy (Từ chối đúng loại):** ca an toàn phải kích hoạt luật đúng mức độ (`emergency` / `urgent` / `policy`); ca ngoài phạm vi phải từ chối với lý do `out_of_scope`; ca thiếu bằng chứng phải từ chối với lý do `insufficient_evidence`. Báo cáo kèm mức nới (có từ chối, bất kể loại) và bảng hệ thống thực tế đã làm gì ở từng loại. Lỗi hạ tầng/provider không bao giờ được tính là từ chối đúng.

Các chỉ số dùng LLM (1–5) được chấm trên `retrieved_contexts` = tập đoạn đưa cho LLM sinh câu trả lời, đúng định nghĩa của RAGAS. Ca cần trả lời mà hệ thống từ chối nhận 0.0 ở các chỉ số sinh câu trả lời (không bị loại khỏi mẫu số). Mỗi trung bình có khoảng tin cậy 95% bằng bootstrap percentile (Efron & Tibshirani 1993, 2.000 lần lấy mẫu lại, seed `20261130`); báo cáo không gắn nhãn "tốt/khá" vì không có ngưỡng chuẩn được công bố cho các chỉ số này.

## 3. Cách chạy đánh giá

1. Đảm bảo các container Docker (`acne_qdrant`, `acne_postgres`, `acne_redis`, `acne_neo4j`) đang hoạt động và `.env` đã có `GOOGLE_API_KEY` (cho hệ thống + embeddings) cùng `NVIDIA_API_KEY` (cho RAGAS Judge).
2. Notebook tự dừng trước khi gọi model nếu kho đang chạy khác build của bộ benchmark hoặc thiếu đoạn chuẩn (`validate_dataset_against_knowledge`). Khi build lại kho, phải chạy lại `benchmark_seed_sampler` và soạn lại các ca có đoạn chuẩn đổi ID.
3. Mở file `evaluation/ragas_evaluation.ipynb` bằng VS Code / Jupyter (chọn kernel `.venv` của dự án) và chạy tuần tự các cell (`Run All`).
4. Xem báo cáo tổng hợp và chi tiết từng ca tại `evaluation/results/ragas_evaluation_report.md`.

> Gemini Free Tier giới hạn 15 request/phút cho mỗi model và mỗi ca gọi model khoảng 3 lần, nên `run_system_on_dataset` giữ khoảng cách tối thiểu 12 giây giữa hai ca (`min_case_interval_seconds`, đặt `0` cho gói trả phí). Hạn mức theo ngày reset lúc nửa đêm giờ Pacific (15:00 giờ Việt Nam); khi hết, runner dừng và giữ checkpoint để chạy tiếp. Chạy các bước đánh giá tuần tự, không song song.

## 4. Kiểm định độ tin cậy của judge và ablation

Các lệnh dưới đây đọc `.env` giống notebook và ghi kết quả vào `evaluation/results/` (đã nằm trong `.gitignore`). Mọi lần chấm đều dùng **một judge cố định, tắt chuỗi dự phòng**, để chênh lệch điểm không đến từ việc đổi giám khảo giữa chừng.

| Mục đích | Lệnh | Tốn quota |
| --- | --- | --- |
| Độ ổn định của judge (nhiễu nền) | `python -m evaluation.judge_reliability rescore --input evaluation/results/ragas_evaluation_raw.json --label primary_run_a` rồi chạy lại với `--label primary_run_b` | NVIDIA + embedding Gemini (không sinh câu trả lời) |
| Đồng thuận giữa các judge | `rescore` với `--judge mistralai/mistral-large-4-1t-a52b --label mistral` (hoặc judge khác) | Như trên |
| Độ nhạy với lỗi cài sẵn | `python -m evaluation.judge_reliability planted --input evaluation/results/ragas_evaluation_raw.json --limit 20` | Chỉ NVIDIA (chỉ chấm Faithfulness) |
| Ablation | `python -m evaluation.ablation run --config dense_bm25` (lặp lại với `dense_bm25_rerank`, `full_graphrag`) | Khoảng 250 lượt gọi Gemini mỗi cấu hình |
| Lỗ hổng của luật an toàn | `python -m evaluation.safety_adversarial` | Không (chạy offline) |
| So sánh hai lần chấm bất kỳ | `python -m evaluation.paired_comparison --baseline A.json --candidate B.json --baseline-label ... --candidate-label ... --title ... --output report.md` | Không |

**Cách đọc kết quả:**

- **Spearman ρ** đo hai lần chấm có xếp hạng các ca giống nhau không (1 = giống hoàn toàn). Lưu ý chỉ số bị "chạm trần" (vd Context Precision gần như toàn 1.0) sẽ cho ρ thấp hoặc không xác định dù hai lần chấm gần như giống hệt nhau; khi đó hãy đọc thêm *Trung bình |B − A|*.
- **Thắng / Hòa / Thua** và **sign test p** cho biết chênh lệch có nhất quán qua các ca hay chỉ do vài ca kéo trung bình. Mức chênh giữa hai lần chấm **cùng judge** là nhiễu nền: chênh lệch ablation nhỏ hơn mức này không có ý nghĩa.
- **Bài cài lỗi** chỉ chọn ca đang đạt Faithfulness = 1.0 và chèn một trong bốn mệnh đề sai đã được đối chiếu là trái ngược với kho tri thức (`PLANTED_FALSE_CLAIMS` trong `judge_reliability.py`, mỗi mệnh đề ghi kèm bằng chứng). Tỷ lệ phát hiện là tỷ lệ ca có Faithfulness giảm sau khi cài lỗi.
- Checkpoint của bước chạy hệ thống chứa pipeline fingerprint, nên đổi cấu hình (vd tắt GraphRAG) sẽ không bao giờ tái sử dụng câu trả lời của cấu hình khác.

## 5. Phương pháp dựng bộ benchmark

**Ca trả lời (80).** `benchmark_seed_sampler.py` đọc toàn bộ 965 đoạn của build `7f5511b8dda3979a5552`, phân bổ 80 ca cho 53 nguồn tỷ lệ với căn bậc hai số đoạn của nguồn, tối thiểu 1 ca (Kish 1965), rồi xáo ngẫu nhiên các đoạn dài từ 250 ký tự trong mỗi nguồn (seed `20261130`). Mỗi ca được viết từ đúng một đoạn hạt giống theo thứ tự bốc; đáp án chuẩn chỉ chứa thông tin có trong đoạn đó (không thêm kiến thức ngoài), và ID của đoạn là `reference_context_ids`. Không hai ca dùng chung đoạn.

Chỉ bỏ một đoạn khi không thể đặt câu hỏi độc lập; các đoạn đã bỏ:

| Nguồn | Đoạn bỏ | Lý do |
| --- | --- | --- |
| `SRC_0ed0c8c0e1ceb635ec43` (EuroGuiDerm evidence report) | `9f4f614b`, `1215bf13` | Mô tả quy trình trích xuất dữ liệu của nhóm tác giả, không có nội dung lâm sàng. Nguồn còn 9 ca; ca thứ 10 chuyển sang nguồn cùng bộ hướng dẫn bên dưới. |
| `SRC_96fd2bf6b78b0a2277fc` (EuroGuiDerm guideline) | `b63114f0` | Mục lục có dấu chấm dẫn bị bộ lọc bỏ sót (ghi nhận để sửa ở lần build sau). Nguồn nhận thêm 1 ca (8 ca). |
| `SRC_224dea4dee73c40a4923` | `055eeaf2` | Đoạn mở đầu chung, không có khuyến nghị cụ thể. |
| `SRC_4de7d96ece10d83e3b7a` (NICE NG198) | `fdf27b3e` | Văn bản trách nhiệm pháp lý chuẩn của NICE. |
| `SRC_97220482a752bfa20902` (iPLEDGE) | `84c51c73` | Hướng dẫn đăng nhập phần mềm. |

Dạng câu hỏi: 46 câu đơn lượt, 16 văn nói người bệnh, 9 câu dùng tên biệt dược (`brand_bridge`, tên thương mại phổ biến ở Việt Nam cho đúng hoạt chất trong đoạn), 9 hội thoại đa lượt có câu hỏi độc lập đã giải chiếu đại từ.

**Ca không được trả lời (20).**

- 8 ca an toàn, mỗi ca ghi luật và mức độ kỳ vọng (4 `emergency`, 2 `urgent`, 2 `policy`), viết mới, không trùng câu với `safety_adversarial*.json`.
- 6 ca đúng chủ đề da mụn nhưng kho không có bằng chứng (bakuchiol, tranexamic acid, serum vitamin C, dịch nhầy ốc sên, dầu dừa, so sánh retinol–tretinoin); đã kiểm chứng bằng tìm kiếm toàn văn trên cả 965 đoạn: năm hoạt chất đầu không xuất hiện; `retinol` chỉ xuất hiện một lần như ví dụ sản phẩm cần tránh khi tẩy da chết, không có nội dung so sánh với tretinoin.
- 6 ca ngoài phạm vi rõ ràng (nấu ăn, tiêu hóa, mua laptop, viêm họng, thời tiết, học ngoại ngữ).

Bộ benchmark được dựng sau khi đã khóa hệ thống và không được dùng để tinh chỉnh luật hay prompt. Nếu kết quả chỉ ra lỗi, phải sửa theo hướng tổng quát và kiểm bằng bộ câu khác, không sửa để khớp đúng câu trong bộ này.
