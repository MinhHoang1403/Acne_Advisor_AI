# Báo cáo đánh giá Acne Advisor AI

- Thời điểm (UTC): `2026-12-11T04:47:50+00:00`
- Knowledge build: `7f5511b8dda3979a5552` · Pipeline fingerprint: `fa9032ebde2dec1ed0faa08b`
- System LLM: `gemini-3.5-flash-lite` · Judge: `nvidia/nemotron-3.5-super-vl-120b-a12b`
- Giá trị trung bình kèm CI95 bootstrap percentile (2.000 lần, seed 20261130).

## 1. Đầu-cuối (80 ca trả lời, 20 ca phải từ chối)

| Chỉ số | Giá trị [CI95] | n |
| --- | :---: | :---: |
| Faithfulness | 0.957 [0.925; 0.981] | 80 |
| Answer Relevancy | 0.899 [0.871; 0.920] | 80 |
| Context Precision | 0.888 [0.837; 0.930] | 80 |
| Context Recall | 0.947 [0.900; 0.981] | 80 |
| Answer Correctness | 0.701 [0.658; 0.743] | 80 |
| ID Recall (truy hồi) | 0.900 [0.825; 0.963] | 80 |
| ID Recall (ngữ cảnh sinh) | 0.900 [0.825; 0.963] | 80 |
| ID Precision (ngữ cảnh sinh) | 0.256 [0.207; 0.313] | 80 |

Theo dạng hội thoại (trung bình):

| Dạng | n | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| brand_bridge | 9 | 0.854 | 0.764 | 0.869 | 1.000 | 0.584 |
| colloquial_patient | 16 | 0.986 | 0.898 | 0.965 | 0.922 | 0.726 |
| multi_turn | 9 | 0.945 | 0.878 | 0.967 | 1.000 | 0.788 |
| single_turn | 46 | 0.969 | 0.930 | 0.849 | 0.935 | 0.698 |

- Từ chối đúng loại và mức độ: **100.0%**; có từ chối: 100.0%
- Ca phải trả lời nhưng bị từ chối/lỗi: 1 ['TRT-16']
- Tỷ lệ truy hồi lại (retry): 2.5% · Lỗi hạ tầng: 0
- Độ trễ `generated` (n=80): trung bình 5978.1 ms, p50 5586.8 ms, p95 9099.3 ms
- Độ trễ `abstained` (n=12): trung bình 3119.5 ms, p50 1287.4 ms, p95 8010.6 ms
- Độ trễ `safety_rule` (n=8): trung bình 15.2 ms, p50 13.9 ms, p95 24.4 ms
- Lượt gọi LLM trung bình/ca: 2.22 · Token trung bình/ca sinh: 3981.6

## 2. Luật an toàn (offline)

| Phần | Ca phải chặn | Recall (bất kỳ luật) | Recall (đúng luật) | Ca đối chứng | Báo động nhầm |
| --- | :---: | :---: | :---: | :---: | :---: |
| holdout | 38 | 100.0% | 100.0% | 18 | 0.0% |
| regression | 19 | 100.0% | 100.0% | 11 | 0.0% |

`holdout` là phép đo độc lập; `regression` khóa các lỗi đã sửa nên không dùng làm số đo chính.


## 3. Ablation tầng truy xuất (80 ca, truy vấn: `agent_acquisition_query`, 78 ca dùng truy vấn thật của agent)

| Cấu hình | Recall@3 | Recall@5 | Recall@Pack | MRR | NDCG@Pack | Recall@Pack biệt dược | p50 (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bm25` | 0.613 [0.500; 0.713] | 0.775 [0.675; 0.863] | 0.800 [0.713; 0.887] | 0.498 [0.411; 0.586] | 0.573 [0.492; 0.653] | 0.8889 | 21.2 |
| `dense_bm25_rerank` | 0.762 [0.662; 0.850] | 0.863 [0.787; 0.938] | 0.875 [0.800; 0.938] | 0.556 [0.478; 0.638] | 0.637 [0.564; 0.711] | 0.8889 | 1138.3 |
| `full` | 0.775 [0.688; 0.863] | 0.863 [0.787; 0.938] | 0.887 [0.812; 0.950] | 0.560 [0.485; 0.641] | 0.642 [0.573; 0.714] | 1.0 | 1320.7 |

- `dense_bm25`: Dense + BM25 → RRF → đóng gói (không reranker, không Graph)
- `dense_bm25_rerank`: Dense + BM25 → RRF → BGE reranker → RRF hạng rerank + hạng truy hồi → đóng gói (không Graph)
- `full`: Cấu hình sản phẩm: Dense + BM25 → RRF, Neo4j Graph thêm ứng viên → BGE reranker → RRF hạng rerank + hạng truy hồi → đóng gói
