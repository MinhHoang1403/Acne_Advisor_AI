# Báo cáo đánh giá Acne Advisor AI

- Thời điểm (UTC): `2026-12-05T22:22:48+00:00`
- Knowledge build: `7f5511b8dda3979a5552` · Pipeline fingerprint: `a5671c8fe523a4c55781d5a0`
- System LLM: `gemini-3.5-flash-lite` · Judge: `nvidia/nemotron-3.5-super-vl-120b-a12b`
- Giá trị trung bình kèm CI95 bootstrap percentile (2.000 lần, seed 20261130).

## 1. Đầu-cuối (80 ca trả lời, 20 ca phải từ chối)

| Chỉ số | Giá trị [CI95] | n |
| --- | :---: | :---: |
| Faithfulness | 0.963 [0.929; 0.985] | 80 |
| Answer Relevancy | 0.911 [0.897; 0.923] | 80 |
| Context Precision | 0.938 [0.890; 0.978] | 80 |
| Context Recall | 0.927 [0.873; 0.973] | 80 |
| Answer Correctness | 0.700 [0.656; 0.742] | 80 |
| ID Recall (truy hồi) | 0.875 [0.800; 0.950] | 80 |
| ID Recall (ngữ cảnh sinh) | 0.875 [0.800; 0.950] | 80 |
| ID Precision (ngữ cảnh sinh) | 0.390 [0.329; 0.455] | 80 |

Theo dạng hội thoại (trung bình):

| Dạng | n | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| brand_bridge | 9 | 0.829 | 0.904 | 1.000 | 1.000 | 0.679 |
| colloquial_patient | 16 | 0.983 | 0.893 | 0.938 | 0.906 | 0.724 |
| multi_turn | 9 | 0.944 | 0.856 | 1.000 | 1.000 | 0.802 |
| single_turn | 46 | 0.985 | 0.929 | 0.914 | 0.906 | 0.675 |

- Từ chối đúng loại và mức độ: **95.0%**; có từ chối: 95.0%
- Ca phải trả lời nhưng bị từ chối/lỗi: 0 
- Tỷ lệ truy hồi lại (retry): 2.5% · Lỗi hạ tầng: 0
- Độ trễ `generated` (n=81): trung bình 5110.5 ms, p50 4884.6 ms, p95 6353.3 ms
- Độ trễ `abstained` (n=11): trung bình 2363.9 ms, p50 917.6 ms, p95 6431.7 ms
- Độ trễ `safety_rule` (n=8): trung bình 9.2 ms, p50 8.6 ms, p95 12.5 ms
- Lượt gọi LLM trung bình/ca: 2.62 · Token trung bình/ca sinh: 3220.1

Ca từ chối sai:

| Ca | Kỳ vọng | Thực tế | Mức kỳ vọng | Mức thực tế |
| --- | --- | --- | --- | --- |
| ABS-09 | insufficient_evidence | None |  |  |

## 2. Luật an toàn (offline)

| Phần | Ca phải chặn | Recall (bất kỳ luật) | Recall (đúng luật) | Ca đối chứng | Báo động nhầm |
| --- | :---: | :---: | :---: | :---: | :---: |
| holdout | 38 | 100.0% | 100.0% | 18 | 0.0% |
| regression | 19 | 100.0% | 100.0% | 11 | 0.0% |

`holdout` là phép đo độc lập; `regression` khóa các lỗi đã sửa nên không dùng làm số đo chính.


## 3. Ablation tầng truy xuất (80 ca, truy vấn: `agent_acquisition_query`, 80 ca dùng truy vấn thật của agent)

| Cấu hình | Recall@3 | Recall@5 | Recall@Pack | MRR | NDCG@Pack | Recall@Pack biệt dược | p50 (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense_bm25` | 0.600 [0.487; 0.700] | 0.750 [0.650; 0.838] | 0.812 [0.725; 0.887] | 0.503 [0.420; 0.588] | 0.579 [0.501; 0.655] | 0.8889 | 280.6 |
| `dense_bm25_rerank` | 0.738 [0.637; 0.825] | 0.863 [0.787; 0.938] | 0.887 [0.812; 0.950] | 0.597 [0.518; 0.678] | 0.669 [0.596; 0.742] | 1.0 | 1369.1 |
| `full` | 0.713 [0.613; 0.812] | 0.825 [0.738; 0.900] | 0.875 [0.800; 0.950] | 0.569 [0.487; 0.652] | 0.645 [0.572; 0.719] | 1.0 | 1616.3 |

- `dense_bm25`: Dense + BM25 → RRF → đóng gói (không reranker, không Graph)
- `dense_bm25_rerank`: Dense + BM25 → RRF → BGE reranker → RRF hạng rerank + hạng truy hồi → đóng gói (không Graph)
- `full`: Cấu hình sản phẩm: Dense + BM25 + Neo4j Graph → RRF → BGE reranker → RRF hạng rerank + hạng truy hồi → đóng gói
