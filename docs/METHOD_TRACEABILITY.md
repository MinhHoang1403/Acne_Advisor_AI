# Method Traceability

Tài liệu này nối từng phương pháp với code owner, nguồn hỗ trợ, phần thích nghi
của Acne Advisor AI và giới hạn diễn giải. Một implementation có test không đồng
nghĩa phương pháp đã tối ưu hoặc được xác nhận hiệu quả lâm sàng.

## Phân loại

- `IMPLEMENTED_RESEARCH_METHOD`: phương pháp nghiên cứu có mặt trong code.
- `OFFICIAL_PROVIDER_CONTRACT`: hành vi do tài liệu chính thức của provider mô tả.
- `RELATED_LITERATURE`: nghiên cứu liên quan nhưng không được tuyên bố là đã tái hiện.
- `ENGINEERING_POLICY`: quyết định hữu hạn của project.
- `EMPIRICAL_PROJECT_DECISION`: quyết định từ đo lường nội bộ, chỉ có phạm vi project.
- `CLINICAL_SAFETY_SOURCE`: nguồn hỗ trợ một safety action hẹp.

## Phương pháp đang hoạt động

| Phương pháp | Code owner | Nguồn | Phân loại | Thích nghi và giới hạn |
| --- | --- | --- | --- | --- |
| Dense retrieval | `src/database/vector_store.py`, `src/retrieval/service.py` | `karpukhin_dpr_2020`, `qdrant_cosine_search_2026` | `IMPLEMENTED_RESEARCH_METHOD` + `OFFICIAL_PROVIDER_CONTRACT` | Gemini Embedding 2 và Qdrant thay DPR encoder/index; không chứng minh chất lượng tiếng Việt hoặc y khoa. |
| Gemini Embedding 2 | `src/integrations/google_genai.py`, `src/ingestion/embedding.py` | `google_gemini_embedding2_2026` | `OFFICIAL_PROVIDER_CONTRACT` | 3072 chiều, cosine, không dùng `task_type`; document là `title: {title} \| text: {content}`, query là `task: question answering \| query: {content}`. Provider docs không chứng minh format này tối ưu. |
| Native BM25 | `src/ingestion/bm25.py`, `src/database/vector_store.py` | `robertson_zaragoza_bm25_2009`, `qdrant_bm25_2026` | `IMPLEMENTED_RESEARCH_METHOD` + `OFFICIAL_PROVIDER_CONTRACT` | Qdrant thực thi; tokenizer `word`, lowercase, ASCII folding, language `none`, IDF collection-side. `k1=1.2`, `b=0.75`, `avg_len=256` không được tuyên bố tối ưu. |
| Reciprocal Rank Fusion | `src/retrieval/rrf.py` | `cormack_clarke_buettcher_rrf_2009` | `IMPLEMENTED_RESEARCH_METHOD` + `ENGINEERING_POLICY` | `k=60`; Dense `1.0`, BM25 `1.0`, Graph `0.85`. Paper dùng các kênh không trọng số; trọng số `0.85` của kênh Graph chưa có nguồn và đang được đo bằng ablation `full_equal_rrf_weights`. |
| Neo4j Graph channel | `src/retrieval/graph_retriever.py`, `src/knowledge/lexical_graph.py` | chưa có nguồn cho trọng số | `ENGINEERING_POLICY` | Kênh fail-open thứ 3; trọng số Cypher `1.10/0.88/0.72/0.65` và thưởng giao thoa `0.85(n-1)/0.35/0.55` chưa được kiểm chứng riêng; cả kênh được đo bằng ablation `dense_bm25_rerank` so với `full_graphrag`. |
| Bước sau rerank | `src/retrieval/service.py` | chưa có nguồn | `ENGINEERING_POLICY` | Mở rộng bảng `NEXT_CHUNK`, sắp xếp theo độ phủ điểm neo, lọc đuôi theo điểm rerank (`0.18/0.22`). Mỗi bước có một cấu hình ablation bỏ-từng-bước; quyết định giữ hay gỡ theo số đo. |
| Local cross-encoder | `src/retrieval/reranker.py`, `src/retrieval/service.py` | `bge_reranker_v2_m3_model_card`, `sentence_transformers_cross_encoder_api_2026` | `OFFICIAL_PROVIDER_CONTRACT` + `ENGINEERING_POLICY` + `EMPIRICAL_PROJECT_DECISION` | API chính thức hỗ trợ `device`, `local_files_only` và `model_kwargs.torch_dtype`. Project dùng BF16 chỉ trên CUDA có hỗ trợ, full candidate union (benchmark đo ở batch 4; cấu hình hiện tại dùng batch 16, chưa đo lại) và fallback FP32 có telemetry trung thực. Model card/API không chứng minh chất lượng BF16 cho miền mụn. |
| Whole-chunk packing | `src/retrieval/context_packer.py` | `lost_in_the_middle_2024` chỉ là related context | `EMPIRICAL_PROJECT_DECISION` | Giữ nguyên chunk và provenance, tối đa 9 item; nghiên cứu packing chọn 7000 ký tự nhưng runtime hiện dùng 10000 ký tự chưa có số đo (ablation `full_context_7000`). Không tuyên bố semantic sufficiency hoặc optimality. |
| Bounded Agent actions | `src/agent/action_decision.py`, `src/agent/nodes/workflow.py` | `yao_react_2023`, `jiang_active_rag_2023`, `jeong_adaptive_rag_2024` | `ENGINEERING_POLICY` | Bốn action `retrieve/retry/generate/abstain`, tối đa hai lần retrieval. Project không tái hiện prompt, classifier hoặc strategy set của các paper. |
| Purposeful evidence retry | `src/agent/action_decision.py`, `src/agent/nodes/workflow.py`, `src/retrieval/service.py` | `rewrite_retrieve_read_2023`, `conqrr_2022`, `itercqr_2024` là related literature; project empirical result `b6e1fd6` | `ENGINEERING_POLICY` | Một retry khi có evidence gap cụ thể; dùng targeted retry query cho acquisition và rerank trên full retained+acquired union, rồi dedupe/repack bounded. Fixed-input study cải thiện packed reviewed evidence từ 0/6 lên 1/6 mà không giảm per-case reviewed metric; không có dedicated query rewriter. |
| Structure-aware chunking | `src/ingestion/chunking.py`, `src/ingestion/parser.py` | `wang_segmentation_2025` | `RELATED_LITERATURE` + `ENGINEERING_POLICY` | Block, list lead-in và table row; cap 2400 Unicode chars, overlap 0. Không triển khai PIC và không tuyên bố cap tối ưu. |
| Exact cache/fingerprint | `src/cache/exact_cache.py`, `src/observability/versioning.py` | `nist_fips_180_4_sha256` | `ENGINEERING_POLICY` | SHA-256 trên payload canonical secret-free; fingerprint 24 hex là compatibility partition, không phải authentication signature. |
| Bounded resilience | `src/resilience/`, `src/api/preflight.py` | `aws_timeouts_retries_backoff_jitter_2019` | `ENGINEERING_POLICY` | Deadline, retry/backoff và jitter đều hữu hạn theo từng provider; tài liệu AWS là nguồn thiết kế liên quan, không chứng minh các ngưỡng của project là tối ưu. |
| Stable request persistence | `src/api/app.py`, `src/database/repositories/chat_history.py`, `src/frontend/src/utils/sessionMerge.js` | `ietf_rfc9562_uuidv5` cho UUID construction | `ENGINEERING_POLICY` | UUID request id tạo stable message IDs; replay không nhân đôi turn, nhưng request khác có cùng text vẫn tách biệt. |
| Deterministic safety boundaries | `src/agent/safety_policy.py` | các `CLINICAL_SAFETY_SOURCE` trong registry | `CLINICAL_SAFETY_SOURCE` + `ENGINEERING_POLICY` | Chín rule hẹp, current-question-first, không trộn third-person/resolved/topic-reset; không phải general medical classifier. |
| Answer verification | `src/quality/answer_verifier.py` | không có clinical validation claim | `ENGINEERING_POLICY` | Kiểm structure, provenance/source allowlist, explicit requested-entity omission và off-scope substitution; không kiểm medical truth hoặc entailment tổng quát. |
| RAG evaluation | `evaluation/` | `ragchecker_2024` | `IMPLEMENTED_RESEARCH_METHOD` | Historical package dùng Claim Recall, Context Precision, Faithfulness, F1 và NRR; không phải clinical validation và không tự giải quyết benchmark-label ambiguity. |
| Request observability | `src/observability/` | Langfuse/OpenTelemetry entries trong registry | `OFFICIAL_PROVIDER_CONTRACT` + `ENGINEERING_POLICY` | Một identity từ `request_id`, không export raw content, fail-open; không chứng minh privacy tuyệt đối hoặc quality improvement. |

## Quyết định thực nghiệm hiện tại

- Embedding instruction representation được giữ: trên 14 gold identities,
  recall@8/16/32 giữ 14/14, MRR tăng từ 0.6444 lên 0.7556 và source diversity
  top-16 tăng từ 5.467 lên 7.467.
- BM25 giữ tokenizer `word` và bật ASCII folding. Trên 15 cặp, tiếng Việt có
  dấu giữ 8/15 ở top-16 và 9/15 ở top-32; query không dấu đạt cùng mức đó.
- Candidate depth giữ 16. Depth 24/32 chỉ cứu thêm một case/nhóm trong phép thử
  nhỏ và tăng cost/noise; RRF vẫn `k=60`, weight 1:1.
- Packer tăng từ 8/6000 lên 9/7000 vì cứu hai evidence ở rank 9 mà không cắt
  chunk; candidate thật pack đầy đủ 13/15 case source-grounded.
- Query prompt B bị loại và revert vì completeness top-9 giảm từ 5/9 xuống 3/9,
  dù top-16 giữ 5/9. Không thêm dedicated rewriter.
- CUDA BF16 với batch 4 (cấu hình hiện tại dùng batch 16, chưa đo lại) và full candidate union được giữ sau benchmark nội bộ trên
  RTX 3050 Laptop 6 GB: không kém FP32 trên benchmark project đã review. Đây là
  kết quả thực nghiệm riêng của môi trường đã đo, không phải tuyên bố BF16 luôn tốt
  hơn FP32. Bằng chứng được bảo toàn tại commit nghiên cứu `7e02625d942a9ae8d2f1d88d61b14bab01837dac`.

Các số trên là development diagnostics của corpus này, không phải benchmark
chính thức hoặc tuyên bố tối ưu phổ quát.

## Nghiên cứu liên quan nhưng không triển khai

| Nguồn | Vai trò | Trạng thái project |
| --- | --- | --- |
| Rewrite-Retrieve-Read, CONQRR, IterCQR | query/conversational reformulation | Đã dùng để định hướng thí nghiệm; prompt B bị loại, không thêm rewriter. |
| Adaptive-RAG | request-dependent retrieval strategy | Chỉ là context; không có complexity classifier. |
| `question_decomposition_2025`, `subquestion_coverage_2025` | multi-part retrieval | Đã xem xét, hoãn; không có decomposition agent/framework. |
| Lost in the Middle | context-position sensitivity | Context cho packing; không chứng minh budget 9/7000 tối ưu. |
| RAGChecker | fine-grained RAG diagnosis | Dùng ở package đánh giá lịch sử; sáu GAP-ABS vẫn chờ researcher adjudication. |

MMR, GraphRAG, CRAG, Self-RAG, HyDE, extra reranker, decomposition agent và
observability queue không được thêm. Chi tiết công thức nằm tại
[Methods and Formulas](METHODS_AND_FORMULAS.md); metadata nguồn nằm tại
`data/method_sources.json` và [References](REFERENCES.md).
