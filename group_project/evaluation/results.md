# RAG Evaluation Results

## Framework

Framework used: TruLens-compatible custom app recording plus deterministic RAG scoring.

- A_hybrid_rerank: TruLens recording disabled.
- B_hybrid_no_rerank: TruLens recording disabled.

## Overall Scores

| Metric | A_hybrid_rerank | B_hybrid_no_rerank | Delta A-B |
| --- | --- | --- | --- |
| Faithfulness | 0.93 | 0.953 | -0.023 |
| Answer Relevance | 0.117 | 0.16 | -0.043 |
| Context Recall | 0.559 | 0.884 | -0.325 |
| Context Precision | 0.134 | 0.045 | 0.089 |
| Average | 0.435 | 0.51 | -0.075 |

## A/B Comparison Analysis

Config A uses hybrid retrieval with reranking enabled. Config B uses the same hybrid dense + lexical retrieval but disables the final reranking step.

Conclusion: `B_hybrid_no_rerank` has the stronger average score in this run. Reranking should help when the candidate pool contains noisy matches; no-rerank can still win when lexical/BM25 already places exact legal article matches near the top.

## Worst Performers

| # | Config | Question | Faithfulness | Relevance | Recall | Precision | Failure Stage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A_hybrid_rerank | Hanh vi su dung trai phep chat ma tuy co bi nghiem cam khong? | 0.933 | 0.0 | 0.1 | 0.004 | retrieval |
| 2 | A_hybrid_rerank | Khi context khong du bang chung, chatbot phai tra loi nhu the nao? | 0.935 | 0.054 | 0.1 | 0.029 | retrieval |
| 3 | A_hybrid_rerank | Nguoi pham toi mua ban trai phep chat ma tuy bi xu ly theo dieu nao? | 0.962 | 0.022 | 0.133 | 0.007 | retrieval |

## Recommendations

### Improve legal citation metadata
Action: normalize source titles, article numbers, and law names during chunking.
Expected impact: higher context recall and clearer citations in generated answers.

### Tune retriever thresholds
Action: evaluate top_k, score_threshold, and reranking method on the golden dataset.
Expected impact: fewer irrelevant chunks and better context precision.

### Add answer abstention tests
Action: keep negative questions in the golden dataset where evidence is missing.
Expected impact: lower hallucination risk and stronger faithfulness.
