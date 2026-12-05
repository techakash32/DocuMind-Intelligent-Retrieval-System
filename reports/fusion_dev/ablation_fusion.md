# Fusion ablation: query group x channel

hit@5 (any gold evidence in the top 5), Wilson 95% CIs. Text embedder `all-MiniLM-L6-v2`, clip `open_clip:ViT-B-32:laion2b_s34b_b79k`, vision `ollama:qwen3.5:4b:structured`, image captions kept.

| group | n | bm25 | dense | clip | fused |
|---|---|---|---|---|---|
| conflict | 6 | 100% [61-100] | 50% [19-81] | 0% [0-39] | 100% [61-100] |
| lexical | 108 | 100% [97-100] | 99% [95-100] | 17% [11-25] | 90% [83-94] |
| paraphrase_hard | 42 | 60% [44-73] | 98% [88-100] | 0% [0-8] | 88% [75-95] |
| visual_only | 24 | 100% [86-100] | 96% [80-99] | 88% [69-96] | 100% [86-100] |

## Paired tests (exact McNemar on hit@k; Holm-adjusted across all rows)

| group | fused vs | diff | only fused / only other | p | p (Holm) |
|---|---|---|---|---|---|
| conflict | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| lexical | bm25 | -10.2 pts | 0 / 11 | 0.0010 | 0.0039 |
| paraphrase_hard | bm25 | +28.6 pts | 12 / 0 | 0.0005 | 0.0024 |
| paraphrase_hard | dense (best single) | -9.5 pts | 1 / 5 | 0.2188 | 0.6562 |
| visual_only | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
