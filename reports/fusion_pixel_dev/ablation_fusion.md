# Fusion ablation: query group x channel

hit@5 (any gold evidence in the top 5), Wilson 95% CIs. Text embedder `all-MiniLM-L6-v2`, clip `open_clip:ViT-B-32:laion2b_s34b_b79k`, vision `none`, image captions REMOVED (pixel-only).

| group | n | bm25 | dense | clip | fused |
|---|---|---|---|---|---|
| conflict | 6 | 100% [61-100] | 67% [30-90] | 0% [0-39] | 100% [61-100] |
| lexical | 108 | 75% [66-82] | 74% [65-81] | 17% [11-25] | 75% [66-82] |
| paraphrase_hard | 42 | 60% [44-73] | 98% [88-100] | 0% [0-8] | 86% [72-93] |
| visual_only | 24 | 0% [0-14] | 0% [0-14] | 88% [69-96] | 0% [0-14] |

## Paired tests (exact McNemar on hit@k; Holm-adjusted across all rows)

| group | fused vs | diff | only fused / only other | p | p (Holm) |
|---|---|---|---|---|---|
| conflict | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| lexical | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| paraphrase_hard | bm25 | +26.2 pts | 11 / 0 | 0.0010 | 0.0049 |
| paraphrase_hard | dense (best single) | -11.9 pts | 1 / 6 | 0.1250 | 0.5000 |
| visual_only | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| visual_only | clip (best single) | -87.5 pts | 0 / 21 | 0.0000 | 0.0000 |
