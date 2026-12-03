# Fusion ablation: query group x channel

> **WARNING: the `dense` and `clip` columns come from offline stand-ins (hash embeddings, sidecar-description CLIP). Only the `bm25` column is a real result. `fused` mixes real and stand-in channels. Re-run with `--embedders real`.**

hit@5 (any gold evidence in the top 5), Wilson 95% CIs. Text embedder `hash-512`, clip `stub-clip-512`, vision `none`, image captions REMOVED (pixel-only).

| group | n | bm25 | dense | clip | fused |
|---|---|---|---|---|---|
| conflict | 10 | 100% [72-100] | 100% [72-100] | 0% [0-28] | 100% [72-100] |
| lexical | 180 | 75% [68-81] | 69% [62-75] | 19% [14-26] | 72% [65-78] |
| paraphrase_hard | 50 | 48% [35-61] | 36% [24-50] | 0% [0-7] | 54% [40-67] |
| visual_only | 20 | 0% [0-16] | 0% [0-16] | 90% [70-97] | 0% [0-16] |

## Paired tests (exact McNemar on hit@k; Holm-adjusted across all rows)

| group | fused vs | diff | only fused / only other | p | p (Holm) |
|---|---|---|---|---|---|
| conflict | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| lexical | bm25 | -3.3 pts | 0 / 6 | 0.0312 | 0.1250 |
| paraphrase_hard | bm25 | +6.0 pts | 6 / 3 | 0.5078 | 1.0000 |
| visual_only | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| visual_only | clip (best single) | -90.0 pts | 0 / 18 | 0.0000 | 0.0000 |
