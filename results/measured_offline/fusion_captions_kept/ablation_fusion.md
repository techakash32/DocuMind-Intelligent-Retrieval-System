# Fusion ablation: query group x channel

> **WARNING: the `dense` and `clip` columns come from offline stand-ins (hash embeddings, sidecar-description CLIP). Only the `bm25` column is a real result. `fused` mixes real and stand-in channels. Re-run with `--embedders real`.**

hit@5 (any gold evidence in the top 5), Wilson 95% CIs. Text embedder `hash-512`, clip `stub-clip-512`, vision `tesseract`, image captions kept.

| group | n | bm25 | dense | clip | fused |
|---|---|---|---|---|---|
| conflict | 10 | 100% [72-100] | 100% [72-100] | 0% [0-28] | 100% [72-100] |
| lexical | 180 | 100% [98-100] | 96% [92-98] | 19% [14-26] | 98% [95-99] |
| paraphrase_hard | 50 | 48% [35-61] | 36% [24-50] | 0% [0-7] | 48% [35-61] |
| visual_only | 20 | 100% [84-100] | 100% [84-100] | 90% [70-97] | 100% [84-100] |

## Paired tests (exact McNemar on hit@k; Holm-adjusted across all rows)

| group | fused vs | diff | only fused / only other | p | p (Holm) |
|---|---|---|---|---|---|
| conflict | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
| lexical | bm25 | -1.7 pts | 0 / 3 | 0.2500 | 1.0000 |
| paraphrase_hard | bm25 | +0.0 pts | 4 / 4 | 1.0000 | 1.0000 |
| visual_only | bm25 | +0.0 pts | 0 / 0 | 1.0000 | 1.0000 |
