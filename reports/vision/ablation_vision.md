# Vision backend ablation

53 gradable queries (image evidence with a text-checkable spec); 4 checkbox-state queries need the end-to-end run.
value_ok = needed values present in extracted text; binding_ok = each value adjacent to its label on one line (<= 2 tokens apart), i.e. a text-only reader can tell which is which. Wilson 95% CIs.

| backend | value_ok | binding_ok | latency mean / p95 (s/image) | tokens/image |
|---|---|---|---|---|
| `tesseract` | 85% [73-92] | 34% [23-47] | 0.49 / 0.56 | 0 |
| `vlm-structured` | 100% [93-100] | 100% [93-100] | 17.11 / 22.42 | 894 |

## By image kind (binding_ok)

| backend | chart | form | screenshot |
|---|---|---|---|
| `tesseract` | 0% [0-12] (n=27) | 71% [45-88] (n=14) | 67% [39-86] (n=12) |
| `vlm-structured` | 100% [88-100] (n=27) | 100% [78-100] (n=14) | 100% [76-100] (n=12) |

## Paired comparison on binding_ok (exact McNemar, Holm-adjusted)

| A vs B | diff | only A / only B | p | p (Holm) |
|---|---|---|---|---|
| `tesseract` vs `vlm-structured` | -66.0 pts | 0 / 35 | 0.0000 | 0.0000 |
