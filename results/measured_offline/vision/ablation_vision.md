# Vision backend ablation

70 gradable queries (image evidence with a text-checkable spec); 5 checkbox-state queries need the end-to-end run.
value_ok = needed values present in extracted text; binding_ok = each value adjacent to its label on one line (<= 2 tokens apart), i.e. a text-only reader can tell which is which. Wilson 95% CIs.

| backend | value_ok | binding_ok | latency mean / p95 (s/image) | tokens/image |
|---|---|---|---|---|
| `tesseract` | 84% [74-91] | 26% [17-37] | 0.37 / 0.52 | 0 |

## By image kind (binding_ok)

| backend | chart | form | screenshot |
|---|---|---|---|
| `tesseract` | 0% [0-9] (n=40) | 70% [40-89] (n=10) | 55% [34-74] (n=20) |
