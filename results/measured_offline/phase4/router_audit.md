# Router audit (model-free; REAL results)

Dev split of the extended frozen benchmark (192 queries). Ground truth: the gold evidence includes an image. Lexicon fixed in the pre-registration (23 words).

**Classifier:** precision 0.97, recall 0.63, F1 0.77  (tp 36, fp 1, fn 21, tn 134)

| query type | image-evidence queries | routed visual | recall |
|---|---|---|---|
| ph_conflict | 6 | 0 | 0.00 |
| ph_visual | 24 | 24 | 1.00 |
| visual_chart | 15 | 0 | 0.00 |
| visual_screenshot | 12 | 12 | 1.00 |

## Lexicon perturbation
- A, leave-one-keyword-out: F1 range [0.59, 0.77]. Most load-bearing: `screenshot` (F1 0.59), `stamped` (F1 0.67), `ticked` (F1 0.71), `chart` (F1 0.77)
- B, 300 random same-size lexicons from the corpus vocabulary: F1 mean 0.25, 5-95% [0.00, 0.57]
- C, model expansion: not run (needs Ollama)

Reading: recall is 1.00 where the author's own templates contain a lexicon word (screenshot, stamped, ticked, handwriting) and 0.00 where they do not (revenue-by-region and ledger queries never say 'chart'). The router's measurable benefit on this benchmark is therefore bounded by three words the author chose, not by anything the classifier learned. The simulated gain range requires real CLIP and is not included here.
