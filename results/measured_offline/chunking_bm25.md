# Chunking ablation, BM25-only retrieval (a real result; semantic chunking omitted because it needs real embeddings)

260 answerable queries (lexical + paraphrase-hard), k=5, layout/fixed at two chunk sizes. Wilson 95% CIs.

| config | chunks | fragmentation | hit@5 | complete@5 | doc hit@5 |
|---|---|---|---|---|---|
| fixed@400 | 226 | 20.0% | 73.5% [68-78] | 67.3% [61-73] | 92.7% [89-95] |
| fixed@800 | 150 | 0.0% | 88.1% [84-91] | 85.8% [81-89] | 90.0% [86-93] |
| layout@400 | 271 | 0.0% | 89.6% [85-93] | 88.1% [84-91] | 95.4% [92-97] |
| layout@800 | 253 | 0.0% | 90.0% [86-93] | 88.5% [84-92] | 95.0% [92-97] |

## Paired comparisons on complete@5 (exact McNemar, Holm-adjusted)

| A vs B | diff [95% CI] | only A / only B | p | p (Holm) |
|---|---|---|---|---|
| fixed@400 vs fixed@800 | -18.5 pts [-24, -13] | 5 / 53 | 0.0000 | 0.0000 |
| fixed@400 vs layout@400 | -20.8 pts [-27, -15] | 8 / 62 | 0.0000 | 0.0000 |
| fixed@400 vs layout@800 | -21.2 pts [-27, -15] | 8 / 63 | 0.0000 | 0.0000 |
| fixed@800 vs layout@400 | -2.3 pts [-7, +2] | 13 / 19 | 0.3771 | 0.8431 |
| fixed@800 vs layout@800 | -2.7 pts [-7, +2] | 12 / 19 | 0.2810 | 0.8431 |
| layout@400 vs layout@800 | -0.4 pts [-1, +0] | 0 / 1 | 1.0000 | 1.0000 |
