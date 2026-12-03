# Structural ceiling of citation correctness (REAL: BM25-only retrieval, no LLM, no embedding model)

Dev split of the extended frozen benchmark: 180 answerable queries. For each query, the top-ranked chunk is related to the gold evidence span. `covers` = a correct one-chunk citation is possible.

| config | chunks | median chars | top-1 covers | partial overlap | right doc, wrong offset | wrong document | top-5 complete |
|---|---|---|---|---|---|---|---|
| fixed@800 | 170 | 459 | 62.2% | 1.7% | 5.0% | 31.1% | 84.4% |
| fixed@400 | 246 | 388 | 54.4% | 10.0% | 5.0% | 30.6% | 70.6% |
| fixed@250 | 360 | 244 | 54.4% | 6.1% | 3.3% | 36.1% | 62.8% |
| layout@800 | 278 | 229 | 75.0% | 0.0% | 10.0% | 15.0% | 89.4% |
| layout@400 | 296 | 220 | 74.4% | 0.0% | 10.0% | 15.6% | 88.3% |
| semantic@800 (stand-in embedder, not a result) | 186 | 344 | 52.2% | 2.8% | 3.9% | 41.1% | 77.8% |

## Paired comparisons on top-1 covers (exact McNemar, Holm-adjusted over these 5)

| A vs B | n | diff [95% CI] | only A / only B | p | p (Holm) |
|---|---|---|---|---|---|
| layout@800 vs fixed@800 | 180 | +12.8 pts [+6, +20] | 36 / 13 | 0.0014 | 0.0028 |
| layout@800 vs fixed@250 | 180 | +20.6 pts [+14, +27] | 41 / 4 | 0.0000 | 0.0000 |
| layout@800 vs semantic@800 (stand-in) | 180 | +22.8 pts [+15, +31] | 51 / 10 | 0.0000 | 0.0000 |
| layout@400 vs fixed@400 | 180 | +20.0 pts [+14, +27] | 39 / 3 | 0.0000 | 0.0000 |
| fixed@800 vs semantic@800 (stand-in) | 180 | +10.0 pts [+4, +16] | 27 / 9 | 0.0039 | 0.0039 |

## Reading
- **Semantic rows are excluded from any claim**: semantic chunking decides its split points with an embedder, and this run used the offline hash stand-in. Only the fixed and layout rows are real.
- Chunk size is NOT the explanation: `fixed@250` has the same median chunk length as `layout@800` (~240 chars) and scores far lower, because small fixed windows fragment the evidence.
- The likely mechanism is the heading-path prefix that layout chunks carry: in this synthetic corpus headings name the entity, so the prefix helps BM25 pick the right document (wrong-document pointers fall by about half). Real documents may not have headings that informative; this is a corpus-dependent result.
- This bounds what an answerer can do; it says nothing about answer correctness. The answer-side ablation (`eval chunking-answer-ablation`) needs the real LLM.
