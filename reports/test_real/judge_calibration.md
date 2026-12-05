# Judge calibration

Judge: `qwen2.5:7b`. Human-graded sample: n=60. Cohen's kappa with bootstrap 95% CI.

| grader vs human | kappa (unweighted) | kappa (quadratic-weighted) | exact agreement | disagreements |
|---|---|---|---|---|
| judge (answer) | 0.30 [0.15, 0.45] | 0.47 [0.26, 0.67] | 62% | 23 |
| rule (answer) | 0.85 [0.71, 0.96] | 0.93 [0.82, 0.99] | 93% | 4 |
| judge (citations) | 0.09 [-0.06, 0.30] | - | 88% | - |
| rule (citations) | 0.10 [-0.11, 0.45] | - | 85% | - |

**Decision rule (the pre-registered H6 rule, by confidence interval): PASS if the lower bound of quadratic-weighted kappa >= 0.6, FAIL if the upper bound < 0.6, else INCONCLUSIVE.** Observed 0.47 [0.26, 0.67]: INCONCLUSIVE: the interval overlaps the bar; the judge is NOT adopted and your human grades remain the primary metric (expected at this n for an adequate judge; see the power table).

## Judge vs human by query type (exact agreement, Wilson 95%)

Per-type kappa is NOT reported: at this n per type it is uninterpretable (underpowered by design). The pooled kappa above is over a sheet stratified by type with equal allocation, so small types are over-represented relative to the benchmark.

| type | n | agree | exact agreement [95% CI] |
|---|---|---|---|
| adversarial_version | 6 | 5 | 83% [44-97] |
| ambiguous | 6 | 4 | 67% [30-90] |
| exact_id | 6 | 1 | 17% [3-56] |
| factoid_text | 6 | 3 | 50% [19-81] |
| multi_doc | 6 | 6 | 100% [61-100] |
| ph_conflict | 4 | 4 | 100% [51-100] |
| ph_text | 6 | 5 | 83% [44-97] |
| ph_visual | 5 | 2 | 40% [12-77] |
| table_lookup | 5 | 2 | 40% [12-77] |
| visual_chart | 5 | 2 | 40% [12-77] |
| visual_screenshot | 5 | 3 | 60% [23-88] |

## Confusion matrix, judge (rows = human, cols = judge)

| human \ judge | wrong | partial | correct |
|---|---|---|---|
| wrong | 4 | 9 | 6 |
| partial | 0 | 1 | 1 |
| correct | 0 | 7 | 32 |

## The 10 worst judge-vs-human disagreements (largest ordinal distance first)

- `q0189` human **wrong** vs judge **correct**: In the Notifier settings screenshot, what is the request timeout, in seconds?  
  answer: [1]  
  judge reason: States 15 seconds for request timeout as in ref.
- `q0176` human **wrong** vs judge **correct**: What was EMEA revenue in Q4 FY24, in USD millions?  
  answer: [1]  
  judge reason: Candidate states EMEA revenue as 9.5, matching reference.
- `q0170` human **wrong** vs judge **correct**: How much revenue did EMEA generate in Q4 FY25?  
  answer: [1]  
  judge reason: Candidate states EMEA Q4 FY25 revenue as 13.7, matching reference.
- `q0131` human **wrong** vs judge **correct**: Which service needs to be restarted to resolve ERR-4430?  
  answer: [1]  
  judge reason: candidate matches reference exactly
- `q0019` human **wrong** vs judge **correct**: What is the battery life of the Drift S90?  
  answer: [1]  
  judge reason: Candidate states correct battery life of 12 hours.
- `q0006` human **wrong** vs judge **correct**: What is the battery life of the Borealis S50?  
  answer: [1]  
  judge reason: 33 matches reference and is cited.
- `q0199` human **wrong** vs judge **partial**: In the Exporter settings screenshot, what is the configured region?  
  answer: [1]  
  judge reason: Missing required facts
- `q0166` human **wrong** vs judge **partial**: What was APAC revenue in Q3 FY25, in USD millions?  
  answer: 18.7 [1]  
  judge reason: Correct APAC value missing.
- `q0147` human **wrong** vs judge **partial**: What is the fix for ERR-4451?  
  answer: [1] The fix for ERR-4451 involves restarting the scheduler-8 service and clearing queue q-67. Escalate to the platform team if the error persists.  
  judge reason: Missing required fact about scheduler-8.
- `q0145` human **correct** vs judge **partial**: What is the fix for ERR-4476?  
  answer: [1] 

The fix for ERR-4476 involves restarting the indexer-8 service and clearing queue q-68. If the error persists, escalate to the platform team.  
  judge reason: Missing indexer-8 citation, supported by [1]

## Rule-based grader disagreements with the human

- `q0147`: human=wrong, rule=correct
- `q0057`: human=wrong, rule=partial
- `q0054`: human=partial, rule=correct
- `h0018`: human=partial, rule=correct

## Rubric

```
You are a strict grader. Grade the CANDIDATE answer against the REFERENCE, using only the information given.

ANSWER grade:
- correct: every required fact in the reference is stated, and nothing in the candidate contradicts the reference.
- partial: at least one required fact is stated but another is missing, OR all required facts are stated but the candidate also asserts a conflicting value as if it were the answer.
- wrong: no required fact is stated, a required fact is contradicted, or the candidate declines to answer.
Ignore style, length and extra harmless detail. Do not use outside knowledge. Arithmetic results count as correct only if they equal the reference.

CITATIONS grade (look only at the CITED PASSAGES):
- none: the candidate cites nothing.
- supported: the cited passages contain the information the candidate's key claims rely on.
- unsupported: citations exist but the passages do not contain that information (or contain a conflicting value).

Reply with JSON only: {"answer": "correct|partial|wrong", "citations": "none|unsupported|supported", "reason": "<= 20 words"}
```
