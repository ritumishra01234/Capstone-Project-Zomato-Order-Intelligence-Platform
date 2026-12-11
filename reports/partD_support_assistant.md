# Part D — Support assistant

Retrieval evaluation uses a local TF-IDF index, BM25, reciprocal-rank fusion, and a CPU cross-encoder. No query or policy text is sent to a hosted inference API.

Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` (downloaded from Hugging Face and run locally on CPU).

## Golden-question retrieval ranks
| Question | Expected document | Dense cosine | BM25 | Hybrid RRF | Hybrid + cross-encoder |
|---|---|---:|---:|---:|---:|
| I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 8 | 8 | 8 | 7 |
| How long until my cancelled order's money comes back? | ZPOL-RF-02 | 3 | 3 | 3 | 1 |
| The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 1 | 1 | 1 | 1 |
| The delivery partner is not picking up calls | ZPOL-DL-02 | miss | miss | miss | miss |
| UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 2 | 2 | 3 | 1 |
| I want all my personal data erased | ZPOL-AC-01 | 8 | miss | 8 | 1 |
| How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| The dal was spoiled, until when can I complain? | ZPOL-QL-01 | miss | miss | miss | miss |
| I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 2 | 2 | 2 | 1 |
| I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| What does ZPOL-GC-04 say? | ZPOL-GC-04 | 1 | 1 | 1 | 1 |
| Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| On which weekday do partners receive payouts? | ZPOL-RP-09 | 2 | 2 | 2 | 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

| Retriever | Hit Rate@3 | MRR |
|---|---:|---:|
| Dense cosine | 0.750 | 0.630 |
| BM25 | 0.750 | 0.622 |
| Hybrid RRF | 0.750 | 0.620 |
| Hybrid + cross-encoder | 0.812 | 0.790 |

## Failure analysis
- **ZPOL-RF-01 — I never received the paneer roll I paid for, can I get compensated?**: vocabulary mismatch between the question and policy wording (question-only terms include can, compensated, get, i). Dense rank: 8; hybrid-plus-cross-encoder rank: 7. None of the tested retrievers fixes it; query rewriting or a policy-alias list would be needed.
- **ZPOL-DL-02 — The delivery partner is not picking up calls**: vocabulary mismatch between the question and policy wording (question-only terms include calls, delivery, is, not). Dense rank: miss; hybrid-plus-cross-encoder rank: miss. None of the tested retrievers fixes it; query rewriting or a policy-alias list would be needed.

## Similarity-threshold sweep
| Dense cosine threshold | Golden answered | Golden answered share | Out-of-scope refused | Out-of-scope refusal share | Combined correct behaviour |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 9/16 | 0.562 | 4/8 | 0.500 | 0.542 |
| 0.30 | 9/16 | 0.562 | 6/8 | 0.750 | 0.625 |
| 0.35 | 7/16 | 0.438 | 8/8 | 1.000 | 0.625 |
| 0.40 | 4/16 | 0.250 | 8/8 | 1.000 | 0.500 |
| 0.45 | 3/16 | 0.188 | 8/8 | 1.000 | 0.458 |
| 0.50 | 1/16 | 0.062 | 8/8 | 1.000 | 0.375 |

Chosen threshold: **0.30**, the lowest threshold with the highest combined correct-behaviour rate (0.625). A threshold that is too low answers unsupported questions; one that is too high refuses answerable policy questions.

## Guardrails
Input injection is blocked before retrieval. Retrieved answers are extractive policy text passed through the output sanitizer, which masks common personal data and removes non-allowlisted links.

## Runtime answer function
`answer(question)` uses the dense threshold guard at 0.30, then the hybrid RRF candidate set re-ranked by the local cross-encoder. It returns the exact refusal text when the input is blocked or the dense similarity is below threshold.
