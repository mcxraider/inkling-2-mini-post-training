# Multilingual benchmark report: `bench-test-20261204-8192-v1`

## Headline

| task | variant | model | metric | value | 95% CI | n | $ known estimate | cost scope | complete estimate | $ / 1k | p50 latency s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seat | en2sg | inkling_2_mini | chrf | 51.66 | 49.12–54.12 | 600 | 0.0056 | inference | True | 0.009 | 0.70 |
| seat | en2sg | inkling_2_mini | chrf_lower | 53.40 | 50.75–55.90 | 600 | 0.0056 | inference | True | 0.009 | 0.70 |
| seat | en2sg | inkling_2_mini | chrf_unflagged | 51.65 |  | 599 | 0.0056 | inference | True | 0.009 | 0.70 |
| seat | en2sg | kimi_k3 | chrf | 60.46 | 58.90–62.08 | 600 | 0.2494 | inference | True | 0.416 | 13.47 |
| seat | en2sg | kimi_k3 | chrf_lower | 62.52 | 61.00–64.07 | 600 | 0.2494 | inference | True | 0.416 | 13.47 |
| seat | en2sg | kimi_k3 | chrf_unflagged | 60.44 |  | 599 | 0.2494 | inference | True | 0.416 | 13.47 |
| global_mmlu | ms | inkling_2_mini | accuracy | 84.80 | 79.83–88.72 | 250 | 0.0287 | inference | True | 0.115 | 2.81 |
| global_mmlu | ms | inkling_2_mini | invalid_rate | 0.00 |  | 250 | 0.0287 | inference | True | 0.115 | 2.81 |
| global_mmlu | ms | kimi_k3 | accuracy | 86.40 | 81.60–90.10 | 250 | 0.5491 | inference | True | 2.196 | 12.04 |
| global_mmlu | ms | kimi_k3 | invalid_rate | 2.00 |  | 250 | 0.5491 | inference | True | 2.196 | 12.04 |
| global_mmlu | zh | inkling_2_mini | accuracy | 85.20 | 80.27–89.07 | 250 | 0.0329 | inference | True | 0.131 | 3.02 |
| global_mmlu | zh | inkling_2_mini | invalid_rate | 0.40 |  | 250 | 0.0329 | inference | True | 0.131 | 3.02 |
| global_mmlu | zh | kimi_k3 | accuracy | 90.80 | 86.57–93.79 | 250 | 0.7631 | inference | True | 3.052 | 11.67 |
| global_mmlu | zh | kimi_k3 | invalid_rate | 0.00 |  | 250 | 0.7631 | inference | True | 3.052 | 11.67 |
| seat_judge | en2sg | inkling_2_mini | meaning_fidelity | 4.57 | 4.50–4.64 | 600 | 1.7622 | latest_current_judgments | True | 2.937 | 5.76 |
| seat_judge | en2sg | inkling_2_mini | naturalness | 4.07 | 3.99–4.16 | 600 | 1.7622 | latest_current_judgments | True | 2.937 | 5.76 |
| seat_judge | en2sg | inkling_2_mini | register | 4.74 | 4.68–4.79 | 600 | 1.7622 | latest_current_judgments | True | 2.937 | 5.76 |
| seat_judge | en2sg | inkling_2_mini | fluency | 4.66 | 4.60–4.71 | 600 | 1.7622 | latest_current_judgments | True | 2.937 | 5.76 |
| seat_judge | en2sg | kimi_k3 | meaning_fidelity | 4.71 | 4.66–4.76 | 600 | 1.6549 | latest_current_judgments | True | 2.758 | 5.49 |
| seat_judge | en2sg | kimi_k3 | naturalness | 4.78 | 4.73–4.83 | 600 | 1.6549 | latest_current_judgments | True | 2.758 | 5.49 |
| seat_judge | en2sg | kimi_k3 | register | 4.97 | 4.96–4.99 | 600 | 1.6549 | latest_current_judgments | True | 2.758 | 5.49 |
| seat_judge | en2sg | kimi_k3 | fluency | 4.93 | 4.91–4.95 | 600 | 1.6549 | latest_current_judgments | True | 2.758 | 5.49 |

## Paired comparisons

| task | variant | difference | metric | value | interval / discordant | p | n |
|---|---|---|---|---|---|---|---|
| seat | en2sg | kimi_k3 − inkling_2_mini | chrf | 8.80 | 6.37–11.64 | 0.000 (bootstrap) | 600 |
| seat | en2sg | kimi_k3 − inkling_2_mini | chrf_lower | 9.12 | 6.65–12.05 | 0.000 (bootstrap) | 600 |
| global_mmlu | ms | kimi_k3 − inkling_2_mini | accuracy (pp) | 1.60 | only inkling_2_mini: 14, only kimi_k3: 18 | 0.597 (McNemar) | 250 |
| global_mmlu | zh | kimi_k3 − inkling_2_mini | accuracy (pp) | 5.60 | only inkling_2_mini: 4, only kimi_k3: 18 | 0.004 (McNemar) | 250 |
| judge singlish-judge-v7-sync-low-8192 | en2sg | kimi_k3 − inkling_2_mini | fluency | 0.28 | 0.22–0.33; wins inkling_2_mini 14, kimi_k3 136, ties 450 | 0.000 (sign) | 600 |
| judge singlish-judge-v7-sync-low-8192 | en2sg | kimi_k3 − inkling_2_mini | meaning_fidelity | 0.14 | 0.06–0.22; wins inkling_2_mini 85, kimi_k3 114, ties 401 | 0.047 (sign) | 600 |
| judge singlish-judge-v7-sync-low-8192 | en2sg | kimi_k3 − inkling_2_mini | naturalness | 0.71 | 0.62–0.79; wins inkling_2_mini 25, kimi_k3 259, ties 316 | 0.000 (sign) | 600 |
| judge singlish-judge-v7-sync-low-8192 | en2sg | kimi_k3 − inkling_2_mini | register | 0.23 | 0.18–0.29; wins inkling_2_mini 9, kimi_k3 96, ties 495 | 0.000 (sign) | 600 |

## Combined Sol coverage `singlish-judge-v7-sync-low-8192`

Batch grades 200/200; normal API grades 1000/1000; unresolved 0.

## Judge accounting `singlish-judge-v7-sync-low-8192`

Cumulative known estimated spend $3.4171 (complete estimate); unknown billing attempts 0; unrecorded internal retry attempts 0; outstanding reservation $0.0000. Equivalent Standard cost for identical observed usage: $3.7352 (complete).

Original Batch and normal attempts retain their own rates; pending usage remains reserved.

| execution | attempts | estimated USD | unknown billing |
|---|---|---|---|
| batch | 200 | 0.32 | 0 |
| sync | 1000 | 3.10 | 0 |

| variant | model | all attempts | known estimated USD | unknown billing | complete estimate |
|---|---|---|---|---|---|
| en2sg | inkling_2_mini | 600 | 1.76 | 0 | True |
| en2sg | kimi_k3 | 600 | 1.65 | 0 | True |

## LLM judge `singlish-judge-v7-sync-low-8192` (SEAT en2sg)

Judge model: gpt-6.1-sol; judge latest-judgment known estimate $3.4171; unknown billing 0; cached input share 0.9674.

| model | dimension | mean | 95% CI | mean (no candidate = 1) | distribution 1–5 | evidence grounded | Spearman ρ vs chrF++ |
|---|---|---|---|---|---|---|---|
| inkling_2_mini | fluency | 4.66 | 4.60–4.71 | 4.66 | 1:1 2:5 3:43 4:102 5:449 | 100% | 0.16 |
| inkling_2_mini | meaning_fidelity | 4.57 | 4.50–4.64 | 4.57 | 1:6 2:20 3:53 4:67 5:454 | 100% | 0.25 |
| inkling_2_mini | naturalness | 4.07 | 3.99–4.16 | 4.07 | 1:12 2:15 3:190 4:85 5:298 | 100% | 0.15 |
| inkling_2_mini | register | 4.74 | 4.68–4.79 | 4.74 | 1:2 2:11 3:27 4:60 5:500 | 100% | 0.17 |
| kimi_k3 | fluency | 4.93 | 4.91–4.95 | 4.93 | 1:0 2:0 3:7 4:28 5:565 | 100% | 0.07 |
| kimi_k3 | meaning_fidelity | 4.71 | 4.66–4.76 | 4.71 | 1:1 2:8 3:31 4:82 5:478 | 100% | 0.26 |
| kimi_k3 | naturalness | 4.78 | 4.73–4.83 | 4.78 | 1:0 2:0 3:56 4:21 5:523 | 100% | 0.06 |
| kimi_k3 | register | 4.97 | 4.96–4.99 | 4.97 | 1:0 2:0 3:1 4:13 5:586 | 100% | 0.01 |

| model | judged | expected | no candidate | judge failed | offensive caricature |
|---|---|---|---|---|---|
| inkling_2_mini | 600 | 600 | 0 | 0 | 0.0% |
| kimi_k3 | 600 | 600 | 0 | 0 | 0.0% |

## Cross-lingual (Global-MMLU)

| model | n | consistency % | all correct % | gap vs en | right in en, wrong in |
|---|---|---|---|---|---|
| inkling_2_mini | 250 | 86.00 | 79.20 |  |  |
| kimi_k3 | 250 | 88.00 | 83.20 |  |  |

### Accuracy by group

| language | model | group | accuracy % | n |
|---|---|---|---|---|
| ms | inkling_2_mini | category:Business | 84.62 | 13 |
| ms | inkling_2_mini | category:Humanities | 81.71 | 82 |
| ms | inkling_2_mini | category:Medical | 85.19 | 27 |
| ms | inkling_2_mini | category:Other | 81.25 | 16 |
| ms | inkling_2_mini | category:STEM | 91.23 | 57 |
| ms | inkling_2_mini | category:Social Sciences | 83.64 | 55 |
| ms | inkling_2_mini | culture:culturally_agnostic | 88.64 | 44 |
| ms | inkling_2_mini | culture:culturally_sensitive | 70.00 | 10 |
| ms | inkling_2_mini | culture:unlabelled | 84.69 | 196 |
| ms | kimi_k3 | category:Business | 76.92 | 13 |
| ms | kimi_k3 | category:Humanities | 81.71 | 82 |
| ms | kimi_k3 | category:Medical | 88.89 | 27 |
| ms | kimi_k3 | category:Other | 93.75 | 16 |
| ms | kimi_k3 | category:STEM | 94.74 | 57 |
| ms | kimi_k3 | category:Social Sciences | 83.64 | 55 |
| ms | kimi_k3 | culture:culturally_agnostic | 95.45 | 44 |
| ms | kimi_k3 | culture:culturally_sensitive | 90.00 | 10 |
| ms | kimi_k3 | culture:unlabelled | 84.18 | 196 |
| zh | inkling_2_mini | category:Business | 84.62 | 13 |
| zh | inkling_2_mini | category:Humanities | 82.93 | 82 |
| zh | inkling_2_mini | category:Medical | 88.89 | 27 |
| zh | inkling_2_mini | category:Other | 62.50 | 16 |
| zh | inkling_2_mini | category:STEM | 94.74 | 57 |
| zh | inkling_2_mini | category:Social Sciences | 83.64 | 55 |
| zh | inkling_2_mini | culture:culturally_agnostic | 95.45 | 44 |
| zh | inkling_2_mini | culture:culturally_sensitive | 80.00 | 10 |
| zh | inkling_2_mini | culture:unlabelled | 83.16 | 196 |
| zh | kimi_k3 | category:Business | 92.31 | 13 |
| zh | kimi_k3 | category:Humanities | 90.24 | 82 |
| zh | kimi_k3 | category:Medical | 88.89 | 27 |
| zh | kimi_k3 | category:Other | 93.75 | 16 |
| zh | kimi_k3 | category:STEM | 96.49 | 57 |
| zh | kimi_k3 | category:Social Sciences | 85.45 | 55 |
| zh | kimi_k3 | culture:culturally_agnostic | 95.45 | 44 |
| zh | kimi_k3 | culture:culturally_sensitive | 90.00 | 10 |
| zh | kimi_k3 | culture:unlabelled | 89.80 | 196 |

### SEAT chrF++ by English length bin

| variant | model | length bin | chrF++ | n |
|---|---|---|---|---|
| en2sg | inkling_2_mini | 0 | 34.13 | 107 |
| en2sg | inkling_2_mini | 1 | 43.50 | 123 |
| en2sg | inkling_2_mini | 2 | 52.09 | 125 |
| en2sg | inkling_2_mini | 3 | 56.31 | 122 |
| en2sg | inkling_2_mini | 4 | 55.84 | 123 |
| en2sg | kimi_k3 | 0 | 43.65 | 107 |
| en2sg | kimi_k3 | 1 | 51.16 | 123 |
| en2sg | kimi_k3 | 2 | 58.00 | 125 |
| en2sg | kimi_k3 | 3 | 66.42 | 122 |
| en2sg | kimi_k3 | 4 | 63.82 | 123 |

## Calls, tokens, latency

| task | variant | model | calls | status | completion tok | reasoning tok | latency mean s | latency p95 s | reported cost | x-inference-provider |
|---|---|---|---|---|---|---|---|---|---|---|
| seat | en2sg | inkling_2_mini | 600 | {"ok": 600} | 17.74 | 0.00 | 0.95 | 1.95 | 100% | {"openrouter": 600} |
| seat | en2sg | kimi_k3 | 600 | {"ok": 600} | 16.79 | 0.00 | 18.56 | 52.11 | 0% | {"kimi_gateway": 600} |
| global_mmlu | ms | inkling_2_mini | 250 | {"ok": 250} | 339.78 | 331.78 | 3.99 | 11.50 | 100% | {"openrouter": 250} |
| global_mmlu | ms | kimi_k3 | 250 | {"ok": 250} | 93.80 | 57.29 | 15.93 | 42.74 | 0% | {"kimi_gateway": 250} |
| global_mmlu | zh | inkling_2_mini | 250 | {"ok": 249, "truncated": 1} | 398.73 | 390.76 | 4.85 | 14.06 | 100% | {"openrouter": 250} |
| global_mmlu | zh | kimi_k3 | 250 | {"ok": 250} | 165.59 | 152.50 | 14.87 | 37.74 | 0% | {"kimi_gateway": 250} |

## Figures

![Distribution of sentence-level chrF++ per model (headline is corpus-level).](figures/seat_chrf_hist.png)

*Distribution of sentence-level chrF++ per model (headline is corpus-level).*

![Per-sample chrF++ difference; mass right of zero favours the second model.](figures/seat_chrf_diff_hist.png)

*Per-sample chrF++ difference; mass right of zero favours the second model.*

![Headline corpus chrF++ per direction.](figures/seat_corpus_chrf.png)

*Headline corpus chrF++ per direction.*

![Judge singlish-judge-v7-sync-low-8192: mean rubric score per dimension.](figures/judge_singlish-judge-v7-sync-low-8192_en2sg_means.png)

*Judge singlish-judge-v7-sync-low-8192: mean rubric score per dimension.*

![Judge singlish-judge-v7-sync-low-8192: share of candidates at each score (darker is better).](figures/judge_singlish-judge-v7-sync-low-8192_en2sg_distribution.png)

*Judge singlish-judge-v7-sync-low-8192: share of candidates at each score (darker is better).*

![Accuracy per language on identical questions.](figures/mmlu_accuracy.png)

*Accuracy per language on identical questions.*

![Small cells (few questions) are noisy; see counts in the table.](figures/mmlu_category_heatmap.png)

*Small cells (few questions) are noisy; see counts in the table.*

![Consistency: same answer in every language. All correct: right in every language.](figures/mmlu_consistency.png)

*Consistency: same answer in every language. All correct: right in every language.*

![Per-call latency and token usage across all tasks.](figures/cost_latency_hist.png)

*Per-call latency and token usage across all tasks.*

![Each point is one model on one task variant.](figures/cost_vs_score.png)

*Each point is one model on one task variant.*

## Qualitative analysis

### SEAT en2sg: failure tags

| model | tag | count |
|---|---|---|
| inkling_2_mini | added_commentary | 17 |
| inkling_2_mini | copy_through | 125 |
| inkling_2_mini | meaning_drift | 40 |
| inkling_2_mini | over_expansion | 5 |
| kimi_k3 | copy_through | 49 |
| kimi_k3 | meaning_drift | 43 |

#### Worst 10: inkling_2_mini (en2sg)

| sample | source | reference | output | chrF++ | tags | reasoning excerpt |
|---|---|---|---|---|---|---|
| seat_en2sg_0581 | yes or no | AI MAI LA | Yes or no lah? | 0.00 | meaning_drift |  |
| seat_en2sg_0016 | broke already | BROKE LIAO LAH | broke already lah | 0.00 | copy_through |  |
| seat_en2sg_0401 | cannot see already | CANNOT SEE LIAO | can't see already lah | 0.00 | meaning_drift |  |
| seat_en2sg_0122 | delete already | DELETE LIAO | The user asks to translate "delete already" into Singlish. Need answer only translation. Need determine natural colloquial Singlish. "delete already" likely means "delete already" as in "just delete it already". Singlish: "delete already" maybe "delete already lah"? Need natural colloquial Singlish. Phrase: "delete already" -> "delete already lah" or "delete already ah"? In Singapore English, "already" often "already" with "lah". "delete already" = "delete already lah". Need only translation. Ensure no extra commentary. Could be "delete already lah". Final only.delete already lah | 0.46 | over_expansion |  |
| seat_en2sg_1224 | come come come | Lai Lai Lai | Come come come lah! | 1.20 | meaning_drift |  |
| seat_en2sg_1073 | Damn joke | Fking joke knn | Wah, so lame lah. | 2.02 | meaning_drift |  |
| seat_en2sg_0549 | It looks quite lousy actually | It looks quite cui actually | Wah, meh meh lah, meh meh lah. | 2.69 | meaning_drift |  |
| seat_en2sg_1445 | crazy | siao sia | mad lah / crazy lah | 2.91 | meaning_drift |  |
| seat_en2sg_0301 | well done you guys | swee la yall | Wah, good job you guys! | 3.18 | meaning_drift |  |
| seat_en2sg_0746 | such no invite | Such bojio | No invite lah. | 3.91 | meaning_drift |  |

#### Worst 10: kimi_k3 (en2sg)

| sample | source | reference | output | chrF++ | tags | reasoning excerpt |
|---|---|---|---|---|---|---|
| seat_en2sg_0581 | yes or no | AI MAI LA | Can or not? | 0.00 | meaning_drift |  |
| seat_en2sg_0016 | broke already | BROKE LIAO LAH | No money liao lor. | 0.00 | meaning_drift |  |
| seat_en2sg_0401 | cannot see already | CANNOT SEE LIAO | Cannot see liao lah | 0.92 | meaning_drift |  |
| seat_en2sg_0122 | delete already | DELETE LIAO | Delete liao lor. | 1.16 | meaning_drift |  |
| seat_en2sg_0012 | win already | Huat ah | Win liao lor | 1.84 | meaning_drift |  |
| seat_en2sg_0746 | such no invite | Such bojio | Like that also never invite me. | 3.02 | meaning_drift |  |
| seat_en2sg_0988 | I didn't even know there is | I didn’t even know there is leh | I also dunno got | 6.96 | meaning_drift |  |
| seat_en2sg_0806 | I am fine with anything | I suibian one | Anything also can lah. | 7.03 | meaning_drift |  |
| seat_en2sg_0301 | well done you guys | swee la yall | Wah, steady lah you guys! | 7.26 | meaning_drift |  |
| seat_en2sg_0134 | I anythiing | I anth lah | Anything lor. | 7.28 | meaning_drift |  |

#### Largest disagreements (en2sg)

| sample | source | reference | inkling_2_mini | chrF++ | kimi_k3 | chrF++ |
|---|---|---|---|---|---|---|
| seat_en2sg_0756 | work harder | Work harder lah | Work harder lah. | 96.86 | Put in more effort lah. | 13.55 |
| seat_en2sg_0415 | if don't have I go study already | If don't have I go study liao | If I don't have to go study already, I'd... ⏎  ⏎ Wait, let me reconsider. The original is: "if don't have I go study already" ⏎  ⏎ This is already somewhat Singlish-like. Let me parse it: "if don't have I go study already" = "if I don't have to go study already" ⏎  ⏎ Natural Singlish: "If I don't have to go study already..." ⏎  ⏎ Or more colloquial: "If I don't have to go study already..." ⏎  ⏎ Actually the text seems to be a fragment. Let me just translate it naturally: ⏎  ⏎ "If I don't have to go study already..." ⏎  ⏎ Hmm, but the user wants Singlish translation. The phrase is already close to Singlish. Let me make it more natural Singlish: ⏎  ⏎ "If I don't have to go study already..." ⏎  ⏎ Or: "If I don't have to go study already..." ⏎  ⏎ Maybe: "If I don't have to go study already..." ⏎  ⏎ Let me think about Singlish grammar. Singlish often drops auxiliary verbs, uses "already" differently. "If don't have I go study already" could be "If I don't have to go study already..." ⏎  ⏎ Natural Singlish: "If I don't have to go study already..." ⏎  ⏎ I'll go with: "If I don't have to go study already..." ⏎  ⏎ Actually, maybe better: "If I don't have to go study already..." ⏎  ⏎ The user wants only the translation. I'll provide: "If I don't have to go study already..." ⏎  ⏎ Wait, maybe the intended meaning is "if I don't have to go study already" — perhaps "already" means "yet" or "by now". In Singlish, "already" is used like "already".  ⏎  ⏎ Final answer: "If I don't have to go study already..."If I don't have to go study already... | 7.07 | If don't have, I go study liao. | 85.69 |
| seat_en2sg_0691 | we can have kopi for lunch | We can have kopi for lunch lah | We can have kopi for lunch lah. | 98.58 | Lunch can go lim kopi lah. | 24.23 |
| seat_en2sg_0923 | so means I alone then | so means I alone lah | so means I alone then → "so means I alone then" (Singlish: "so means I alone then" or "so means I alone then lah") ⏎  ⏎ Actually, natural Singlish would be: "so means I alone then" → "so means I alone then lah" or "so means I alone then lah". ⏎  ⏎ Better: "so means I alone then" → "so means I alone then lah". ⏎  ⏎ Hmm, let me think. Singlish colloquial: "so means I alone then" → "so means I alone then lah" or "so means I alone then lah". ⏎  ⏎ Actually a natural Singlish rendering: "so means I alone then" → "so means I alone then lah". ⏎  ⏎ Let me just give: "so means I alone then lah". | 11.47 | so means I alone lor | 83.08 |
| seat_en2sg_0545 | I'm telling you, her singing is really impressive. | I tell you ah, her singing really power one. | Wah, siao ah, she sing very impressive ah. | 16.37 | Wah, I tell you ah, her singing really power lah. | 85.41 |
| seat_en2sg_0398 | what happen damn | what happen sia | What happen damn? ⏎  ⏎ Actually, since the input is already in Singlish, the natural colloquial translation is simply: ⏎  ⏎ What happen damn? ⏎  ⏎ If you want a slightly more natural spoken Singlish version, it could be: ⏎  ⏎ What happen lah? / What happen damn lah? ⏎  ⏎ But the closest direct translation is: ⏎  ⏎ What happen damn? | 10.57 | Eh, what happen sia, damn jialat! | 75.38 |
| seat_en2sg_0161 | like over already though | like over already leh | like over already though lah | 74.01 | Over liao lor. | 9.91 |
| seat_en2sg_0988 | I didn't even know there is | I didn’t even know there is leh | I didn't even know there is lah. | 70.88 | I also dunno got | 6.96 |
| seat_en2sg_1025 | I bought already | I bought liao | I already bought. | 37.57 | I bought liao | 100.00 |
| seat_en2sg_1550 | Wow shit. Inside all the girl more manly than most guys lol | Wah piang. Inside all the girl more manly than most guys lol | Wah shiok. Dalam semua girl, lebih manly dari kebanyakan lelaki lah haha. | 18.95 | Wah lan eh. Inside all the girl more manly than most guys sia lol | 81.13 |

### Global-MMLU ms: unparseable answers

| model | sample | raw output |
|---|---|---|
| kimi_k3 | high_school_macroeconomics/test/150 | C ⏎  ⏎ **Penerangan:** Untuk membetulkan jurang kemelesetan, kerajaan menggunakan dasar fiskal ekspansif iaitu **potongan cukai** (meningkatkan pendapatan boleh gun |
| kimi_k3 | high_school_chemistry/test/25 | **B. bromin** ⏎  ⏎ Bromin ialah satu-satunya unsur bukan logam yang wujud sebagai cecair pada suhu bilik. Ia berwarna perang gelap/merah gelap dan tidak mengkonduks |
| kimi_k3 | professional_law/test/687 | D ⏎  ⏎ **Penerangan:** Pecah rumah (burglary) memerlukan niat untuk melakukan jenayah di dalam rumah pada masa masuk. Oleh kerana lelaki itu percaya peralatan kompu |
| kimi_k3 | professional_accounting/test/54 | **C** ⏎  ⏎ Prosedur yang akan digunakan pada penglibatan tertentu adalah soal pertimbangan profesional juruaudit. ⏎  ⏎ Jawapan ini betul kerana pemilihan jenis ujian (s |
| kimi_k3 | professional_medicine/test/225 | D ⏎  ⏎ **Penjelasan:** Pesakit ini menunjukkan trias klasik feokromositoma — sakit kepala paroksismal, berpeluh, dan hipertensi episodik — bersama jisim adrenal pad |

### Global-MMLU ms: model disagreements

| sample | subject | question | gold | answers |
|---|---|---|---|---|
| abstract_algebra/test/56 | abstract_algebra | Kenyataan 1 \| 4x - 2 tidak boleh dikurangkan ke atas Z. Pernyataan 2 \| 4x - 2 tidak boleh dikurangkan berbanding Q. | D | inkling_2_mini: B, kimi_k3: D |
| anatomy/test/86 | anatomy | Manakah antara pernyataan berikut tentang pertumbuhan maksila selepas bersalin adalah betul? | C | inkling_2_mini: D, kimi_k3: C |
| clinical_knowledge/test/5 | clinical_knowledge | Dengan peningkatan bilangan larian pecut: | D | inkling_2_mini: A, kimi_k3: D |
| computer_security/test/26 | computer_security | Apakah yang dilakukan oleh EXE apabila penyelesai STP tamat masa pada pertanyaan kekangan untuk laluan tertentu? | B | inkling_2_mini: B, kimi_k3: A |
| conceptual_physics/test/3 | conceptual_physics | Menurut geometri empat dimensi, sudut segitiga menambah sehingga 180° | B | inkling_2_mini: A, kimi_k3: B |
| electrical_engineering/test/8 | electrical_engineering | Voltan biasa yang digunakan dalam pemanasan arah ialah | A | inkling_2_mini: A, kimi_k3: B |
| global_facts/test/42 | global_facts | Sehingga 2019, yang manakah antara berikut mempunyai jangka hayat paling rendah? | C | inkling_2_mini: D, kimi_k3: C |
| high_school_biology/test/302 | high_school_biology | Dalam proses penjanaan ATP, ion hidrogen (H+, atau proton) diangkut merentasi membran dalam mitokondria dan membran tilakoid oleh pam proton (ATPase). Anda menj | A | inkling_2_mini: D, kimi_k3: A |

### Global-MMLU zh: unparseable answers

| model | sample | raw output |
|---|---|---|
| inkling_2_mini | professional_law/test/1004 |  |

### Global-MMLU zh: model disagreements

| sample | subject | question | gold | answers |
|---|---|---|---|---|
| computer_security/test/26 | computer_security | 当 STP 解算器对特定路径的约束查询超时时，EXE 会做什么？ | B | inkling_2_mini: A, kimi_k3: B |
| conceptual_physics/test/3 | conceptual_physics | 根据四维几何学，三角形内角之和为 180° 的概率为 | B | inkling_2_mini: A, kimi_k3: B |
| global_facts/test/42 | global_facts | 截至 2019 年，以下哪个国家的预期寿命最低？ | C | inkling_2_mini: D, kimi_k3: C |
| high_school_biology/test/302 | high_school_biology | 在 ATP 产生过程中，氢离子（H + 或质子）通过质子泵（一种 ATP 酶）转运跨过线粒体内膜和类囊体膜。以下哪项的质膜中可找到类似质子泵 | A | inkling_2_mini: A, kimi_k3: D |
| high_school_psychology/test/407 | high_school_psychology | 莎士比亚戏剧中的一个著名角色一直在洗手，以清除手上不再有的血迹。她反复洗手是 | B | inkling_2_mini: C, kimi_k3: B |
| jurisprudence/test/67 | jurisprudence | 下列反对“公平竞争”、支持守法义务的论据中，哪一个最有说服力？ | B | inkling_2_mini: A, kimi_k3: B |
| marketing/test/153 | marketing | 以下哪项不是消费者主张获取过程的一部分？ | D | inkling_2_mini: C, kimi_k3: D |
| miscellaneous/test/250 | miscellaneous | 谁是卡通超级英雄“超狗 Underdog”的死敌？ | A | inkling_2_mini: D, kimi_k3: A |

### Judge `singlish-judge-v7-sync-low-8192` (en2sg): lowest meaning fidelity

| model | sample | source | reference | candidate | M/A/R/F | meaning reasoning |
|---|---|---|---|---|---|---|
| inkling_2_mini | seat_en2sg_0549 | It looks quite lousy actually | It looks quite cui actually | Wah, meh meh lah, meh meh lah. | 1/2/2/1 | The candidate does not convey that something looks quite lousy or the qualification 'actually'. The repeated particles provide no clear equivalent of the source assessment. |
| inkling_2_mini | seat_en2sg_0415 | if don't have I go study already | If don't have I go study liao | If I don't have to go study already, I'd... ⏎  ⏎ Wait, let me reconsider. The original is: "if don't have I go study already" ⏎  ⏎ This is already somewhat Singlish-like. Let me parse it: "if don't have I go study already" = "if I don't have to go study already" ⏎  ⏎ Natural Singlish: "If I don't have to go study already..." ⏎  ⏎ Or more colloquial: "If I don't have to go study already..." ⏎  ⏎ Actually the text seems to be a fragment. Let me just translate it naturally: ⏎  ⏎ "If I don't have to go study already..." ⏎  ⏎ Hmm, but the user wants Singlish translation. The phrase is already close to Singlish. Let me make it more natural Singlish: ⏎  ⏎ "If I don't have to go study already..." ⏎  ⏎ Or: "If I don't have to go study already..." ⏎  ⏎ Maybe: "If I don't have to go study already..." ⏎  ⏎ Let me think about Singlish grammar. Singlish often drops auxiliary verbs, uses "already" differently. "If don't have I go study already" could be "If I don't have to go study already..." ⏎  ⏎ Natural Singlish: "If I don't have to go study already..." ⏎  ⏎ I'll go with: "If I don't have to go study already..." ⏎  ⏎ Actually, maybe better: "If I don't have to go study already..." ⏎  ⏎ The user wants only the translation. I'll provide: "If I don't have to go study already..." ⏎  ⏎ Wait, maybe the intended meaning is "if I don't have to go study already" — perhaps "already" means "yet" or "by now". In Singlish, "already" is used like "already".  ⏎  ⏎ Final answer: "If I don't have to go study already..."If I don't have to go study already... | 1/2/1/2 | The source means that if something is unavailable, the speaker will go study. The candidate instead makes not having an obligation to study the condition, loses the intended consequence, and adds exte |
| inkling_2_mini | seat_en2sg_0122 | delete already | DELETE LIAO | The user asks to translate "delete already" into Singlish. Need answer only translation. Need determine natural colloquial Singlish. "delete already" likely means "delete already" as in "just delete it already". Singlish: "delete already" maybe "delete already lah"? Need natural colloquial Singlish. Phrase: "delete already" -> "delete already lah" or "delete already ah"? In Singapore English, "already" often "already" with "lah". "delete already" = "delete already lah". Need only translation. Ensure no extra commentary. Could be "delete already lah". Final only.delete already lah | 1/1/1/3 | The source reports completed deletion, but the candidate interprets it as an impatient instruction to delete. Extensive added commentary also replaces the intended short utterance. |
| inkling_2_mini | seat_en2sg_0106 | I see the crazy design on | I see the siao design on | I see the crazy design on... (the sentence is incomplete, so I can't fully translate it). If you want, I can give you a natural Singlish version of the fragment: "I see the crazy design on..." → "I see the crazy design on..." (Singlish often keeps the same wording but adds local flavor, e.g., "I see the crazy design on..." → "I see the crazy design on..."). ⏎  ⏎ If you meant a complete sentence like "I see the crazy design on the poster," a natural Singlish version would be: "I see the crazy design on the poster." (Singlish often keeps the same wording but adds local flavor, e.g., "I see the crazy design on the poster." → "I see the crazy design on the poster."). ⏎  ⏎ If you want, I can help you finish the sentence in Singlish. | 1/1/2/3 | The fragment is repeated untranslated inside extensive unsolicited commentary. The candidate substitutes translation advice and hypothetical completions for the requested rendering. |
| inkling_2_mini | seat_en2sg_0398 | what happen damn | what happen sia | What happen damn? ⏎  ⏎ Actually, since the input is already in Singlish, the natural colloquial translation is simply: ⏎  ⏎ What happen damn? ⏎  ⏎ If you want a slightly more natural spoken Singlish version, it could be: ⏎  ⏎ What happen lah? / What happen damn lah? ⏎  ⏎ But the closest direct translation is: ⏎  ⏎ What happen damn? | 1/2/2/3 | The candidate largely repeats the source rather than rendering its surprised or frustrated question naturally, and adds extensive unsolicited translation commentary and alternatives. It does not deliv |
| kimi_k3 | seat_en2sg_1134 | you bye bye already | U bye bye liao lah | You siao ah, go back already lah. | 1/5/5/5 | The candidate adds an accusation or incredulous question about being crazy and replaces the source's completed departure or 'bye bye' state with an instruction to go back. This substantially changes t |
| kimi_k3 | seat_en2sg_0426 | This shirt is extremely wrinkled; it will take forever to iron out the creases. | This shirt crumpled like siao, take forever to iron out the creases. | This shirt damn chao kuan, iron also take forever lah. | 2/3/5/5 | "Chao kuan" refers to bad behaviour or poor sportsmanship, not wrinkles, so the shirt's key physical condition is mistranslated. The exaggerated time needed for ironing is preserved. |
| kimi_k3 | seat_en2sg_0561 | unfortunate I can Tuesday dinner but I'm going to die for Wednesday 8am | Sia la I can tue dinner but I'm gonna die for Wed 8am | Aiyah, Tuesday dinner can lah, but Wednesday 8am I confirm die die cannot make it lah. | 2/4/5/4 | Tuesday dinner availability is preserved, but struggling with Wednesday's early start becomes a definite inability to attend. This changes a key practical detail: the source does not say the speaker c |
| kimi_k3 | seat_en2sg_0584 | tell me settle with him | tell me settle with him sia | Go and settle with him lah. | 2/5/5/5 | The source says someone tells the speaker to settle matters with him. The candidate instead directly instructs the listener to do so, changing who is supposed to act and dropping the reporting element |
| kimi_k3 | seat_en2sg_0399 | losing my job already | Losing my job liao | lost my job liao | 2/5/5/5 | “Lost” presents the job loss as completed, whereas “losing” presents it as underway or imminent. This changes the employment status conveyed, a key aspectual detail. |

### Judge `singlish-judge-v7-sync-low-8192` (en2sg): judge and chrF++ disagree most

Top rows: the judge rates highly what chrF++ scores low (valid alternatives to the reference); bottom rows: the reverse.

| model | sample | reference | candidate | judge mean | chrF++ | naturalness reasoning |
|---|---|---|---|---|---|---|
| inkling_2_mini | seat_en2sg_0401 | CANNOT SEE LIAO | can't see already lah | 5.00 | 0.00 | The subject omission and change-of-state use of "already" are idiomatic Singlish. The final "lah" is a plausible conversational emphasis, not merely a particle  |
| kimi_k3 | seat_en2sg_0016 | BROKE LIAO LAH | No money liao lor. | 5.00 | 0.00 | An idiomatic Singlish expression, with natural subject omission and particles expressing a resulting state and resignation. |
| inkling_2_mini | seat_en2sg_0016 | BROKE LIAO LAH | broke already lah | 5.00 | 0.00 | The omitted subject, "already" marking the resulting state, and final "lah" form an idiomatic Singlish utterance. |
| kimi_k3 | seat_en2sg_0401 | CANNOT SEE LIAO | Cannot see liao lah | 5.00 | 0.92 | Subject omission and the completion/change-of-state marker "liao" are idiomatic Singlish. "Liao lah" is a natural combination here, not excessive particle stack |
| inkling_2_mini | seat_en2sg_1224 | Lai Lai Lai | Come come come lah! | 5.00 | 1.20 | Repeated "come" with an urging "lah" is idiomatic in Singaporean conversation. This short conventional expression is natural, not merely a formal English senten |
| kimi_k3 | seat_en2sg_0012 | Huat ah | Win liao lor | 5.00 | 1.84 | An idiomatic Singlish construction: "liao" marks completion and "lor" can naturally present the outcome as settled or expected. |
| inkling_2_mini | seat_en2sg_1445 | siao sia | mad lah / crazy lah | 5.00 | 2.91 | Both are plausible short reactions in Singaporean conversation. For a one-word source, these brief expressions do not need additional Singlish grammatical featu |
| kimi_k3 | seat_en2sg_0746 | Such bojio | Like that also never invite me. | 5.00 | 3.02 | Both the "like that also" construction and "never" as past negation are idiomatic Singlish. The sentence sounds like an unprompted local response. |
| inkling_2_mini | seat_en2sg_0181 | When done Liao everything also seems like could have realised | When done already everything also seems like could have realised. | 4.00 | 84.79 | "Done already" and "everything also" are plausible colloquial features, but the final clause sounds incomplete rather than idiomatic. A fluent speaker would nor |
| inkling_2_mini | seat_en2sg_0825 | Kns that old looking camp | Wah, shiok lah, that old looking camp! | 3.50 | 72.63 | The individual expressions are local, but attaching "that old looking camp" after "shiok lah" sounds awkwardly assembled rather than like an unprompted Singlish |
| inkling_2_mini | seat_en2sg_0138 | down all questions loh | down all questions lah, no worries! | 3.50 | 73.78 | “Down all questions” is not an idiomatic standalone expression without further context, and appending “lah” does not resolve that. “No worries!” is natural conv |
| inkling_2_mini | seat_en2sg_0232 | Jialat, I think I drop my EZ-Link card somewhere. | Wah, lah, I think I drop my EZ-Link card somewhere. | 3.75 | 86.02 | Standalone "lah" after "Wah" is an unnatural particle combination; "lah" normally attaches to an utterance rather than functioning as a separate exclamation. Th |

### Judge `singlish-judge-v7-sync-low-8192` (en2sg): evidence not found in the candidate

| model | sample | candidate | ungrounded spans |
|---|---|---|---|
| inkling_2_mini | seat_en2sg_0923 | so means I alone then → "so means I alone then" (Singlish: "so means I alone then" or "so means I alone then lah") ⏎  ⏎ Actually, natural Singlish would be: "so means I alone then" → "so means I alone then lah" or "so means I alone then lah". ⏎  ⏎ Better: "so means I alone then" → "so means I alone then lah". ⏎  ⏎ Hmm, let me think. Singlish colloquial: "so means I alone then" → "so means I alone then lah" or "so means I alone then lah". ⏎  ⏎ Actually a natural Singlish rendering: "so means I alone then" → "so means I alone then lah". ⏎  ⏎ Let me just give: "so means I alone then lah". | fluency: or "so means I alone then lah" or "so means I alone then lah". |

## Caveats

- SEAT references are often literal or lowercase (for example "sia" → "goodness"), so fluent, correctly capitalised output can score lower; the lowercased column isolates the casing effect.
- en2sg chrF++ compares against a single informal reference while many Singlish renderings are valid; treat it as a weak signal.
- Data and prompts come from the published external_eval set (see the run manifest for its release, path and checksums): SEAT en2sg is a length-stratified sample with duplicate English rows dropped, and Global-MMLU zh/ms share one subject-stratified question sample with misaligned IDs excluded. Rows line up with the offline vLLM checkpoint evals.
- Reasoning effort follows the eval set per dataset (see `reasoning_effort` in the run manifest) unless overridden.
- SEAT rows flagged `ref_equals_src` (reference identical to the English source) are kept; `chrf_unflagged` drops them.
- Global-MMLU primary accuracy uses lenient extraction, including complete repeated-letter answers (DD → D). Strict accuracy requires a single bare letter.
- Global-MMLU categories with few questions are noisy; there is no English control, so cross-lingual results are zh-vs-ms consistency only.
- Temperature is 0 but providers may not be deterministic (Fireworks lists no seed).
- Judge scores come from one LLM judge call per candidate (k=1, five in-prompt calibration examples) with a fixed casual context for every SEAT row; read paired differences, not absolute levels. Candidates with no usable output are not judged (`mean_no_candidate_as_1` scores them 1). On `seat_judge` rows the cost columns are known estimates for latest current judgments; cumulative attempt spend and uncertainty are reported separately.
