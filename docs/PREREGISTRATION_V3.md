# Pre-Registration — V3 Multilingual Translation-Budget Allocation Study (`val24`)

**Frozen on:** 2026-12-20 (before any validation-split model inference or label joining).
**Scope:** XHotpotQA `xhotpotqa_v1_1_audited`, Hub revision `1d29e7918cf1acc045726c70fddba82371833090`,
**validation split only** (2 shards, 7,405 rows, SHA-256 verified against `data/manifest.json`).
Train-split experiments (`pilot01`, `dev338`) are prior exploratory work and are NOT used to
evaluate the confirmatory hypotheses below, except where explicitly stated for method training.

## 1. Motivation

V2 (`dev338`, n=338, English questions only) established that under a fixed MT budget the
answer-bearing paragraph is far more valuable to translate than the bridge paragraph, and that
translating only the two gold paragraphs beats translating everything. V3 tests whether these
laws generalise across the 24 question languages of XHotpotQA and adds three new allocation
dimensions that only exist when the question itself is not English:

1. **Question-side vs. evidence-side translation** (is translating the question to English a
   cheap substitute or a complement for translating evidence?).
2. **Target-language alignment** (translate evidence into English, or into the question language?).
3. **Translation granularity and interference** (title / gold sentence / whole paragraph;
   translated-distractor dose-response).

## 2. Frozen data and sample

- Eligibility (`infer()` from `prepare.py`, unchanged): `question_type == 'bridge'`,
  `answer_language == question_language`, exactly two distinct supporting paragraphs,
  both non-English, and `source_answer` occurs in exactly one supporting source sentence
  (unique-span proxy for `answer_doc`; the other paragraph is `bridge_doc`).
- Validation eligible pool: **4,558** rows (all 24 question languages; 4,350 non-English-question +
  208 English-question). The full pool is recorded in `runs/val24/audit.json`.
- Pre-registered confirmatory sample: **n = 960** = 40 rows per question language × 24 languages,
  selected deterministically by `sha256("val24/<SEED>/<id>")` ordering within each language
  (SEED = 20261219). No outcome-dependent selection.
- Method-development split: `runs/train24/` = 40 rows per non-English question language (23 × 40 =
  **920**) sampled identically from the remaining train-split eligible pool (9,289 non-English
  eligible rows). `pilot01` + `dev338` (386 English-question train rows) are also available for
  training. **Validation rows are never used for training, feature selection, or threshold tuning.**

## 3. Frozen policies (primary reader Qwen2.5-1.5B-Instruct; core subset on secondary readers)

Translation channels:
- `_en`: translate non-English candidate units into English (`eng_Latn`, NLLB-200-distilled-600M,
  greedy, identical decoding config as V2).
- `_q`: translate candidate units into the question language L (skip units already in L; for L=en
  identical to `_en`).
- `q_en`: translate the question into English (non-English questions only; for L=en it is a no-op).

| Policy | Category | Unit selection / channel |
|---|---|---|
| `none` | control | 0 units |
| `all_en` | ceiling | all non-English paragraphs → EN |
| `all_q` | ceiling | all paragraphs not already in L → L |
| `oracle_bridge_en` | oracle | `bridge_doc` → EN |
| `oracle_answer_en` | oracle | `answer_doc` → EN |
| `oracle_both_en` | oracle | `bridge_doc` + `answer_doc` → EN |
| `oracle_answer_q` | oracle | `answer_doc` → L |
| `oracle_both_q` | oracle | `bridge_doc` + `answer_doc` → L |
| `q_en` | query-side | question → EN only |
| `q_en_oracle_answer_en` | query+evidence | question → EN + `answer_doc` → EN |
| `q_en_oracle_both_en` | query+evidence | question → EN + both gold → EN |
| `oracle_answer_sent_en` | granularity | gold supporting sentence(s) of `answer_doc` → EN |
| `oracle_answer_title_en` | granularity | title of `answer_doc` → EN |
| `oracle_both_sents_en` | granularity | gold supporting sentence(s) of both docs → EN |
| `oracle_both_plus_dist1_en` | interference | both gold + top-1 E5-ranked non-gold non-EN distractor → EN |
| `oracle_both_plus_dist3_en` | interference | both gold + top-3 E5-ranked distractors → EN |
| `all_minus_gold_en` | interference | all non-EN paragraphs except the two gold docs → EN |
| `random_tok_answer_en` | token-matched | random unit subset matching `oracle_answer_en` source tokens |
| `random_tok_bridge_en` | token-matched | random unit subset matching `oracle_bridge_en` source tokens |
| `random_2p` | random | random 2 non-EN paragraphs → EN |
| `pred_script_top2` | deployable baseline | script-prior E5 top-2 → EN |
| `pred_2hop_dyn` | deployable baseline | dynamic 2-hop E5 (V2) → EN |
| `pred_ent_script_2hop` | deployable baseline | explicit bridge-entity + script-prior 2-hop (V2) → EN |
| `luar_uncert_script2` | LUAR baseline (evaluation-time) | uncertainty gate → `pred_script_top2` else `none`; thresholds frozen on `pilot01` |
| `pred_ra_alloc` | **proposed method** | role+language-aware budget allocator trained ONLY on train split (`train24` + `pilot01`/`dev338`); frozen before validation evaluation |

Secondary readers: `qwen7b_4bit` (Qwen2.5-7B-Instruct 4-bit NF4), `qwen3b_4bit` (Qwen2.5-3B-Instruct
4-bit NF4), `mistral7b_4bit` (Mistral-7B-Instruct-v0.3 4-bit NF4) run the **core subset**:
`none, all_en, all_q, oracle_bridge_en, oracle_answer_en, oracle_both_en, oracle_answer_q,
oracle_both_q, q_en, oracle_answer_sent_en, oracle_both_plus_dist1_en, random_tok_answer_en,
random_2p, pred_script_top2, pred_ent_script_2hop, pred_ra_alloc` (16 policies).

Reader prompt: English-question rows use the identical V2 prompt; non-English-question rows use a
language-aware prompt instructing the reader to answer in the same language as the question.
Decoding is unchanged (greedy, max_new_tokens=96). Support sentence IDs are language-independent.

## 4. Hypotheses (two-sided unless stated)

- **H1 Role asymmetry (generality).** `oracle_answer_en` − `oracle_bridge_en` > 0 in Answer F1 at
  matched MT budget, across the 24-language sample; and `oracle_answer_en` > `random_tok_answer_en`
  while `oracle_bridge_en` shows no reliable advantage over `random_tok_bridge_en`.
- **H2 Over-translation interference.** `oracle_both_en` − `all_en` > 0; `oracle_both_en` −
  `oracle_both_plus_dist{k}_en` > 0 for k∈{1,3}; `all_minus_gold_en` − `none` ≤ 0.
- **H3 Target-language alignment.** For non-English questions, `oracle_answer_q` vs
  `oracle_answer_en` (and `oracle_both_q` vs `oracle_both_en`) differ; the direction and magnitude
  are pre-registered as an open question, stratified by question-language script (Latin vs non-Latin).
- **H4 Query-side translation.** `q_en` − `none` ≥ 0; `q_en_oracle_answer_en` − `oracle_answer_en`
  tests substitutability/complementarity of query translation under the same evidence budget.
- **H5 Granularity.** `oracle_answer_sent_en` recovers a substantial fraction of
  `oracle_answer_en` gain at a fraction of its MT tokens; `oracle_answer_title_en` alone is weaker.
- **H6 Cross-scale / cross-family.** H1–H5 directions replicate on 3B, 7B-4bit (Qwen) and
  Mistral-7B-4bit; effect magnitudes shrink as reader scale increases.
- **H7 Proposed method.** `pred_ra_alloc` beats `random_2p`, `pred_script_top2`, `pred_ent_script_2hop`,
  `luar_uncert_script2` and `q_en` in Answer F1 per MT source token on the held-out validation
  sample, at every evaluated reader scale, without touching validation labels during development.

## 5. Primary and secondary outcomes, statistics

- **Primary:** Answer F1 (multilingual-aware HotpotQA F1: NFKC + casefold; strip Unicode punctuation;
  strip English articles only for `en`; whitespace tokens for spaced scripts, character-level tokens
  for `zh`, `ja`, `th`). Secondary: Answer EM, Support F1, Joint F1, MT source tokens, wall-clock ms,
  parse-ok rate.
- Paired bootstrap 95% CI (10,000 resamples) and two-sided sign-flip permutation p-values for all
  pre-registered contrasts; Holm–Bonferroni correction within each hypothesis family (H1–H5, H6).
- Stratification: question-language script (Latin vs non-Latin), question language (24), answer-doc
  script, gold doc language == question language vs not, reader scale.
- Sensitivity: `accepted`-only subset (excluding `quarantined`), parse-ok-only subset.
- The `dev338`/`pilot01` English-question results are reported as prior exploratory replication,
  not as part of the confirmatory test.

## 6. Deviation policy

Any change after this file is frozen is recorded in `RESEARCH_LOG_V3.md` with timestamp and reason,
and labelled exploratory in the paper.
