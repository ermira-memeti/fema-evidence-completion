# FEMA Insurance Retrieval — Final Data-Analysis Closure Report

**Research project:** FEMA Standard Flood Insurance Policy (SFIP) multi-passage evidence retrieval  
**Source corpus:** Three FEMA policy forms, 880 indexed passages  
**Evaluations:** 24 development questions and 24 held-out questions  
**Status:** All computations and source-ranking cross-checks completed for the available dataset. The author reports external expert confirmation; its exact scope is not independently documented in the supplied materials.  
**Date:** 31 October 2026

## 1. Executive finding and readiness

The analysis of the **existing** FEMA benchmark is now complete. It covers all four original retrieval methods, the previous component ablation, all 16 mechanism combinations, development/held-out question complexity, evidence-set size, physical passage locality, policy-form heterogeneity, question-level wins and losses, top-k sensitivity, duplicate-text sensitivity, and all three existing reference-annotation scenarios. No original retrieval rankings, concepts, graph weights or gold annotations were changed.

The central empirical observation is **conditional evidence-completion benefit**: proximity-based completion is strongest on the provided held-out questions, which are deliberately multi-passage and overwhelmingly same-page. These results should **not** be presented as proof of a general cross-page, cross-policy, or all-query retrieval advantage.

## 2. Integrity of the saved evidence

- Original primary-method aggregates reproduced from 24 question-level records per method.
- All 16 mechanism configurations were independently re-evaluated from the 3,840 held-out ranked passage rows (16 methods × 24 questions × 10 ranks).
- All 16 summary metrics match the saved experiment summaries, and all saved k=1, 3, 5, 10 question-level metrics match rankings recomputed here.
- Existing notebook 05 records eight legacy-equivalent configurations matching notebook 04 on all development and held-out rankings. This is **internal reconstruction equivalence**, not proof that the missing original frozen configuration JSON or its hash was recovered.
- The ranking evaluation uses the fixed original reference mappings, not gold evidence for candidate selection.
- Analysis inputs and SHA-256 checksums are preserved in `analysis_manifest.json`.

## 3. Mentor priority: what type of multi-passage task did we actually test?

**Held-out benchmark evidence complexity:** 2 chunks: 19; 3 chunks: 2; 4 chunks: 2; 5 chunks: 1. **All 24 held-out questions require more than one distinct required passage.**

- **23/24** held-out evidence sets are fully contained on one source PDF page; **1/24** spans pages.
- **17/24** have at least one pair of required passages directly adjacent on the same PDF page (difference of one chunk position).
- The sole cross-page held-out question is **HO-DW-Q-MC-08**, with four required passages spanning pages 26 and 27. At k=5 it has ECS 0.25 with Hybrid-RRF and 0.50 with Full-IKO and adjacency-only, but none recovers the entire annotated set.
- The original question-candidate metadata marks 21/24 selected **candidate pairs** as explicitly reference-linked; this field does not establish a verified cross-reference relation for every required gold passage.

**Interpretation:** this is predominantly a *local, same-page, multi-clause evidence-completion benchmark*. It does not strongly test long-distance evidence dependencies, cross-page references, or unseen-policy transfer. The strong adjacency result is therefore consistent with benchmark construction and requires cautious external interpretation.

![Evidence locality](figures/figure_06_evidence_locality.png)

## 4. A second major discovery: development and held-out questions have different complexity

| Benchmark | Questions | Single-passage | Multi-passage | Same-page evidence sets | Cross-page evidence sets |
|---|---:|---:|---:|---:|---:|
| Development | 24 | 17 | 7 | 23 | 1 |
| Held-out | 24 | 0 | 24 | 23 | 1 |

The development benchmark has 39 evidence-unit rows corresponding to **34 distinct question-chunk requirements**; evidence-unit rows are not always one-to-one with distinct chunks. The held-out benchmark has 57 evidence-unit rows, one per required chunk within each question. Consequently, development ECS and held-out ECS should be described in terms of their respective annotation units rather than assumed to represent an identical task distribution.

| Development subset | Hybrid-RRF | Full-IKO | Adjacency only |
| --- | --- | --- | --- |
| Single required chunk (n=17) | 88.24% | 76.47% | 76.47% |
| Multiple required chunks (n=7) | 78.57% | 84.52% | 83.33% |


On development **single-passage** questions, Full-IKO and adjacency-only perform worse than Hybrid-RRF, consistent with a risk that companion promotion displaces the sole relevant item. On development **multi-passage** questions, the direction reverses: both methods show higher average ECS than Hybrid-RRF. This helps explain why the all-question development and held-out aggregates differ. The multi-question development subset contains only seven examples, so this is descriptive, not inferential evidence of an interaction.

![Development complexity effect](figures/figure_10_development_single_multi.png)

## 5. The four original retrieval methods (held-out)

| Primary method | Complete Evidence@5 | ECS@5 | Hit@5 |
| --- | --- | --- | --- |
| Hybrid-RRF | 45.83% | 64.65% | 83.33% |
| Sparse-IKO | 54.17% | 70.21% | 87.50% |
| Full-IKO-V2 | 58.33% | 71.25% | 83.33% |
| Selective-IKO-V2 | 50.00% | 66.74% | 83.33% |


Full-IKO improves Complete Evidence@5 from 11/24 (45.83%) to 14/24 (58.33%), while mean ECS increases from 64.65% to 71.25%. Sparse-IKO achieves the highest Hit@5 of the four main strategies (87.50%). These four methods belong in the main manuscript results regardless of the subsequent ablations.

## 6. Fine-grained mechanisms: main results

E = expanded sparse BM25 candidate retrieval; C = concept-based eligibility and scores; A = same-page adjacency; R = explicit cross-reference links. E-C-A-R codes below use 1=enabled and 0=disabled.

| Mechanism configuration | Complete Evidence@5 | ECS@5 |
| --- | --- | --- |
| Hybrid-RRF (0000) | 45.83% | 64.65% |
| Full-IKO-V2 (1111) | 58.33% | 71.25% |
| Concept + adjacency, no expansion (0110) | 62.50% | 75.42% |
| Adjacency only (0010) | 62.50% | 76.25% |


**Adjacency-only** achieves 15/24 complete evidence sets (62.50%), compared with 14/24 (58.33%) for Full-IKO and 11/24 (45.83%) for Hybrid-RRF. Its mean ECS@5 is **76.25%**, compared with **71.25%** and **64.65%** respectively. The observed advantages are descriptive, not proof of general superiority.

![Main evidence-recovery comparison](figures/figure_01_primary_results.png)

### All 16 configurations

| E-C-A-R | Complete Evidence@5 | ECS@5 |
| --- | --- | --- |
| E0_C0_A1_R0 | 62.50% | 76.25% |
| E0_C1_A1_R0 | 62.50% | 75.42% |
| E1_C0_A1_R0 | 58.33% | 74.17% |
| E1_C1_A1_R0 | 58.33% | 73.33% |
| E0_C0_A1_R1 | 54.17% | 72.08% |
| E1_C1_A1_R1 | 58.33% | 71.25% |
| E0_C1_A1_R1 | 58.33% | 71.25% |
| E1_C0_A1_R1 | 54.17% | 70.00% |
| E1_C1_A0_R0 | 50.00% | 66.74% |
| E0_C1_A0_R0 | 50.00% | 66.74% |
| E0_C0_A0_R0 | 45.83% | 64.65% |
| E1_C0_A0_R0 | 45.83% | 64.65% |
| E0_C1_A0_R1 | 45.83% | 63.61% |
| E0_C0_A0_R1 | 41.67% | 63.61% |
| E1_C0_A0_R1 | 41.67% | 63.61% |
| E1_C1_A0_R1 | 45.83% | 63.61% |


**Design caveat:** the four-switch experiment separates expanded sparse retrieval from the concept-completion switch, but C still bundles several processes (companion-concept scoring, direct-concept matching, and eligibility). Expanded retrieval alone cannot promote a candidate when the other switches make it ineligible. Factor contrasts therefore describe algorithm-specific switch effects and interactions, not fully independent causal effects of domain semantics.

## 7. Held-out evidence-set size and policy-form heterogeneity

| Held-out subset | Hybrid-RRF | Full-IKO | Adjacency only |
| --- | --- | --- | --- |
| Two required chunks (n=19) | 65.79% | 71.05% | 76.32% |
| Three to five required chunks (n=5) | 60.33% | 72.00% | 76.00% |


For 2-chunk questions, adjacency-only ECS@5 is 76.32% versus 65.79% for Hybrid-RRF. For 3–5-chunk questions, it is 76.00% versus 60.33%. These subsets contain only 19 and 5 questions.

| Form (n=8 each) | Hybrid-RRF | Full-IKO | Adjacency only |
| --- | --- | --- | --- |
| DW | 55.21% | 68.75% | 75.00% |
| GP | 68.75% | 68.75% | 81.25% |
| RCBAP | 70.00% | 76.25% | 72.50% |


The improvement is uneven across forms: adjacency-only adds approximately **19.79 percentage points** ECS on Dwelling, **12.50 points** on General Property, and **2.50 points** on RCBAP. With eight questions per form these are descriptive comparisons, not form-specific significance claims.

![Policy heterogeneity](figures/figure_03_policy_heterogeneity.png)

## 8. Top-k sensitivity using the same saved rankings

No new retrieval was executed. The original top-ten rankings were cut at k=1 through k=10, and gold evidence recovery was recomputed for each cutoff.

| k | Hybrid-RRF ECS@k | Full-IKO ECS@k | Adjacency ECS@k |
| --- | --- | --- | --- |
| 1 | 20.28% | 20.28% | 20.28% |
| 3 | 53.89% | 53.89% | 53.89% |
| 5 | 64.65% | 71.25% | 76.25% |
| 7 | 72.29% | 73.33% | 78.33% |
| 10 | 75.42% | 77.50% | 80.42% |


All three displayed methods have the same ECS at k=1 and k=3 because the completion methods preserve the initial three baseline results. Their main differences arise at ranks four and five, where up to two passages can be promoted. Adjacency-only remains the highest among these three at k=5 and k=10; this does not establish robustness at other k values outside the saved top-ten list.

![ECS across retrieval cutoffs](figures/figure_04_ecs_topk.png)

## 9. Paired statistical analysis and multiplicity

| Comparison | ECS mean difference | Paired improvements / declines / ties | Exact sign p | Bootstrap 95% CI |
| --- | --- | --- | --- | --- |
| Adjacency vs Hybrid-RRF | +11.60 pp | 8 / 1 / 15 | 0.0391 | [+1.88 pp, +21.25 pp] |
| Full-IKO vs Hybrid-RRF | +6.60 pp | 5 / 1 / 18 | 0.2188 | [-2.08 pp, +15.28 pp] |
| Adjacency vs Full-IKO | +5.00 pp | 5 / 1 / 18 | 0.2188 | [-7.50 pp, +15.42 pp] |


Adjacency-only vs Hybrid-RRF improves ECS for 8 questions, worsens it for 1, and ties for 15. The two-sided exact sign test is **p = 0.0391 unadjusted**, but its **Holm-adjusted p-value across the 15 mechanism configurations versus baseline is 0.5469**. Therefore the experimental suite does not provide multiplicity-adjusted evidence of superiority.

For complete-evidence success, adjacency-only gains four complete questions relative to Hybrid-RRF and loses none. The **exact paired McNemar p-value is 0.125**, not significant at a 0.05 threshold. The paired mean Complete Evidence@5 difference is +16.67 percentage points; it is a question-level descriptive difference, not an independently significant result.

The mean ECS bootstrap CIs above use **20,000 paired, question-level percentile-bootstrap replicates** and fixed, documented seeds. Sign tests consider only positive and negative non-zero paired differences. These analyses are **post-hoc exploratory**; no result should be rebranded as preregistered or confirmatory.

## 10. Question-level successes, losses, and displaced evidence

For every question and configuration, `07_candidate_promotion_and_displacement.csv` records which chunk IDs entered the top-five set, which were displaced, and whether each was a required annotated chunk. `11_promoted_passage_trace.csv` retains selection scores and generated explanations.

Examples to examine in the manuscript include:
- **HO-DW-Q-MC-06:** Hybrid-RRF ECS 0.50; adjacency-only 1.00; Full-IKO 0.50.
- **HO-RCBAP-Q-MC-07:** Hybrid-RRF ECS 0.50; adjacency-only 0.00; Full-IKO 1.00. This is a concrete caution against treating adjacency as a universally beneficial mechanism.
- **HO-DW-Q-MC-08:** the only cross-page held-out case, as noted above.

Generated `completion_reason` strings must not be treated as a ground-truth attribution of each candidate's legal necessity. They describe the algorithmic selection rationale.

![Question-level ECS changes](figures/figure_07_question_level_ecs_differences.png)

## 11. Gold-reference annotation scenarios across all 16 configurations

| Gold mapping | Hybrid-RRF | Full-IKO | Adjacency only |
| --- | --- | --- | --- |
| Stage6_original | 64.65% | 71.25% | 76.25% |
| Scenario_A_additions | 66.04% | 72.64% | 76.94% |
| Scenario_B_revision | 66.74% | 73.33% | 78.33% |


The original mapping has 57 evidence-unit rows. The existing Scenario A has 59 rows (two proposed additions); Scenario B has 58 (those additions plus one proposed removal). Retrieval rankings were **not** changed. All 16 methods were re-evaluated using each original saved scenario mapping.

Adjacency-only remains numerically above Full-IKO and Hybrid-RRF in ECS under these three particular annotation mappings. Its advantage over Hybrid-RRF is +11.60 pp under the original mapping, +10.90 pp under A, and +11.60 pp under B. This is limited scenario robustness, not general robustness to unknown annotation errors or alternative valid evidence passages.

The source project's `heldout_annotation_quality_report.csv` still contains **16 supported, 6 supported-with-qualification, and 2 incomplete** preliminary statuses, alongside pending adjudication fields. The author has reported external expert confirmation; without the expert's review protocol or decisions, this report does not silently overwrite the project's recorded annotation provenance.

![Gold-annotation sensitivity](figures/figure_08_annotation_sensitivity.png)

## 12. Duplicate content and score-tie sensitivity

Eight of the sixteen configurations return one top-five pair of passages with identical normalized text (the other eight do not). A deterministic text-level de-duplication that fills freed positions from the **saved** top-ten ranking changes neither Complete Evidence@5 nor ECS@5 for any configuration/question under the given gold mapping: **True**. This is a limited sensitivity analysis, not a redesign of the original retriever.

Earlier original-versus-reconstructed ranking verification found identical ordered top-five Hybrid-RRF results for all 24 held-out questions and identical top-five **passage sets** for all 24 Full-IKO questions. One Full-IKO question swaps two same-text chunks at positions four and five. The set-based evidence metrics therefore agree, though exact rank ordering and the unrecovered frozen configuration identifier should be documented separately.

## 13. Reproducibility, validity, and novelty boundaries

- The policy target is supplied to retrieval for each question; insurer/policy identification is **not** evaluated.
- The development and held-out samples come from the **same three FEMA forms**, so no unseen-policy validation is established.
- The implemented IKO is a **nine-concept, manually weighted, rule-based dependency graph**, not a formally axiomatized OWL/RDF ontology, and it does not perform contractual entailment or legal reasoning.
- All returned metrics concern **availability of annotated source passages**, not end-to-end LLM answer faithfulness, policy interpretation, or legal sufficiency.
- The original frozen configuration JSON is missing. The recovered experiment settings reproduce stored results at the tested cutoffs, but their original hash was not independently validated.
- The new mechanism experiments were conducted **after** earlier held-out analysis. Multiple-comparison corrections and non-confirmatory interpretation are essential.

## 14. Mentor requirements: closure matrix

| Mentor concern | Analysis completed | Manuscript implication |
|---|---|---|
| Distinguish FEMA from IKO-Auto | Yes, by endpoint and representation | Describe FEMA as multi-passage evidence-completion analysis; do not claim its concept graph is the same formal ontology as IKO-Auto |
| Multi-passage evaluation rather than first-hit only | Yes; all 24 held-out multi-passage plus 17/7 split complexity contrast | Lead with Complete Evidence@5 and ECS@5, retaining Hit@5/MRR@5 for comparison |
| Isolate concept, adjacency and references | Yes, 16 E/C/A/R conditions and explicit residual confounding caveat | Present factor effects as descriptive algorithm switch contrasts |
| Examine structural locality and distant evidence | Yes; 23 same-page vs 1 cross-page | Limit claims to mainly local clause completion; frame distant-evidence retrieval as future external validation |
| Analyze why gains and failures occur | Yes; per-question movement, displaced required chunks, representative gains/losses | Explain top-five evidence displacement and local proximity |
| Address statistical uncertainty | Yes; paired sign, exact McNemar, percentile bootstrap, Holm | No claim of confirmed superiority |
| Check annotation sensitivity and reproducibility | Yes, three frozen gold scenarios, saved-score verification, input SHA-256 | Describe source review and frozen-config limits transparently |
| Distinguish novelty from standard query expansion | Yes, by explicit mechanism contrasts and evidence-completeness endpoint | Claim methodological *evaluation* of evidence completion, not invention of graph expansion |

## 15. Data-analysis completion decision

**No additional experiment is essential to finish the quantitative analysis of the current FEMA benchmark.** The reports, CSV files, formulas, figures and a fully runnable analysis script are frozen in this package. Manuscript revision can begin **after** recording the expert confirmation's date and precise scope (particularly whether the expert checked the 24 question-to-evidence mappings and acceptable alternative passages).

What would require new data, rather than additional reanalysis, is a stronger claim about **cross-page or cross-policy retrieval**, or about **independently validated gold annotations**. Those are optional follow-up studies or documented validation activities; they cannot be inferred from the current files.

## 16. Exact output references

- `01_question_evidence_profile.csv` — 24 held-out evidence profiles and locality
- `02_topk_all_16_configurations.csv` — complete k=1..10 curves
- `03_question_config_metrics_at5.csv` — all 384 held-out question-method records
- `04_verified_summary_all16.csv` — complete method comparison
- `05_stratified_performance.csv` — form, evidence-set size, locality, adjacency and reference-flag strata
- `06_paired_tests_with_multiple_comparisons.csv` — paired effects, uncertainty and Holm corrections
- `07_candidate_promotion_and_displacement.csv` — promoted and displaced required chunks
- `08_annotation_sensitivity_question_level.csv` and `09_annotation_sensitivity_all16.csv` — scenarios A/B for all 16 methods
- `10_duplicate_text_sensitivity.csv` — within-top-ten text de-duplication
- `11_promoted_passage_trace.csv` — algorithmic selection reasons
- `12_existing_annotation_review_status.csv` — originally recorded review statuses
- `13_development_heldout_contrast.csv` — original split metric contrasts
- `14_original_four_question_metrics.csv` through `17_original_four_paired_checks.csv` — original primary methods
- `18_development_evidence_profile.csv` through `20_development_vs_heldout_benchmark_composition.csv` — development/held-out complexity
- `analysis_manifest.json` — SHA-256 provenance and integrity assertions
- `FEMA_Analysis_Closure_Editable.xlsx` — workbook with editable tabs and formula-linked main results
- `figures/*.svg` and `figures/*.png` — vector figures and preview images

**Analytical boundary:** All quantitative claims in this report are grounded in supplied saved FEMA results and processed source data. No external legal conclusion or new retrieval test is implied.
