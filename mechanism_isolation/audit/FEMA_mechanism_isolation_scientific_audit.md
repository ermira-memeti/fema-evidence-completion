# FEMA mechanism-isolation: independent scientific audit

**Source:** `mechanism_isolation.zip` uploaded 31 October 2026. Analyses independently recomputed from its stored CSV files. This report does not imply a fresh execution of the full retrieval pipeline.

## Scope and verification

- 16 configurations of four toggles E (expanded sparse retrieval), C (concept scoring/eligibility), A (adjacency), and R (references).
- 24 development and 24 held-out questions, from three FEMA policy forms. Results evaluated at k=5; rankings include ten passages per question/configuration.
- The 16 configurations give 3,840 held-out ranked passage rows and 384 held-out question-configuration results; these are **not 384 independent questions**.
- All 192/192 legacy-equivalent top-ten rankings match in each split (development and held-out); all 192/192 corresponding rankings match saved notebook 04 in each split. This verifies internal continuity with notebook 04, not the unrecovered original frozen configuration hash.
- All summary ECS and Complete Evidence values agree with the underlying question-level metrics; no missing ranking positions or duplicate chunk IDs within a question/configuration were found.
- Ground-truth annotations are explicitly **provisional; human adjudication pending**. The frozen development configuration is **reconstructed**, not independently hash-validated.

## Full held-out results (sorted by ECS@5)

| Configuration | Complete Evidence@5 | ECS@5 | Hit@5 |
|---|---:|---:|---:|
| `E0_C0_A1_R0` | 62.50% | 76.25% | 87.50% |
| `E0_C1_A1_R0` | 62.50% | 75.42% | 87.50% |
| `E1_C0_A1_R0` | 58.33% | 74.17% | 87.50% |
| `E1_C1_A1_R0` | 58.33% | 73.33% | 87.50% |
| `E0_C0_A1_R1` | 54.17% | 72.08% | 87.50% |
| `E0_C1_A1_R1` | 58.33% | 71.25% | 83.33% |
| `E1_C1_A1_R1` | 58.33% | 71.25% | 83.33% |
| `E1_C0_A1_R1` | 54.17% | 70.00% | 83.33% |
| `E0_C1_A0_R0` | 50.00% | 66.74% | 83.33% |
| `E1_C1_A0_R0` | 50.00% | 66.74% | 83.33% |
| `E0_C0_A0_R0` | 45.83% | 64.65% | 83.33% |
| `E1_C0_A0_R0` | 45.83% | 64.65% | 83.33% |
| `E0_C1_A0_R1` | 45.83% | 63.61% | 83.33% |
| `E1_C1_A0_R1` | 45.83% | 63.61% | 83.33% |
| `E0_C0_A0_R1` | 41.67% | 63.61% | 87.50% |
| `E1_C0_A0_R1` | 41.67% | 63.61% | 87.50% |

The original Hybrid-RRF corresponds to `E0_C0_A0_R0`. Full IKO is `E1_C1_A1_R1`. The observed highest performing configuration is adjacency-only `E0_C0_A1_R0`.

## Paired comparisons

| Comparison | Complete Evidence difference (pp) | ECS difference (pp) | ECS 95% bootstrap CI (pp) | ECS wins/losses/ties | Unadjusted sign p |
|---|---:|---:|---:|---:|---:|
| Adjacency vs Hybrid-RRF | +16.67 | +11.60 | [2.08, 21.25] | 8/1/15 | 0.0391 |
| Adjacency vs Full IKO | +4.17 | +5.00 | [-7.50, 15.42] | 5/1/18 | 0.2188 |
| Full IKO vs Hybrid-RRF | +12.50 | +6.60 | [-2.08, 15.28] | 5/1/18 | 0.2188 |

- Adjacency-only completes 15/24 held-out questions, versus Hybrid-RRF 11/24 and Full IKO 14/24.
- Relative to Hybrid-RRF, adjacency-only improves ECS for 8 questions, worsens it for 1, ties for 15. Its unadjusted sign p=0.0391 is **not confirmatory** after consideration of the many inspected configurations.
- The 4 added complete cases versus Hybrid-RRF and 0 regressions yield an exploratory exact paired binary p=0.125 (two-sided McNemar/binomial analogue).
- Adjacency-only versus Full IKO: five ECS gains and one loss, unadjusted sign p=0.2188; not a statistically established superiority claim.

## Average factorial toggle effects over eight context settings

| Toggle | Mean Complete Evidence effect (pp) | Mean ECS effect (pp) | ECS bootstrap CI (pp) | Raw sign p | Holm adjusted p (4) |
|---|---:|---:|---:|---:|---:|
| E | -1.04 | -0.78 | [-2.08, 0.00] | 0.5000 | 0.7500 |
| C | +3.12 | +0.36 | [-5.10, 8.07] | 0.3750 | 0.7500 |
| A | +12.50 | +8.32 | [0.76, 16.22] | 0.0386 | 0.1543 |
| R | -4.17 | -2.86 | [-5.73, -0.52] | 0.0625 | 0.1875 |

The per-question factorial effect averages the eight ON-minus-OFF contrasts under the other three fixed binary toggles. The statistical sampling unit is the **question** (n=24), not every contrast as an independent replication. None of four average-effect sign tests is significant after Holm adjustment. The 32 individual conditional contrasts likewise do not survive the provided Holm adjustment.

## By-policy heterogeneity: adjacency-only versus baseline

| Policy form | N | Baseline ECS@5 | Adjacency ECS@5 | Difference (pp) | Baseline complete | Adjacency complete |
|---|---:|---:|---:|---:|---:|---:|
| Dwelling | 8 | 55.21% | 75.00% | +19.79 | 2/8 | 5/8 |
| General Property | 8 | 68.75% | 81.25% | +12.50 | 5/8 | 6/8 |
| RCBAP | 8 | 70.00% | 72.50% | +2.50 | 4/8 | 4/8 |

The gains differ by policy form. The RCBAP group exhibits only a small mean gain and a substantial counterexample: `HO-RCBAP-Q-MC-07` has ECS@5 of 0.50 under Hybrid-RRF, 0.00 with adjacency-only, and 1.00 under Full IKO. This demonstrates why the best aggregate configuration should not be presumed uniformly better.

## Development-versus-held-out behavior

- **Hybrid-RRF**: development ECS@5 85.42%; held-out ECS@5 64.65%. Development Complete Evidence@5 79.17%; held-out 45.83%.
- **Adjacency-only**: development ECS@5 78.47%; held-out ECS@5 76.25%. Development Complete Evidence@5 75.00%; held-out 62.50%.
- **Full IKO**: development ECS@5 78.82%; held-out ECS@5 71.25%. Development Complete Evidence@5 75.00%; held-out 58.33%.

Adjacency-only is worse than baseline on the development sample but better on the held-out sample. Do not describe its held-out advantage as independently replicated on development, or infer cross-corpus generalization.

## Mechanism validity and limitations

1. **Expansion-only inactivity by design.** `E1_C0_A0_R0` produces the same top-ten rankings as baseline: with C=A=R off, the eligibility gate prevents promotion of expanded-BM25 candidates. Thus this experiment does **not** constitute a standalone evaluation of expanded-BM25 retrieval. It isolates the role of an expanded sparse branch within a gated evidence-completion method.
2. **C still bundles functions.** The concept switch changes companion-concept matching, direct-question concept scores, and candidate eligibility. It is independent of E in this notebook, but it does not isolate *pure graph concept-dependency weights* from concept-based gating and direct-concept matching.
3. **R is not intrinsically detrimental.** Turning on reference links changes the candidate set, admissibility and ranking competition; a negative average effect under this particular fixed weighting should not be generalized to all cross-reference retrieval designs.
4. **Text duplicates.** Exactly one held-out question, `HO-GP-Q-MC-04`, has two top-five passages with identical normalized text, across all eight adjacency-enabled configurations. This raises evidence-diversity concerns. A deduplication sensitivity test is advisable for all 16 configurations (the earlier eight-configuration sensitivity audit is separate).
5. **Small provisional benchmark.** N=24 held-out questions, 8 per policy form. Human adjudication has not been completed. Because 16 models were examined on the held-out set, choosing the top observed model and reporting its unadjusted p-value creates selection bias. Subsequent confirmation requires fresh questions or a separately pre-registered validation set.
6. **Exact original frozen file not recovered.** Both code-level legacy equivalence and saved notebook-04 comparisons passed, but the original experimental JSON `configuration_sha256` is not independently verified. Keep that limitation explicit.

## Recommended next steps before manuscript integration

1. Preserve the full 16-configuration dataset and its `experiment_manifest.json` unchanged in `results/mechanism_isolation/`. Put this audit in `results/mechanism_isolation/audit/`.
2. Complete human adjudication of the 24 held-out evidence mappings, especially all questions where adjacency and Full IKO disagree, and rerun the exact same frozen configuration scoring.
3. Report all 16 configurations, the four average factorial effects with corrected p-values, and policy-form stratification. Describe findings as **post-hoc exploratory** and avoid claiming statistically proven superiority.
4. Add an explicitly separate sparse BM25 expansion-only control outside the gated method if the paper makes a claim about expansion itself. Optionally separate concept *eligibility* from concept *scoring* in an additional sensitivity experiment.
5. Audit exact-text duplicates and evidence diversity for all 16 configurations. Do not alter existing rankings retroactively to hide repeated passages.
6. If proposing adjacency-only as a new preferred method, evaluate that choice on additional independently annotated questions or a new policy collection; do not present selection among 16 on this held-out set as confirmatory.
