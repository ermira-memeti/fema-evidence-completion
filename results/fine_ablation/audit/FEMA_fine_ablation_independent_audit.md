# Independent fine-grained ablation audit (2026-10-31)

Basis: uploaded `fine_ablation.zip`, prior original `02_FEMA_REFACTORED(4).zip`, and corrected notebook/source code. This is an output-level reproducibility and code inspection audit; it does **not** independently rerun embedding models or verify the missing frozen JSON identifier.

## Reproducibility

- Hybrid-RRF ordered top-five: 24/24; unordered top-ten: 24/24; ordered top-ten: 23/24.
- Full-IKO ordered top-five: 23/24; top-five sets: 24/24; top-ten sets: 24/24; ordered top-ten: 22/24.
- The sole ordered top-five discrepancy for Full-IKO is HO-GP-Q-MC-04: c005/c007 swap at positions 4 and 5, both with exactly the same extracted passage text. The original and reconstructed runs assign baseline ranks 15/16 to these in reverse order, propagating to completion scores 0.494/0.490.
- Complete Evidence@5 and ECS@5 depend on retrieved chunk membership, not within-top-five rank, per `src/evaluation.py`.
- The original frozen JSON identifier has not been independently validated. Do **not** claim exact bit-for-bit reproduction.

## Text duplication sensitivity

- A single question, HO-GP-Q-MC-04, has duplicate normalized text occupying two of the top-five slots in the adjacency-only, concept+adjacency, structure-only, and Full-IKO configurations. No other method-question top-five duplicates were observed.
- For that question, both required gold passages (p8::c004 and p8::c006) are already included at ranks 1-3.
- As a sensitivity analysis, deduplicate text and fill up to five passages from the saved top-ten list. This changes neither Complete Evidence@5 nor ECS@5 for any of the eight configurations. This is an offline sensitivity calculation, **not** a rerun of the retrieval algorithm.

## Mechanism isolation caveats

- All eight retrieval configurations preserve the Hybrid-RRF top three for all 24 held-out questions. The new ablation code matches the original two-switch ablation for the legacy configurations internally, as asserted by the corrected notebook.
- The `use_concept_dependencies` toggle also turns the ontology-expanded sparse BM25 candidate branch on/off. Its contrast represents a **bundled concept-guided mechanism**, not the isolated effect of a graph concept dependency alone.
- Even with concept scoring disabled, `retrieval_fine_ablation.py` can record `new companion concepts:` in `completion_reason` metadata. This appears in 4 adjacency-only selections, 4 reference-only selections, and 7 structure-only selections in held-out results. These labels do not imply an active concept score; avoid interpreting them as evidence of concept contribution. A metadata-only correction is recommended if publishing per-passage attribution.

## Exploratory factorial contrasts (24 held-out questions)

These are simple average within-question differences across the four pairs of configurations that differ by one switch, with 20,000 question-level bootstrap resamples (seed 42). They are exploratory, unadjusted for multiplicity, and do not repair the conceptual confound noted above.

| metric            | factor          |   mean_paired_effect |   bootstrap_CI95_lower |   bootstrap_CI95_upper |   questions | notes                                                                                                   |
|:------------------|:----------------|---------------------:|-----------------------:|-----------------------:|------------:|:--------------------------------------------------------------------------------------------------------|
| ecs               | concept_bundle  |              -0.0042 |                -0.0615 |                 0.0740 |          24 | exploratory factorial marginal contrast; concept bundles dependency scoring plus sparse query expansion |
| ecs               | adjacency       |               0.0858 |                 0.0083 |                 0.1649 |          24 | exploratory factorial marginal contrast                                                                 |
| ecs               | reference_links |              -0.0260 |                -0.0521 |                -0.0052 |          24 | exploratory factorial marginal contrast                                                                 |
| complete_evidence | concept_bundle  |               0.0208 |                -0.0417 |                 0.1146 |          24 | exploratory factorial marginal contrast; concept bundles dependency scoring plus sparse query expansion |
| complete_evidence | adjacency       |               0.1250 |                -0.0208 |                 0.2812 |          24 | exploratory factorial marginal contrast                                                                 |
| complete_evidence | reference_links |              -0.0417 |                -0.0938 |                 0.0000 |          24 | exploratory factorial marginal contrast                                                                 |

## Conclusions

1. The saved metrics at k=5 are robust to observed reproduction differences and one exact-text duplicate sensitivity test.
2. The best observed held-out configuration is adjacency-only (Complete Evidence@5 62.50%; ECS@5 76.25%), versus Hybrid-RRF (45.83%; 64.65%). This is exploratory with provisional annotations and only 24 held-out questions.
3. For paper-ready mechanistic attribution, label the concept switch as a bundled concept-guided branch or implement an additional experiment separating query expansion from companion-concept scoring; correct non-active concept labels in metadata.
