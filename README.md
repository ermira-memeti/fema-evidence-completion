# FEMA multi-passage evidence completion — research review package

This package supports **Concept- and Structure-Guided Multi-Passage Evidence Completion for Flood Insurance Policies**. It contains the available processed data, retrieval implementation, saved rankings and analyses from the supplied project folder. It is prepared for author review before a repository release. It does not establish an existing GitHub location or a publication DOI.

## What is reproducible now

The supported quickstart recalculates the study's saved-ranking analyses. It reads the preserved corpus, reference mappings and rankings; it does not rerun dense retrieval or regenerate the corpus from PDFs. In the packaging audit, the supplied analysis program completed and its 20 CSV outputs were compared with the supplied results. The independent data audit also recovered all four primary held-out methods' reported metrics and all 16 mechanism configurations on both splits.

The corpus has 880 unique passage IDs: 306 Dwelling, 280 General Property, and 294 RCBAP. The benchmark has 24 development and 24 held-out questions, eight per form in each split. The development map contains 39 evidence rows mapping to 34 distinct question–passage requirements. The primary held-out map contains 57 evidence rows/requirements.

## Quickstart: recalculate the saved-output analyses

Use Python 3.12. The package was checked with Python 3.12.16 and the versions in `requirements-analysis.txt`. These describe the current verification environment, not the original historical environment.

From this directory:

```bash
python -m venv .venv
```

Activate the environment using your operating system's usual command, then run:

```bash
python -m pip install -r requirements-analysis.txt
python analysis/fema_analysis_closure.py --project-root . --output results/recomputed
```

For a separate metric and data-integrity check using only the Python standard library, run:

```bash
python tools/verify_data_completeness.py --project-root . --output results/recomputed/data_completeness_report.json
```

The command writes 20 CSV analysis files and an analysis manifest to `results/recomputed/`. The preserved results remain in `results/analysis_closure/`. Key outputs include:

| Output | Contents |
| --- | --- |
| `04_verified_summary_all16.csv` | Held-out summaries for the 16 configurations |
| `06_paired_tests_with_multiple_comparisons.csv` | Paired comparisons, bootstrap intervals and adjusted tests |
| `09_annotation_sensitivity_all16.csv` | Selected annotation scenarios |
| `15_original_four_verified_summary.csv` | Four primary held-out methods |
| `19_development_single_multi_performance.csv` | Development complexity strata |
| `20_development_vs_heldout_benchmark_composition.csv` | Split composition |

To inspect the full workflow interactively, use `notebooks/06_FEMA_Analysis_Closure.ipynb`. Its optional figure and workbook cells additionally require the packages in `requirements-figures.in`; those packages are separate from the core CSV quickstart. The notebook writes to `results/analysis_closure/`, so use the CLI above when you want to keep the archived outputs untouched.

## Primary data and scoring maps

| Purpose | File |
| --- | --- |
| Processed passages | `data/processed/fema_clause_chunks.csv` |
| Passages with concept labels | `data/processed/fema_clause_chunks_with_iko_concepts.csv` |
| Development questions | `data/development/fema_gold_questions.csv` |
| Development scoring map | `data/development/fema_gold_chunk_mapping_final.csv` |
| Held-out questions and review metadata | `data/heldout/heldout_multichunk_gold_final.csv` |
| **Primary held-out scoring map** | **`data/heldout/heldout_evidence_mapping_stage6.csv`** |
| Four primary held-out rankings | `results/heldout/*_top10.csv` |
| Sixteen-configuration rankings | `results/mechanism_isolation/development_rankings.csv` and `heldout_rankings.csv` |

Annotation files are operational references for reproducing the reported metrics. The raw held-out table still contains `PENDING` annotator/adjudication fields, and the development verification flags are mixed. The package does not certify independent expert annotation or systematic adjudication. Use the separate stage-6 scoring map for the main held-out results. The expert-review template is an uncompleted template, not evidence that a review occurred.

## Folder organization

| Directory | Purpose |
| --- | --- |
| `data/` | Processed corpus, questions, mappings, concept configuration and two available source-policy PDFs |
| `src/` | Retrieval, concept recognition, evaluation and experiment modules |
| `notebooks/` | Preserved development, held-out and mechanism notebooks, including stored outputs |
| `analysis/` | Saved-ranking analysis, report and figure/workbook scripts |
| `results/` | Preserved rankings, metrics, analysis results and provenance manifests |
| `docs/archived/` | Historical instructions kept for provenance; follow this README for the current package |
| `tools/` | Historical reproducibility audit utility |
| `PACKAGE_PREPARATION.json` | Included/excluded files, transformations, and source/package hashes |

## Limits of full retrieval and historical reproduction

1. **Original frozen method configuration is missing.** `src/experiments.py` expects `data/iko_v2_selective_frozen_config.json` and verifies the original configuration identifier. No substitute has been generated. The included `data/iko_fema_config.json` is the concept/recognition configuration and has a different role. Notebooks 01–03 depend on the missing method configuration.
2. **The exact General Property source PDF is absent.** Its 280 processed passages are present. The two available policy PDFs are included in `data/raw/`. Larger insurance manuals from the uploaded folder are excluded because they were not identified as the source files of the indexed three-form corpus.
3. **Historical preprocessing remains unrecorded.** The original PDF extraction, segmentation and overlap procedure has not been recovered. The processed corpus is therefore the starting point for reproducibility.
4. **The original dependency environment and model revision are unverified.** The supplied `requirements.txt` was empty. `requirements-analysis.txt` records the successful current saved-output analysis environment. `requirements-retrieval.in` is only an inferred package list; a fresh embedding/retrieval execution has not been validated.
5. **Some notebooks contain archival investigation cells.** Notebooks 00–03 include legacy-file searches and assumptions about local working directories, plus recorded errors from exploratory work. Local machine paths have been masked. They are preserved research records, not a claim that Restart-and-Run-All succeeds. Notebook 00 also references directory constants absent from `src/config.py`.
6. **The original standalone development Sparse-IKO ranking export is absent.** A summary is preserved in notebook output, but that is not a ranking file from which all per-question results can independently be recomputed. Grid configuration `1000` is not a substitute for standalone Sparse-IKO.
7. **Reconstructed settings have limited scope.** Notebooks 04 and 05 retain their recovered in-memory settings and verification outputs. They do not recover the missing original frozen configuration artifact. A complete fresh retrieval run should be tested separately before being advertised as supported.

## Preparation changes and provenance

Research annotations, passage data and ranking CSVs are preserved byte-for-byte. The analysis scripts were relocated from `results/analysis/` to `analysis/` to match the paths expected by notebook 06. In `src/experiments.py`, only the machine-specific frozen-configuration location was changed to the project-relative location above; the missing-file behavior and identifier check remain.

Notebook outputs and execution counts are preserved. Local machine/user path prefixes were masked in notebook text and in the two historical manifest location fields. Recorded hashes and numerical results in those manifests remain unchanged. Historical hashes describe the original artifacts; the preparation ledger records both original and packaged file hashes for altered files.

Caches, checkpoint copies, unused scratch notebooks, old manuscripts, large unrelated manuals and a redundant nested archive were excluded. The original uploaded archive was not modified. The preparation ledger documents every exclusion.

## Before public release

Choose the repository owner, visibility, release identifier and licensing terms. Review `LICENSE_STATUS.txt`; this package has not assigned a license. Add the final repository URL and release to the manuscript's data/code availability statement. The README should continue to distinguish saved-output analysis, retrieval re-execution and historical PDF-to-ranking reconstruction.
