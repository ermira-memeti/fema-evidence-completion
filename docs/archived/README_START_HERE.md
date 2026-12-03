# FEMA final data-analysis closure package

This archive contains the **complete post-hoc analysis of existing FEMA experiment outputs**; it does not modify the original retrieval notebooks, source code, rankings, or reference annotations.

## Installation into your FEMA project

Extract the archive into the **existing** `02_FEMA_REFACTORED` folder, retaining the archive's paths:

```
02_FEMA_REFACTORED/
  analysis/fema_analysis_closure.py
  analysis/fema_generate_figures_workbook.py
  analysis/fema_generate_final_report.py
  notebooks/06_FEMA_Analysis_Closure.ipynb
  results/analysis_closure/FINAL_SCIENTIFIC_ANALYSIS_REPORT.md
  results/analysis_closure/FEMA_Analysis_Closure_Editable.xlsx
  results/analysis_closure/*.csv
  results/analysis_closure/figures/*.svg
```

The original `results/mechanism_isolation` folder (from notebook 05) and original `data` and `results/heldout` must already be present. No need to rerun notebooks 01–05 to read the generated outputs.

## To reproduce the analysis (optional)

In Jupyter, open `notebooks/06_FEMA_Analysis_Closure.ipynb` and use **Restart Kernel and Run All Cells**. This recomputes all closure tables from saved rankings, performs integrity checks, and regenerates editable tables and figures in `results/analysis_closure`. It does **not** rerun embeddings or retrieval.

Alternatively, in the project root, run:

```
python analysis/fema_analysis_closure.py --project-root .
python analysis/fema_generate_figures_workbook.py
python analysis/fema_generate_final_report.py
```

Requirements: `pandas`, `numpy`, `scipy`, `matplotlib`, `openpyxl`, and Jupyter. If missing: `python -m pip install pandas numpy scipy matplotlib openpyxl notebook ipykernel`.

## Statistical and scientific cautions

- All ablations are post-hoc exploratory. Holm correction considers all 15 alternatives versus Hybrid-RRF.
- The original benchmark annotations are provisional in the stored metadata; expert confirmation is author-reported, and its scope should be documented in `EXPERT_REVIEW_PROVENANCE_TEMPLATE.md`.
- The original frozen configuration JSON remains unavailable, though saved rankings and summary outputs are internally consistent.
- The held-out sample consists of 24 multi-passage questions; 23/24 required evidence sets occur entirely on one PDF page.
- This archive does not claim cross-policy generalization, formal OWL reasoning, or downstream LLM answer quality.

## Workbook note

The main `Results` tab uses **Excel formulas** referencing the imported `QuestionMetrics` tab. Microsoft Excel recalculates these when opened; some preview apps may initially show blank formula caches. Independently computed and checked values are supplied in the `04_verified_summary_all16.csv` file.

Open `FINAL_SCIENTIFIC_ANALYSIS_REPORT.md` for the scientific narrative, tables and figure previews.
