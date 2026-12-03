# Fine-grained ablation (post-hoc exploratory)

New files: `src/retrieval_fine_ablation.py` and `notebooks/04_Fine_Grained_Ablation.ipynb`. Original files are unchanged.

Run the notebook from the project root or notebooks folder after installing the original project dependencies and initializing the retrieval resources as required by `notebooks/00_Initialization.ipynb`. The notebook tests ranking equivalence against the frozen original ablation for Hybrid-RRF, concept-only, structure-only, and Full-IKO-V2 on both splits. It writes results to `results/fine_ablation/`.

The three switches isolate concept dependencies, same-page adjacency, and explicit references. **Query expansion is part of the concept-dependency switch, not a fourth independent factor.** Isolating it requires an additional design and should not be claimed from these results.

This is a new post-hoc analysis of previously examined held-out data, not an independent confirmatory test. No new numerical results are claimed until the notebook is run and equivalence checks pass.
