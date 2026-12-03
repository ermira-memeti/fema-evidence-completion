import json
from pathlib import Path

import pandas as pd

from src.loaders import development_questions

from src.ontology import (
    detect_question_concepts,
    get_weighted_companions,
)

from src.retrieval import (
    retrieve_hybrid_scoped,
    retrieve_iko_sparse_scoped,
    retrieve_iko_full_scoped_v2,
)


# The historical frozen artifact is not included in this review package.
# An authentic recovered copy must retain the expected identifier below.
FROZEN_CONFIG_PATH = Path(__file__).resolve().parent.parent / "data" / "iko_v2_selective_frozen_config.json"

EXPECTED_SHA256 = (
    "9c901428a08c2a28ae43d81788fd0322c59d38d11aabf56841c6e390475b6039"
)


def load_frozen_method():

    with open(FROZEN_CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    if config["configuration_sha256"] != EXPECTED_SHA256:
        raise ValueError("Unexpected frozen IKO V2 configuration identifier")

    return config["method_configuration"]


FROZEN_METHOD = load_frozen_method()

ONTOLOGY_EXPANSION_TERMS = FROZEN_METHOD[
    "ontology_expansion_terms"
]


def prepare_ontology_query(question):
    """
    Reproduce the original IKO V2 conservative sparse
    query expansion from Cell 43.

    Expansion terms come from weighted ontology companion
    concepts, not directly detected concepts.

    The original question is preserved.
    """

    original_question = str(question).strip()

    # Detect concepts in the original question
    detected_concepts = detect_question_concepts(
        original_question
    )

    # Retrieve the highest-weighted ontology companions
    weighted_companions = get_weighted_companions(
        detected_concepts,
        max_companions=FROZEN_METHOD[
            "maximum_question_companion_concepts"
        ],
    )

    # Original Cell 43 expansion rule
    expansion_terms = []

    for companion, weight in weighted_companions:

        term = ONTOLOGY_EXPANSION_TERMS.get(
            companion
        )

        if term is None:
            continue

        if term.lower() in original_question.lower():
            continue

        if term not in expansion_terms:
            expansion_terms.append(term)

    if expansion_terms:
        expanded_query = (
            original_question
            + " "
            + " ".join(expansion_terms)
        )
    else:
        expanded_query = original_question

    return {
        "detected_concepts": detected_concepts,
        "weighted_companions": weighted_companions,
        "expansion_terms": expansion_terms,
        "expanded_query": expanded_query,
    }


def run_experiment(
    method,
    questions=development_questions,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
):

    all_results = []

    for _, row in questions.iterrows():

        question = row["question"]
        document = row["document"]

        if method == "hybrid":

            retrieved = retrieve_hybrid_scoped(
                question=question,
                document=document,
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_constant=rrf_constant,
            )

        elif method in ("sparse_iko", "full_iko"):

            prepared = prepare_ontology_query(question)

            common_args = {
                "question": question,
                "expanded_query": prepared["expanded_query"],
                "expansion_terms": prepared["expansion_terms"],
                "document": document,
                "top_k": top_k,
                "candidate_k": candidate_k,
                "rrf_constant": rrf_constant,
                "ontology_branch_weight": FROZEN_METHOD[
                    "ontology_branch_weight"
                ],
            }

            if method == "sparse_iko":

                retrieved = retrieve_iko_sparse_scoped(
                    **common_args
                )

            else:

                retrieved = retrieve_iko_full_scoped_v2(
                    **common_args,
                    detected_concepts=prepared[
                        "detected_concepts"
                    ],
                    weighted_companions=prepared[
                        "weighted_companions"
                    ],
                )

        else:
            raise ValueError(f"Unknown retrieval method: {method}")

        retrieved = retrieved.copy()
        retrieved["question_id"] = row["question_id"]

        all_results.append(retrieved)

    return pd.concat(all_results, ignore_index=True)


def run_hybrid_experiment(
    questions=development_questions,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
):
    return run_experiment(
        "hybrid",
        questions,
        top_k,
        candidate_k,
        rrf_constant,
    )


def run_sparse_iko_experiment(
    questions=development_questions,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
):
    return run_experiment(
        "sparse_iko",
        questions,
        top_k,
        candidate_k,
        rrf_constant,
    )


def run_full_iko_experiment(
    questions=development_questions,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
):
    return run_experiment(
        "full_iko",
        questions,
        top_k,
        candidate_k,
        rrf_constant,
    )


def run_selective_iko_experiment(baseline_results, full_iko_results):
    """
    Reproduce the frozen Selective-IKO-V2 ranking from
    the original development notebook, Cell 66.
    """
    import numpy as np
    import pandas as pd
    from src.evaluation import evaluate_gate_candidate

    baseline_results = baseline_results.copy()
    full_iko_results = full_iko_results.copy()

    for df in (baseline_results, full_iko_results):
        df["question_id"] = df["question_id"].astype(str)
        df["chunk_id"] = df["chunk_id"].astype(str)
        df["rank"] = pd.to_numeric(
            df["rank"], errors="raise"
        ).astype(int)

    selective_result_rows = []
    gate_decision_rows = []

    question_ids = (
        baseline_results["question_id"]
        .drop_duplicates()
        .tolist()
    )

    for question_id in question_ids:

        baseline_question = (
            baseline_results[
                baseline_results["question_id"] == question_id
            ]
            .sort_values("rank")
            .reset_index(drop=True)
        )

        universal_question = (
            full_iko_results[
                full_iko_results["question_id"] == question_id
            ]
            .sort_values("rank")
            .reset_index(drop=True)
        )

        if len(baseline_question) < 10:
            raise ValueError(
                f"Baseline has fewer than 10 results for {question_id}."
            )

        # Preserve baseline positions 1-4
        preserved_ids = baseline_question.head(4)["chunk_id"].tolist()

        ontology_candidates = universal_question[
            universal_question["selection_type"] == "ontology_companion"
        ]

        accepted_candidates = []

        for _, candidate in ontology_candidates.iterrows():
            gate_result = evaluate_gate_candidate(candidate)

            candidate_record = candidate.to_dict()
            candidate_record.update(gate_result)

            if (
                candidate_record["accepted"]
                and candidate_record["chunk_id"] not in preserved_ids
            ):
                accepted_candidates.append(candidate_record)

        accepted_candidates = sorted(
            accepted_candidates,
            key=lambda candidate: (
                -candidate["completion_score"],
                candidate["baseline_rank"]
                if not np.isnan(candidate["baseline_rank"])
                else np.inf,
                candidate["chunk_id"],
            ),
        )

        selected_candidate = (
            accepted_candidates[0] if accepted_candidates else None
        )

        # Baseline top 4 + at most one accepted companion
        final_chunk_ids = list(preserved_ids)

        selected_chunk_id = (
            selected_candidate["chunk_id"]
            if selected_candidate is not None
            else None
        )

        if selected_chunk_id is not None:
            final_chunk_ids.append(selected_chunk_id)

        for chunk_id in baseline_question["chunk_id"]:
            if chunk_id not in final_chunk_ids:
                final_chunk_ids.append(chunk_id)

            if len(final_chunk_ids) >= 10:
                break

        final_chunk_ids = final_chunk_ids[:10]

        # Construct ranked results
        for new_rank, chunk_id in enumerate(final_chunk_ids, start=1):

            if (
                selected_candidate is not None
                and chunk_id == selected_chunk_id
            ):
                source_row = dict(selected_candidate)
                selective_source = "ontology_companion"
            else:
                baseline_match = baseline_question[
                    baseline_question["chunk_id"] == chunk_id
                ]

                if baseline_match.empty:
                    raise ValueError(
                        f"Cannot reconstruct {chunk_id} for {question_id}."
                    )

                source_row = baseline_match.iloc[0].to_dict()
                selective_source = "baseline"

            source_row["rank"] = new_rank
            source_row["selective_source"] = selective_source
            source_row["gate_applied"] = selected_candidate is not None
            source_row["gate_rule"] = (
                selected_candidate["gate_rule"]
                if selected_candidate is not None
                else "BASELINE_UNCHANGED"
            )

            selective_result_rows.append(source_row)

        # Question-level decision record
        gate_decision_rows.append({
            "question_id": question_id,
            "gate_applied": selected_candidate is not None,
            "selected_chunk_id": selected_chunk_id or "",
            "gate_rule": (
                selected_candidate["gate_rule"]
                if selected_candidate is not None
                else "BASELINE_UNCHANGED"
            ),
            "completion_score": (
                selected_candidate["completion_score"]
                if selected_candidate is not None
                else np.nan
            ),
            "baseline_rank": (
                selected_candidate["baseline_rank"]
                if selected_candidate is not None
                else np.nan
            ),
            "sparse_rank": (
                selected_candidate["sparse_rank"]
                if selected_candidate is not None
                else np.nan
            ),
            "companion_count": (
                selected_candidate["companion_count"]
                if selected_candidate is not None
                else 0
            ),
        })

    selective_results = (
        pd.DataFrame(selective_result_rows)
        .sort_values(["question_id", "rank"])
        .reset_index(drop=True)
    )

    gate_decisions = (
        pd.DataFrame(gate_decision_rows)
        .sort_values("question_id")
        .reset_index(drop=True)
    )

    # Original structural checks
    if len(selective_results) != len(question_ids) * 10:
        raise ValueError("Unexpected selective result count.")

    if not selective_results.groupby("question_id").size().eq(10).all():
        raise ValueError("Some questions do not have exactly 10 results.")

    if selective_results.duplicated(["question_id", "rank"]).any():
        raise ValueError("Duplicate ranks detected.")

    return selective_results, gate_decisions