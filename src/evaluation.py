import pandas as pd
import numpy as np

def summarize_retrieval_metrics_v2(
    metrics,
    method_name,
    question_subset=None
):
    working = metrics.copy()

    if question_subset is not None:

        working = working[
            working["question_id"]
            .isin(question_subset)
        ].copy()

    summary_rows = []

    for k in sorted(
        working["k"].unique()
    ):

        subset = working[
            working["k"] == k
        ]

        summary_rows.append({
            "Method": method_name,
            "k": int(k),

            "Questions":
                subset["question_id"].nunique(),

            "Hit":
                subset["hit"].mean(),

            "MRR":
                subset["reciprocal_rank"].mean(),

            "CompleteEvidence":
                subset["complete_evidence"].mean(),

            "ChunkRecall":
                subset["chunk_recall"].mean(),

            "ECS":
                subset["ecs"].mean()
        })

    return pd.DataFrame(summary_rows)
    

def evaluate_retrieval_method_v2(
    results,
    mapping,
    question_ids,
    k_values=(1, 3, 5, 10)
):
    metric_rows = []

    results = results.copy()
    mapping = mapping.copy()

    results["question_id"] = results["question_id"].astype(str)
    results["chunk_id"] = results["chunk_id"].astype(str)
    results["rank"] = pd.to_numeric(
        results["rank"],
        errors="raise"
    ).astype(int)

    mapping["question_id"] = mapping["question_id"].astype(str)
    mapping["gold_chunk_id"] = mapping["gold_chunk_id"].astype(str)

    for question_id in question_ids:

        required = mapping[
            mapping["question_id"] == question_id
        ].copy()

        if required.empty:
            raise ValueError(
                f"No gold mapping exists for {question_id}."
            )

        required_chunks = set(
            required["gold_chunk_id"]
            .dropna()
            .astype(str)
        )

        total_evidence_units = len(required)

        for k in k_values:

            retrieved = results[
                (results["question_id"] == question_id)
                &
                (results["rank"] <= k)
            ]

            retrieved_chunks = set(
                retrieved["chunk_id"]
                .dropna()
                .astype(str)
            )

            found_chunks = (
                required_chunks
                & retrieved_chunks
            )

            hit = int(
                len(found_chunks) > 0
            )

            complete_evidence = int(
                required_chunks.issubset(
                    retrieved_chunks
                )
            )

            gold_rows = retrieved[
                retrieved["chunk_id"].isin(
                    required_chunks
                )
            ]

            if not gold_rows.empty:
                first_gold_rank = int(
                    gold_rows["rank"].min()
                )
                reciprocal_rank = 1.0 / first_gold_rank
            else:
                first_gold_rank = np.nan
                reciprocal_rank = 0.0

            chunk_recall = (
                len(found_chunks)
                / len(required_chunks)
            )

            retrieved_evidence_units = (
                required["gold_chunk_id"]
                .isin(retrieved_chunks)
                .sum()
            )

            ecs = (
                retrieved_evidence_units
                / total_evidence_units
            )

            metric_rows.append({
                "question_id": question_id,
                "k": int(k),
                "required_gold_chunks": len(required_chunks),
                "required_evidence_units": total_evidence_units,
                "retrieved_gold_chunks": len(found_chunks),
                "retrieved_evidence_units": int(
                    retrieved_evidence_units
                ),
                "hit": hit,
                "complete_evidence": complete_evidence,
                "first_gold_rank": first_gold_rank,
                "reciprocal_rank": reciprocal_rank,
                "chunk_recall": chunk_recall,
                "ecs": ecs
            })

    return pd.DataFrame(metric_rows)


def safe_numeric(value):
    """
    Convert a stored rank or score into float.
    Missing and invalid values become NaN.
    """

    try:
        if pd.isna(value):
            return np.nan

        return float(value)

    except (TypeError, ValueError):
        return np.nan


def count_matched_companions(value):
    """
    Count companion concepts stored as:
    'exception | exclusion'
    """

    if value is None:
        return 0

    try:
        if pd.isna(value):
            return 0
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text or text.lower() == "nan":
        return 0

    concepts = [
        part.strip()
        for part in text.split("|")
        if (
            part.strip()
            and part.strip().lower() != "nan"
        )
    ]

    return len(set(concepts))


def evaluate_gate_candidate(candidate):
    """
    Decide whether one ontology companion is strong enough
    to replace the fifth Hybrid-RRF result.

    Rule A — structural near-miss:
        - same-page adjacency;
        - explicit policy cross-reference;
        - already ranked at most 6 by both baseline and
          sparse IKO retrieval;
        - completion score >= 0.65.

    Rule B — strong semantic dependency:
        - adjacency or explicit reference link;
        - at least two matched companion concepts;
        - completion score >= 0.75.
    """

    reason = str(
        candidate.get(
            "completion_reason",
            ""
        )
    ).lower()

    completion_score = safe_numeric(
        candidate.get(
            "completion_score",
            np.nan
        )
    )

    baseline_rank = safe_numeric(
        candidate.get(
            "baseline_rank",
            np.nan
        )
    )

    sparse_rank = safe_numeric(
        candidate.get(
            "sparse_iko_rank",
            np.nan
        )
    )

    companion_count = (
        count_matched_companions(
            candidate.get(
                "matched_companion_concepts",
                ""
            )
        )
    )

    has_adjacency = (
        "adjacent to" in reason
    )

    has_reference_link = (
        "explicitly reference-linked from"
        in reason
    )

    structural_near_miss = (
        has_adjacency
        and has_reference_link
        and not np.isnan(baseline_rank)
        and baseline_rank <= 6
        and not np.isnan(sparse_rank)
        and sparse_rank <= 6
        and not np.isnan(completion_score)
        and completion_score >= 0.65
    )

    strong_dependency = (
        (
            has_adjacency
            or has_reference_link
        )
        and companion_count >= 2
        and not np.isnan(completion_score)
        and completion_score >= 0.75
    )

    if structural_near_miss:
        gate_rule = (
            "STRUCTURAL_NEAR_MISS"
        )

    elif strong_dependency:
        gate_rule = (
            "STRONG_DEPENDENCY"
        )

    else:
        gate_rule = (
            "REJECTED"
        )

    return {
        "accepted": (
            structural_near_miss
            or strong_dependency
        ),

        "gate_rule": gate_rule,

        "completion_score":
            completion_score,

        "baseline_rank":
            baseline_rank,

        "sparse_rank":
            sparse_rank,

        "companion_count":
            companion_count,

        "has_adjacency":
            has_adjacency,

        "has_reference_link":
            has_reference_link
    }