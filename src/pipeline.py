
"""
Paper 1 - FEMA Retrieval Evaluation Pipeline

Runs:
    1. Hybrid-RRF baseline
    2. Sparse IKO retrieval
    3. Full IKO V2 retrieval

Evaluates:
    - Hit Rate
    - Mean Reciprocal Rank (MRR)
    - Complete Evidence
    - Chunk Recall
    - Evidence Completeness Score (ECS)

Exports results to CSV.

Important:
    This pipeline evaluates the supplied benchmark.
    Development and held-out evaluations must remain separate.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import time

import pandas as pd

from src.config import PROJECT_ROOT

from src.loaders import (
    development_questions,
    development_mapping,
    development_dependency,
)

from src.experiments import (
    run_hybrid_experiment,
    run_sparse_iko_experiment,
    run_full_iko_experiment,
)

from src.evaluation import (
    evaluate_retrieval_method_v2,
    summarize_retrieval_metrics_v2,
)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "results"

METHODS = {
    "Hybrid-RRF": run_hybrid_experiment,
    "Sparse-IKO": run_sparse_iko_experiment,
    "Full-IKO-V2": run_full_iko_experiment,
}

DEFAULT_K_VALUES = (1, 3, 5, 10)


# ---------------------------------------------------------
# Validate benchmark
# ---------------------------------------------------------

def validate_benchmark(questions, mapping):
    """
    Validate required columns and question-to-evidence links.
    """

    question_columns = {
        "question_id",
        "question",
        "document",
    }

    mapping_columns = {
        "question_id",
        "gold_chunk_id",
    }

    missing_questions = (
        question_columns - set(questions.columns)
    )

    missing_mapping = (
        mapping_columns - set(mapping.columns)
    )

    if missing_questions:
        raise ValueError(
            f"Missing question columns: {missing_questions}"
        )

    if missing_mapping:
        raise ValueError(
            f"Missing mapping columns: {missing_mapping}"
        )

    if questions.empty:
        raise ValueError("The benchmark has no questions.")

    if mapping.empty:
        raise ValueError("The gold mapping is empty.")

    if questions["question_id"].isna().any():
        raise ValueError("Question IDs cannot be missing.")

    if questions["question_id"].duplicated().any():
        raise ValueError("Duplicate question IDs detected.")

    if mapping["gold_chunk_id"].isna().any():
        raise ValueError(
            "Gold chunk IDs cannot be missing in this "
            "answerable-question evaluation."
        )

    question_ids = set(
        questions["question_id"].astype(str)
    )

    mapped_ids = set(
        mapping["question_id"].astype(str)
    )

    missing_gold = question_ids - mapped_ids

    if missing_gold:
        raise ValueError(
            f"Questions without gold mappings: "
            f"{sorted(missing_gold)}"
        )

    return True


# ---------------------------------------------------------
# Prepare output directory
# ---------------------------------------------------------

def prepare_output_directory(output_dir=None):
    """
    Create and return the results directory.
    """

    if output_dir is None:
        output_dir = RESULTS_DIR

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir


# ---------------------------------------------------------
# Run one method
# ---------------------------------------------------------

def run_single_method(
    method_name,
    questions,
    mapping,
    k_values=DEFAULT_K_VALUES,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
):
    """
    Run one retrieval method and evaluate its results.
    """

    if method_name not in METHODS:
        raise ValueError(
            f"Unknown method: {method_name}. "
            f"Available methods: {list(METHODS)}"
        )

    validate_benchmark(questions, mapping)

    if top_k < max(k_values):
        raise ValueError(
            "top_k must be >= the largest evaluation k."
        )

    retrieval_runner = METHODS[method_name]

    print(f"\nRunning {method_name} ...")

    start_time = time.perf_counter()

    results = retrieval_runner(
        questions=questions,
        top_k=top_k,
        candidate_k=candidate_k,
        rrf_constant=rrf_constant,
    )

    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    question_ids = (
        questions["question_id"]
        .astype(str)
        .tolist()
    )

    metrics = evaluate_retrieval_method_v2(
        results=results,
        mapping=mapping,
        question_ids=question_ids,
        k_values=k_values,
    )

    summary = summarize_retrieval_metrics_v2(
        metrics=metrics,
        method_name=method_name,
    )

    summary["TotalRuntimeSeconds"] = elapsed_seconds

    summary["MeanRuntimePerQuestionSeconds"] = (
        elapsed_seconds / len(question_ids)
    )

    print(
        f"Completed {method_name}: "
        f"{elapsed_seconds:.2f} seconds"
    )

    return {
        "results": results,
        "metrics": metrics,
        "summary": summary,
        "runtime_seconds": elapsed_seconds,
    }


# ---------------------------------------------------------
# Multi-chunk question identification
# ---------------------------------------------------------

def get_multichunk_question_ids(mapping):
    """
    Identify questions requiring more than one distinct
    gold chunk.

    This is a chunk-count-based subset, not a substitute
    for manually validated dependency classifications.
    """

    counts = (
        mapping.groupby("question_id")["gold_chunk_id"]
        .nunique()
    )

    return counts[
        counts > 1
    ].index.astype(str).tolist()


# ---------------------------------------------------------
# Run complete evaluation
# ---------------------------------------------------------

def run_full_evaluation_pipeline(
    questions=None,
    mapping=None,
    dependency=None,
    output_dir=None,
    benchmark_name="development",
    methods=None,
    k_values=DEFAULT_K_VALUES,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
    save_results=True,
):
    """
    Execute all selected retrieval experiments.

    Default benchmark:
        FEMA development benchmark.

    Returns:
        Dictionary containing retrieval results,
        per-question metrics, summary tables,
        and runtime information.
    """

    if questions is None:
        questions = development_questions

    if mapping is None:
        mapping = development_mapping

    if dependency is None and benchmark_name == "development":
        dependency = development_dependency

    if methods is None:
        methods = list(METHODS.keys())

    k_values = tuple(sorted(set(k_values)))

    if not k_values or min(k_values) < 1:
        raise ValueError(
            "k_values must contain positive integers."
        )

    validate_benchmark(questions, mapping)

    output_dir = prepare_output_directory(
        output_dir
    )

    # Keep different benchmarks in different folders.
    run_dir = output_dir / benchmark_name

    if save_results:
        run_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    print("=" * 65)
    print("FEMA RETRIEVAL EVALUATION PIPELINE")
    print("=" * 65)
    print(f"Benchmark: {benchmark_name}")
    print(f"Questions: {len(questions)}")
    print(f"Methods: {', '.join(methods)}")
    print(f"Evaluation k: {k_values}")
    print("=" * 65)

    all_outputs = {}
    summaries = []
    multichunk_summaries = []
    runtime_rows = []

    multichunk_ids = get_multichunk_question_ids(
        mapping
    )

    for method_name in methods:

        output = run_single_method(
            method_name=method_name,
            questions=questions,
            mapping=mapping,
            k_values=k_values,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_constant=rrf_constant,
        )

        all_outputs[method_name] = output

        summaries.append(
            output["summary"]
        )

        runtime_rows.append({
            "Method": method_name,
            "Benchmark": benchmark_name,
            "Questions": len(questions),
            "TotalRuntimeSeconds":
                output["runtime_seconds"],
            "MeanRuntimePerQuestionSeconds":
                output["runtime_seconds"] / len(questions),
        })

        if multichunk_ids:

            multi_summary = (
                summarize_retrieval_metrics_v2(
                    metrics=output["metrics"],
                    method_name=method_name,
                    question_subset=multichunk_ids,
                )
            )

            multichunk_summaries.append(
                multi_summary
            )

        if save_results:

            safe_name = (
                method_name.lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            output["results"].to_csv(
                run_dir / f"{safe_name}_results.csv",
                index=False,
            )

            output["metrics"].to_csv(
                run_dir / f"{safe_name}_metrics.csv",
                index=False,
            )

            output["summary"].to_csv(
                run_dir / f"{safe_name}_summary.csv",
                index=False,
            )

    # -----------------------------------------------------
    # Combined tables
    # -----------------------------------------------------

    overall_summary = pd.concat(
        summaries,
        ignore_index=True,
    )

    if multichunk_summaries:

        multichunk_summary = pd.concat(
            multichunk_summaries,
            ignore_index=True,
        )

    else:
        multichunk_summary = pd.DataFrame()

    runtime_summary = pd.DataFrame(
        runtime_rows
    )

    # -----------------------------------------------------
    # Export
    # -----------------------------------------------------

    if save_results:

        overall_summary.to_csv(
            run_dir / "overall_comparison.csv",
            index=False,
        )

        multichunk_summary.to_csv(
            run_dir / "multichunk_comparison.csv",
            index=False,
        )

        runtime_summary.to_csv(
            run_dir / "runtime_comparison.csv",
            index=False,
        )

        metadata = {
            "benchmark": benchmark_name,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "number_of_questions": len(questions),
            "number_of_multichunk_questions":
                len(multichunk_ids),
            "methods": methods,
            "k_values": list(k_values),
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_constant": rrf_constant,
            "note": (
                "Elapsed times include retrieval runner "
                "execution and are not isolated model "
                "inference latency."
            ),
        }

        with open(
            run_dir / "run_metadata.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=2,
            )

        print("\nResults saved to:")
        print(run_dir)

    print("\nEvaluation completed.")

    return {
        "benchmark": benchmark_name,
        "methods": all_outputs,
        "overall_summary": overall_summary,
        "multichunk_summary": multichunk_summary,
        "runtime_summary": runtime_summary,
        "multichunk_question_ids": multichunk_ids,
        "output_directory": run_dir,
    }


# ---------------------------------------------------------
# Convenience function: development evaluation
# ---------------------------------------------------------

def run_development_pipeline(
    save_results=True
):
    """
    Run the complete development benchmark.
    """

    return run_full_evaluation_pipeline(
        questions=development_questions,
        mapping=development_mapping,
        dependency=development_dependency,
        benchmark_name="development",
        save_results=save_results,
    )
