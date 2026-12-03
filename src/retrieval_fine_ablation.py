"""Controlled ablations of the frozen Full-IKO-V2 retrieval method.

This module intentionally imports helpers from the original src.retrieval,
leaving that module unchanged. All three switches enabled must reproduce its
chunk_id rankings exactly before interpreting ablation results.
"""

import numpy as np
import pandas as pd

from src.retrieval import (
    retrieve_hybrid_scoped, retrieve_iko_sparse_scoped,
    ensure_concept_set, get_adjacent_chunk_ids,
    get_reference_linked_chunk_ids, rank_support, chunk_lookup,
)

def retrieve_iko_full_scoped_v2_fine_ablation(
    question,
    expanded_query,
    expansion_terms,
    document,
    detected_concepts,
    weighted_companions,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
    ontology_branch_weight=0.20,
    preserve_top_n=3,
    max_added_companions=2,
    use_concept_dependencies=True,
    use_adjacency=True,
    use_reference_links=True,
):
    """
    Full conservative IKO V2 retrieval.

    Stage 1:
        Obtain the conventional policy-scoped Hybrid-RRF
        candidate ranking.

    Stage 2:
        Obtain the sparse ontology BM25 ranking.

    Stage 3:
        Preserve the first `preserve_top_n` Hybrid results.

    Stage 4:
        Add at most `max_added_companions` evidence chunks
        using:
        - ontology companion concepts;
        - same-page clause adjacency;
        - explicit policy cross-references.

    Gold evidence and gold chunk IDs are never used here.
    """

    # A controlled component ablation. All three switches True reproduces
    # the original Full-IKO-V2 implementation and rankings.
    if not use_concept_dependencies and not use_adjacency and not use_reference_links:
        return retrieve_hybrid_scoped(
            question=question, document=document, top_k=top_k,
            candidate_k=candidate_k, rrf_constant=rrf_constant,
        )

    detected_concepts = set(
        detected_concepts
    )

    weighted_companions = list(
        weighted_companions
    )

    companion_weight_map = {
        concept: float(weight)
        for concept, weight
        in weighted_companions
    }

    # --------------------------------------------------------
    # Conventional Hybrid-RRF candidate pool
    # --------------------------------------------------------

    baseline_candidates = retrieve_hybrid_scoped(
        question=question,
        document=document,
        top_k=candidate_k,
        candidate_k=candidate_k,
        rrf_constant=rrf_constant
    ).copy()

    # --------------------------------------------------------
    # Sparse ontology BM25 candidate pool
    # --------------------------------------------------------

    # Structural-only uses no ontology-expanded sparse retrieval.
    # Keep a baseline-shaped dataframe for ranking/fallback compatibility.
    if use_concept_dependencies:
        sparse_candidates = retrieve_iko_sparse_scoped(
        question=question,
        expanded_query=expanded_query,
        expansion_terms=expansion_terms,
        document=document,
        top_k=candidate_k,
        candidate_k=candidate_k,
        rrf_constant=rrf_constant,
        ontology_branch_weight=ontology_branch_weight
        ).copy()
    else:
        sparse_candidates = baseline_candidates.iloc[0:0].copy()

    baseline_rank_map = dict(
        zip(
            baseline_candidates["chunk_id"],
            baseline_candidates["rank"]
        )
    )

    sparse_rank_map = dict(
        zip(
            sparse_candidates["chunk_id"],
            sparse_candidates["rank"]
        )
    )

    # --------------------------------------------------------
    # Preserve the first Hybrid-RRF results exactly
    # --------------------------------------------------------

    preserved_ids = (
        baseline_candidates
        .head(preserve_top_n)["chunk_id"]
        .tolist()
    )

    selected_companion_ids = []

    selection_metadata = {}

    for chunk_id in preserved_ids:
        selection_metadata[chunk_id] = {
            "selection_type": "preserved_baseline",
            "completion_score": np.nan,
            "completion_reason": (
                "Preserved from the conventional Hybrid-RRF top ranking"
            ),
            "matched_companion_concepts": ""
        }

    # Companion concepts already represented by preserved chunks
    covered_companion_concepts = set()

    for chunk_id in preserved_ids:

        concepts = ensure_concept_set(
            chunk_lookup.loc[
                chunk_id,
                "concept_set"
            ]
        )

        covered_companion_concepts.update(
            concepts.intersection(
                companion_weight_map
            )
        )

    # --------------------------------------------------------
    # Iteratively add no more than two companion chunks
    # --------------------------------------------------------

    for completion_step in range(
        max_added_companions
    ):

        anchor_ids = (
            preserved_ids
            + selected_companion_ids
        )

        adjacent_sources = {}
        reference_sources = {}

        for anchor_id in anchor_ids:

            for candidate_id in (get_adjacent_chunk_ids(
                anchor_id, max_distance=1
            ) if use_adjacency else []):

                adjacent_sources.setdefault(
                    candidate_id,
                    set()
                ).add(anchor_id)

            for candidate_id in (get_reference_linked_chunk_ids(
                anchor_id
            ) if use_reference_links else []):

                reference_sources.setdefault(
                    candidate_id,
                    set()
                ).add(anchor_id)

        candidate_ids = set(
            baseline_candidates["chunk_id"]
        )

        candidate_ids.update(
            sparse_candidates["chunk_id"]
        )

        candidate_ids.update(
            adjacent_sources
        )

        candidate_ids.update(
            reference_sources
        )

        already_used = set(
            preserved_ids
            + selected_companion_ids
        )

        scored_candidates = []

        for candidate_id in candidate_ids:

            if candidate_id in already_used:
                continue

            if candidate_id not in chunk_lookup.index:
                continue

            candidate_row = chunk_lookup.loc[
                candidate_id
            ]

            if candidate_row["document"] != document:
                continue

            concepts = ensure_concept_set(
                candidate_row["concept_set"]
            )

            # Only reward companion concepts not already covered
            new_companion_matches = {
                concept: weight
                for concept, weight
                in companion_weight_map.items()
                if (
                    concept in concepts
                    and concept
                    not in covered_companion_concepts
                )
            }

            companion_score = (
                max(
                    new_companion_matches.values()
                )
                if new_companion_matches
                else 0.0
            )

            companion_score = companion_score if use_concept_dependencies else 0.0

            direct_concept_score = float(
                bool(
                    concepts.intersection(
                        detected_concepts
                    )
                )
            )

            direct_concept_score = direct_concept_score if use_concept_dependencies else 0.0

            adjacency_score = float(
                candidate_id
                in adjacent_sources
            )

            reference_score = float(
                candidate_id
                in reference_sources
            )

            baseline_support = rank_support(
                baseline_rank_map.get(
                    candidate_id
                ),
                candidate_k
            )

            sparse_support = rank_support(
                sparse_rank_map.get(
                    candidate_id
                ),
                candidate_k
            )

            # Conservative eligibility:
            # - a new companion concept, or
            # - an explicit reference link, or
            # - an adjacent clause sharing the direct question concept.
            if use_concept_dependencies:
                eligible = (
                    companion_score > 0
                    or reference_score > 0
                    or (adjacency_score > 0 and direct_concept_score > 0)
                )
            else:
                eligible = reference_score > 0 or adjacency_score > 0

            if not eligible:
                continue

            completion_score = (
                0.15 * baseline_support
                + 0.05 * sparse_support
                + 0.25 * companion_score
                + 0.30 * adjacency_score
                + 0.20 * reference_score
                + 0.05 * direct_concept_score
            )

            reasons = []

            if new_companion_matches:
                reasons.append(
                    "new companion concepts: "
                    + ", ".join(
                        sorted(
                            new_companion_matches
                        )
                    )
                )

            if adjacency_score:
                reasons.append(
                    "adjacent to "
                    + ", ".join(
                        sorted(
                            adjacent_sources[
                                candidate_id
                            ]
                        )
                    )
                )

            if reference_score:
                reasons.append(
                    "explicitly reference-linked from "
                    + ", ".join(
                        sorted(
                            reference_sources[
                                candidate_id
                            ]
                        )
                    )
                )

            if baseline_support:
                reasons.append(
                    "supported by Hybrid rank "
                    + str(
                        int(
                            baseline_rank_map[
                                candidate_id
                            ]
                        )
                    )
                )

            if sparse_support:
                reasons.append(
                    "supported by sparse IKO rank "
                    + str(
                        int(
                            sparse_rank_map[
                                candidate_id
                            ]
                        )
                    )
                )

            scored_candidates.append({
                "chunk_id": candidate_id,
                "completion_score": float(
                    completion_score
                ),
                "baseline_rank": (
                    baseline_rank_map.get(
                        candidate_id,
                        np.nan
                    )
                ),
                "sparse_rank": (
                    sparse_rank_map.get(
                        candidate_id,
                        np.nan
                    )
                ),
                "concepts": concepts,
                "new_companion_matches": set(
                    new_companion_matches
                ),
                "completion_reason": "; ".join(
                    reasons
                )
            })

        if not scored_candidates:
            break

        scored_df = pd.DataFrame(
            scored_candidates
        )

        scored_df = (
            scored_df
            .sort_values(
                [
                    "completion_score",
                    "baseline_rank",
                    "sparse_rank",
                    "chunk_id"
                ],
                ascending=[
                    False,
                    True,
                    True,
                    True
                ],
                na_position="last"
            )
            .reset_index(drop=True)
        )

        selected = scored_df.iloc[0]

        selected_id = selected[
            "chunk_id"
        ]

        selected_companion_ids.append(
            selected_id
        )

        covered_companion_concepts.update(
            selected[
                "new_companion_matches"
            ]
        )

        selection_metadata[selected_id] = {
            "selection_type": (
                "ontology_companion"
            ),
            "completion_score": float(
                selected[
                    "completion_score"
                ]
            ),
            "completion_reason": selected[
                "completion_reason"
            ],
            "matched_companion_concepts": (
                " | ".join(
                    sorted(
                        selected[
                            "new_companion_matches"
                        ]
                    )
                )
            )
        }

    # --------------------------------------------------------
    # Construct final ranking
    # --------------------------------------------------------

    final_ids = (
        preserved_ids
        + selected_companion_ids
    )

    # Fill remaining places from conventional Hybrid-RRF
    for chunk_id in baseline_candidates[
        "chunk_id"
    ]:

        if chunk_id not in final_ids:
            final_ids.append(chunk_id)

        if len(final_ids) >= top_k:
            break

    # Fallback fill from sparse IKO ranking
    if len(final_ids) < top_k:

        for chunk_id in sparse_candidates[
            "chunk_id"
        ]:

            if chunk_id not in final_ids:
                final_ids.append(chunk_id)

            if len(final_ids) >= top_k:
                break

    final_ids = final_ids[:top_k]

    # --------------------------------------------------------
    # Build final result dataframe
    # --------------------------------------------------------

    final_rows = []

    for rank, chunk_id in enumerate(
        final_ids,
        start=1
    ):

        chunk_row = chunk_lookup.loc[
            chunk_id
        ]

        metadata = selection_metadata.get(
            chunk_id,
            {
                "selection_type": (
                    "baseline_fill"
                ),
                "completion_score": np.nan,
                "completion_reason": (
                    "Filled from conventional Hybrid-RRF ranking"
                ),
                "matched_companion_concepts": ""
            }
        )

        final_rows.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "document": chunk_row[
                "document"
            ],
            "pdf_page": int(
                chunk_row[
                    "pdf_page"
                ]
            ),
            "chunk_number": int(
                chunk_row[
                    "chunk_number"
                ]
            ),
            "text": chunk_row["text"],
            "concept_set": chunk_row[
                "concept_set"
            ],
            "concepts": chunk_row[
                "concepts"
            ],
            "selection_type": metadata[
                "selection_type"
            ],
            "completion_score": metadata[
                "completion_score"
            ],
            "matched_companion_concepts": (
                metadata[
                    "matched_companion_concepts"
                ]
            ),
            "completion_reason": metadata[
                "completion_reason"
            ],
            "baseline_rank": (
                baseline_rank_map.get(
                    chunk_id,
                    np.nan
                )
            ),
            "sparse_iko_rank": (
                sparse_rank_map.get(
                    chunk_id,
                    np.nan
                )
            )
        })

    return pd.DataFrame(
        final_rows
    )