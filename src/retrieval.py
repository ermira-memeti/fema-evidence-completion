import ast
import re

import numpy as np
import pandas as pd

from src.indexes import (
    model,
    corpus_embeddings,
    policy_indices,
    policy_bm25_indexes,
    tokenize,
)

from src.loaders import (
    fema_clause_chunks,
    chunk_lookup,
)

from src.ontology import (
    detect_question_concepts,
    get_weighted_companions,
)

def ensure_concept_set(value):
    """
    Convert stored concept information into a Python set.
    Works whether the value is already a set, list, or string.
    """

    if isinstance(value, set):
        return value

    if isinstance(value, (list, tuple)):
        return set(value)

    if value is None:
        return set()

    try:
        if pd.isna(value):
            return set()
    except (TypeError, ValueError):
        pass

    text = str(value).strip()

    if not text:
        return set()

    if "|" in text:
        return {
            part.strip()
            for part in text.split("|")
            if part.strip()
        }

    try:
        parsed = ast.literal_eval(text)

        if isinstance(parsed, set):
            return parsed

        if isinstance(parsed, (list, tuple)):
            return set(parsed)

    except (ValueError, SyntaxError):
        pass

    return {text}

# ============================================================
# IKO V2: Original adjacency and reference indexing
# ============================================================

def normalize_policy_reference(reference):
    """
    Normalize policy-reference text so differently formatted
    occurrences can be matched.
    """
    reference = str(reference)
    reference = reference.replace("—", " ")
    reference = reference.replace("–", " ")
    reference = re.sub(r"\s+", " ", reference)

    return reference.strip().lower()


def extract_policy_references(text):
    """
    Extract explicit policy concepts and cross-references
    from one FEMA clause chunk.
    """
    text = str(text)
    references = set()

    reference_patterns = [
        r"\bCoverage\s+[A-D]\b",
        r"\bIncreased\s+Cost\s+of\s+Compliance\b",
        r"\bLoss\s+Avoidance\s+Measures\b",
        r"\bReplacement\s+Cost\s+Loss\s+Settlement\b",
        r"\bActual\s+Cash\s+Value\b",
        r"\bContinuous\s+Lake\s+Flood(?:ing)?\b",
        r"\b[IVX]+\.[A-Z]\b",
        r"\b[IVX]+\.\d+\b",
        r"\b[A-Z]\.\d+\.[a-z]\b",
    ]

    for pattern in reference_patterns:
        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        for match in matches:
            normalized = normalize_policy_reference(match)

            if normalized:
                references.add(normalized)

    return references


# Normalize page and chunk-position columns
fema_clause_chunks["pdf_page"] = pd.to_numeric(
    fema_clause_chunks["pdf_page"],
    errors="raise",
).astype(int)

fema_clause_chunks["chunk_number"] = pd.to_numeric(
    fema_clause_chunks["chunk_number"],
    errors="raise",
).astype(int)


# Extract explicit references
fema_clause_chunks["policy_reference_set"] = (
    fema_clause_chunks["text"]
    .map(extract_policy_references)
)


# Rebuild lookup using the annotated corpus
chunk_lookup = fema_clause_chunks.set_index(
    "chunk_id",
    drop=False,
).copy()


# Restore concept sets
chunk_lookup["concept_set"] = (
    chunk_lookup["concepts"]
    .apply(ensure_concept_set)
)


# Build document/page/chunk-position lookup
position_to_chunk_id = {}

for _, row in fema_clause_chunks.iterrows():
    key = (
        row["document"],
        int(row["pdf_page"]),
        int(row["chunk_number"]),
    )

    position_to_chunk_id[key] = row["chunk_id"]


# Build explicit-reference index
reference_to_chunk_ids = {}

for _, row in fema_clause_chunks.iterrows():
    document = row["document"]

    for reference in row["policy_reference_set"]:
        key = (document, reference)

        reference_to_chunk_ids.setdefault(
            key, []
        ).append(row["chunk_id"])


def rank_support(rank, candidate_k):
    """
    Convert rank into a normalized support score in [0, 1].
    """

    if rank is None or pd.isna(rank):
        return 0.0

    rank = int(rank)

    if rank < 1 or rank > candidate_k:
        return 0.0

    return (
        candidate_k - rank + 1
    ) / candidate_k


def get_adjacent_chunk_ids(
    chunk_id,
    max_distance=1
):
    """
    Return previous and next chunks on the same PDF page.
    """

    if chunk_id not in chunk_lookup.index:
        return []

    row = chunk_lookup.loc[chunk_id]

    document = row["document"]
    pdf_page = int(row["pdf_page"])
    chunk_number = int(
        row["chunk_number"]
    )

    adjacent = []

    for distance in range(
        1,
        max_distance + 1
    ):

        for direction in [-1, 1]:

            candidate_number = (
                chunk_number
                + direction * distance
            )

            candidate_id = (
                position_to_chunk_id.get(
                    (
                        document,
                        pdf_page,
                        candidate_number
                    )
                )
            )

            if candidate_id is not None:
                adjacent.append(candidate_id)

    return adjacent


def get_reference_linked_chunk_ids(
    chunk_id
):
    """
    Return other chunks in the same policy that contain an
    explicit reference also appearing in the anchor chunk.
    """

    if chunk_id not in chunk_lookup.index:
        return []

    row = chunk_lookup.loc[chunk_id]

    document = row["document"]

    references = row[
        "policy_reference_set"
    ]

    linked = []

    for reference in references:

        linked.extend(
            reference_to_chunk_ids.get(
                (
                    document,
                    reference
                ),
                []
            )
        )

    # Remove anchor and duplicates while preserving order
    result = []

    seen = {chunk_id}

    for candidate_id in linked:

        if candidate_id not in seen:

            seen.add(candidate_id)
            result.append(candidate_id)

    return result
    

# ============================================================
# IKO V2: policy-scoped sparse ontology query expansion
# ============================================================

def retrieve_hybrid_scoped(
    question,
    document,
    top_k=10,
    candidate_k=50,
    rrf_constant=60
):
    """
    Retrieve chunks only from the policy document associated
    with the question.

    The method combines:
    1. BM25 lexical retrieval
    2. Dense semantic retrieval
    3. Reciprocal Rank Fusion
    """

    if document not in policy_indices:
        raise ValueError(
            f"No policy index exists for document: {document}"
        )

    global_indices = policy_indices[document]

    number_of_chunks = len(global_indices)

    candidate_k = min(
        candidate_k,
        number_of_chunks
    )

    # --------------------------------------------------------
    # BM25 ranking within the selected policy
    # --------------------------------------------------------

    local_bm25 = policy_bm25_indexes[document]

    bm25_scores = local_bm25.get_scores(
        tokenize(question)
    )

    bm25_order = np.argsort(
        bm25_scores
    )[::-1][:candidate_k]

    bm25_ranks = {
        int(local_index): rank
        for rank, local_index in enumerate(
            bm25_order,
            start=1
        )
    }

    # --------------------------------------------------------
    # Dense ranking within the selected policy
    # --------------------------------------------------------

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    document_embeddings = corpus_embeddings[
        global_indices
    ]

    dense_scores = (
        document_embeddings
        @ query_embedding
    )

    dense_order = np.argsort(
        dense_scores
    )[::-1][:candidate_k]

    dense_ranks = {
        int(local_index): rank
        for rank, local_index in enumerate(
            dense_order,
            start=1
        )
    }

    # --------------------------------------------------------
    # Reciprocal Rank Fusion
    # --------------------------------------------------------

    candidate_local_indices = sorted(
        set(bm25_ranks) |
        set(dense_ranks)
    )

    fusion_rows = []

    for local_index in candidate_local_indices:

        bm25_rank = bm25_ranks.get(
            local_index
        )

        dense_rank = dense_ranks.get(
            local_index
        )

        rrf_score = 0.0

        if bm25_rank is not None:
            rrf_score += (
                1.0 /
                (
                    rrf_constant
                    + bm25_rank
                )
            )

        if dense_rank is not None:
            rrf_score += (
                1.0 /
                (
                    rrf_constant
                    + dense_rank
                )
            )

        global_index = int(
            global_indices[local_index]
        )

        fusion_rows.append({
            "global_index": global_index,
            "rrf_score": float(rrf_score),
            "bm25_rank": (
                int(bm25_rank)
                if bm25_rank is not None
                else np.nan
            ),
            "dense_rank": (
                int(dense_rank)
                if dense_rank is not None
                else np.nan
            ),
            "bm25_score": float(
                bm25_scores[local_index]
            ),
            "dense_score": float(
                dense_scores[local_index]
            )
        })

    fused = pd.DataFrame(
        fusion_rows
    )

    fused = (
        fused
        .sort_values(
            [
                "rrf_score",
                "dense_score",
                "bm25_score",
                "global_index"
            ],
            ascending=[
                False,
                False,
                False,
                True
            ]
        )
        .head(top_k)
        .reset_index(drop=True)
    )

    selected_global_indices = (
        fused["global_index"]
        .astype(int)
        .to_numpy()
    )

    results = (
        fema_clause_chunks
        .iloc[selected_global_indices]
        .copy()
        .reset_index(drop=True)
    )

    results["rank"] = range(
        1,
        len(results) + 1
    )

    results["rrf_score"] = (
        fused["rrf_score"]
        .to_numpy()
    )

    results["bm25_rank"] = (
        fused["bm25_rank"]
        .to_numpy()
    )

    results["dense_rank"] = (
        fused["dense_rank"]
        .to_numpy()
    )

    results["bm25_score"] = (
        fused["bm25_score"]
        .to_numpy()
    )

    results["dense_score"] = (
        fused["dense_score"]
        .to_numpy()
    )

    return results[
    [
        "rank",
        "chunk_id",
        "document",
        "pdf_page",
        "text",
        "concepts",
        "rrf_score",
        "bm25_rank",
        "dense_rank",
        "bm25_score",
        "dense_score"
    ]
]

def retrieve_iko_sparse_scoped(
    question,
    expanded_query,
    expansion_terms,
    document,
    top_k=10,
    candidate_k=50,
    rrf_constant=60,
    ontology_branch_weight=0.20
):
    """
    Conservative IKO V2 retrieval.

    Branches:
    1. Original-question BM25          weight = 1.00
    2. Original-question Dense        weight = 1.00
    3. Ontology-expanded BM25         weight = 0.20

    The ontology-expanded query is never sent to the Dense
    model. If no expansion terms were detected, the third
    branch is disabled.
    """

    if document not in policy_indices:
        raise ValueError(
            f"No policy-scoped index exists for: {document}"
        )

    global_indices = policy_indices[document]

    number_of_chunks = len(global_indices)

    candidate_k = min(
        candidate_k,
        number_of_chunks
    )

    local_bm25 = policy_bm25_indexes[document]

    # --------------------------------------------------------
    # Branch 1: original-question BM25
    # --------------------------------------------------------

    original_bm25_scores = local_bm25.get_scores(
        tokenize(question)
    )

    original_bm25_order = np.argsort(
        original_bm25_scores
    )[::-1][:candidate_k]

    original_bm25_ranks = {
        int(local_index): rank
        for rank, local_index in enumerate(
            original_bm25_order,
            start=1
        )
    }

    # --------------------------------------------------------
    # Branch 2: original-question Dense retrieval
    # --------------------------------------------------------

    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    )[0]

    document_embeddings = corpus_embeddings[
        global_indices
    ]

    dense_scores = (
        document_embeddings
        @ query_embedding
    )

    dense_order = np.argsort(
        dense_scores
    )[::-1][:candidate_k]

    dense_ranks = {
        int(local_index): rank
        for rank, local_index in enumerate(
            dense_order,
            start=1
        )
    }

    # --------------------------------------------------------
    # Branch 3: ontology-expanded BM25
    # Disabled when no expansion terms were detected.
    # --------------------------------------------------------

    use_ontology_branch = (
        len(expansion_terms) > 0
        and str(expanded_query).strip()
        != str(question).strip()
    )

    if use_ontology_branch:

        ontology_bm25_scores = local_bm25.get_scores(
            tokenize(expanded_query)
        )

        ontology_bm25_order = np.argsort(
            ontology_bm25_scores
        )[::-1][:candidate_k]

        ontology_bm25_ranks = {
            int(local_index): rank
            for rank, local_index in enumerate(
                ontology_bm25_order,
                start=1
            )
        }

    else:

        ontology_bm25_scores = np.zeros(
            number_of_chunks,
            dtype=float
        )

        ontology_bm25_ranks = {}

    # --------------------------------------------------------
    # Candidate union
    # --------------------------------------------------------

    candidate_local_indices = sorted(
        set(original_bm25_ranks)
        | set(dense_ranks)
        | set(ontology_bm25_ranks)
    )

    fusion_rows = []

    for local_index in candidate_local_indices:

        original_bm25_rank = (
            original_bm25_ranks.get(local_index)
        )

        dense_rank = dense_ranks.get(
            local_index
        )

        ontology_bm25_rank = (
            ontology_bm25_ranks.get(local_index)
        )

        # Conventional Hybrid-RRF score
        base_rrf_score = 0.0

        if original_bm25_rank is not None:
            base_rrf_score += (
                1.0
                / (
                    rrf_constant
                    + original_bm25_rank
                )
            )

        if dense_rank is not None:
            base_rrf_score += (
                1.0
                / (
                    rrf_constant
                    + dense_rank
                )
            )

        # Low-weight ontology contribution
        ontology_bonus = 0.0

        if ontology_bm25_rank is not None:
            ontology_bonus = (
                ontology_branch_weight
                / (
                    rrf_constant
                    + ontology_bm25_rank
                )
            )

        final_score = (
            base_rrf_score
            + ontology_bonus
        )

        global_index = int(
            global_indices[local_index]
        )

        fusion_rows.append({
            "global_index": global_index,
            "base_rrf_score": float(
                base_rrf_score
            ),
            "ontology_bonus": float(
                ontology_bonus
            ),
            "final_score": float(
                final_score
            ),
            "original_bm25_rank": (
                int(original_bm25_rank)
                if original_bm25_rank is not None
                else np.nan
            ),
            "dense_rank": (
                int(dense_rank)
                if dense_rank is not None
                else np.nan
            ),
            "ontology_bm25_rank": (
                int(ontology_bm25_rank)
                if ontology_bm25_rank is not None
                else np.nan
            ),
            "original_bm25_score": float(
                original_bm25_scores[
                    local_index
                ]
            ),
            "dense_score": float(
                dense_scores[
                    local_index
                ]
            ),
            "ontology_bm25_score": float(
                ontology_bm25_scores[
                    local_index
                ]
            )
        })

    fused = pd.DataFrame(
        fusion_rows
    )

    fused = (
        fused
        .sort_values(
            [
                "final_score",
                "base_rrf_score",
                "dense_score",
                "original_bm25_score",
                "global_index"
            ],
            ascending=[
                False,
                False,
                False,
                False,
                True
            ]
        )
        .head(top_k)
        .reset_index(drop=True)
    )

    selected_global_indices = (
        fused["global_index"]
        .astype(int)
        .to_numpy()
    )

    results = (
        fema_clause_chunks
        .iloc[selected_global_indices]
        .copy()
        .reset_index(drop=True)
    )

    results["rank"] = range(
        1,
        len(results) + 1
    )

    for column in [
        "base_rrf_score",
        "ontology_bonus",
        "final_score",
        "original_bm25_rank",
        "dense_rank",
        "ontology_bm25_rank",
        "original_bm25_score",
        "dense_score",
        "ontology_bm25_score"
    ]:
        results[column] = (
            fused[column].to_numpy()
        )

    results["ontology_branch_used"] = (
        use_ontology_branch
    )

    return results[
        [
            "rank",
            "chunk_id",
            "document",
            "pdf_page",
            "text",
            "concepts",
            "base_rrf_score",
            "ontology_bonus",
            "final_score",
            "original_bm25_rank",
            "dense_rank",
            "ontology_bm25_rank",
            "original_bm25_score",
            "dense_score",
            "ontology_bm25_score",
            "ontology_branch_used",
        ]
    ]




def retrieve_iko_full_scoped_v2(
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
    max_added_companions=2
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

            for candidate_id in get_adjacent_chunk_ids(
                anchor_id,
                max_distance=1
            ):

                adjacent_sources.setdefault(
                    candidate_id,
                    set()
                ).add(anchor_id)

            for candidate_id in get_reference_linked_chunk_ids(
                anchor_id
            ):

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

            direct_concept_score = float(
                bool(
                    concepts.intersection(
                        detected_concepts
                    )
                )
            )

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
            eligible = (
                companion_score > 0
                or reference_score > 0
                or (
                    adjacency_score > 0
                    and direct_concept_score > 0
                )
            )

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