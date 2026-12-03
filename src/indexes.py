import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.loaders import (
    fema_clause_chunks,
    development_questions,
)


def tokenize(text):
    return re.findall(
        r"[a-z0-9]+(?:[-'][a-z0-9]+)?",
        str(text).lower()
    )


tokenized_corpus = [
    tokenize(t)
    for t in fema_clause_chunks.text.astype(str)
]

bm25 = BM25Okapi(tokenized_corpus)

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

corpus_embeddings = model.encode(
    fema_clause_chunks.text.astype(str).tolist(),
    batch_size=32,
    normalize_embeddings=True,
    show_progress_bar=True,
)

policy_indices = {}

policy_bm25_indexes = {}

for document in sorted(
    development_questions.document.unique()
):

    indices = np.array(
        fema_clause_chunks.index[
            fema_clause_chunks.document == document
        ]
    )

    policy_indices[document] = indices

    policy_bm25_indexes[document] = BM25Okapi(
        [
            tokenized_corpus[i]
            for i in indices
        ]
    )