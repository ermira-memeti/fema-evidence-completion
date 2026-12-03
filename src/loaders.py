import json
import pandas as pd

from src.config import *


# -------------------------------------------------------
# Loaders
# -------------------------------------------------------

def load_clause_chunks():
    return pd.read_csv(CLAUSE_CHUNKS)


def load_clause_chunks_iko():
    return pd.read_csv(CLAUSE_CHUNKS_IKO)


def load_development_questions():
    return pd.read_csv(DEV_QUESTIONS)


def load_development_mapping():
    return pd.read_csv(DEV_MAPPING)


def load_development_dependency():
    return pd.read_csv(DEV_DEPENDENCY)


def load_heldout():
    return pd.read_csv(HELDOUT_GOLD)


def load_iko_config():
    with open(IKO_CONFIG, encoding="utf8") as f:
        return json.load(f)


# -------------------------------------------------------
# Global datasets
# -------------------------------------------------------

fema_clause_chunks = load_clause_chunks_iko()

fema_clause_chunks_iko = load_clause_chunks_iko()

development_questions = load_development_questions()

development_mapping = load_development_mapping()

development_dependency = load_development_dependency()

heldout_gold = load_heldout()

iko_config = load_iko_config()

chunk_lookup = (
    fema_clause_chunks
    .set_index("chunk_id")
)