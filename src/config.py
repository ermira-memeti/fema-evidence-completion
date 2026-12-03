from pathlib import Path

# -------------------------------------------------------
# Project folders
# -------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# -------------------------------------------------------
# Processed corpus
# -------------------------------------------------------

CLAUSE_CHUNKS = PROCESSED_DIR / "fema_clause_chunks.csv"

CLAUSE_CHUNKS_IKO = PROCESSED_DIR / "fema_clause_chunks_with_iko_concepts.csv"

# -------------------------------------------------------
# Development benchmark
# -------------------------------------------------------

DEV_QUESTIONS = DATA_DIR / "development" / "fema_gold_questions.csv"

DEV_MAPPING = DATA_DIR / "development" / "fema_gold_chunk_mapping_final.csv"

DEV_DEPENDENCY = DATA_DIR / "development" / "fema_question_dependency_analysis_final.csv"

HELDOUT_GOLD = DATA_DIR / "heldout" / "heldout_multichunk_gold_final.csv"

# -------------------------------------------------------
# Ontology
# -------------------------------------------------------

IKO_CONFIG = DATA_DIR / "iko_fema_config.json"