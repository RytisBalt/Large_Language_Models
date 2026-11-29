from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Models (all local). Swap LLM_MODEL for a smaller one if memory is tight,
# e.g. "Qwen/Qwen2.5-1.5B-Instruct".
EMBED_MODEL = "BAAI/bge-m3"
LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Baseline retrieval and generation settings.
CHUNK_WORDS = 200
CHUNK_OVERLAP = 40
TOP_K = 5
MAX_NEW_TOKENS = 200
LANGS = ["en", "lt"]
