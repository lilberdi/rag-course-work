"""Все параметры эксперимента в одном месте."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

load_dotenv(ROOT / ".env")

# Нейросетевые модели
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")  # bi-encoder
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")  # cross-encoder
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "openai/gpt-oss-20b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-120b")

# Чанкинг (в символах). Размер одинаков для обоих пайплайнов, чтобы сравнивать
# стратегии разбиения, а не объём контекста.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
# Блок кода до этого размера Pipeline B не разрезает.
MAX_CODE_BLOCK = 2000

# Поиск
TOP_K = 5  # фрагментов уходит в LLM (в обоих пайплайнах)
CANDIDATES = 20  # кандидатов от каждого поисковика и на вход реранкера
RRF_K = 60  # константа Reciprocal Rank Fusion

SEED = 42
