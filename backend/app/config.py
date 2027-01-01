"""Runtime settings. Everything that differs between a laptop and a container
comes from environment variables; secrets are never given a default."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR.parent / ".env")


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path = Path(os.getenv("ARTIFACTS_DIR", BACKEND_DIR / "artifacts"))
    knowledge_base_dir: Path = Path(os.getenv("KNOWLEDGE_BASE_DIR", BACKEND_DIR / "knowledge_base" / "raw"))
    chroma_dir: Path = Path(os.getenv("CHROMA_DIR", BACKEND_DIR / "chroma_db"))

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    chat_model: str = os.getenv("OPENAI_MODEL", "gpt-5.4-mini-2026-03-17")
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "60"))

    collection: str = "mot_knowledge_base"
    top_k: int = int(os.getenv("RAG_TOP_K", "8"))
    min_score: float = float(os.getenv("RAG_MIN_SCORE", "0.5"))
    verify_answers: bool = os.getenv("RAG_VERIFY", "true").lower() == "true"
    # when the documents seem not to answer, restate the question in the manual's terms and search once more
    rewrite_queries: bool = os.getenv("RAG_REWRITE", "true").lower() == "true"

    mongo_url: str = os.getenv("MONGO_URL", "mongodb://localhost:27017")
    mongo_db: str = os.getenv("MONGO_DB", "mot_advisor")

    requests_per_minute: int = int(os.getenv("REQUESTS_PER_MINUTE", "30"))
    # Tokens the language model may use per day (UTC); 0 switches the limit off. Prices are per
    # million tokens and are only used to show an estimated cost in /stats.
    # Browser origins allowed to call the API (the web page is served by another container).
    frontend_origins: tuple = tuple(o.strip() for o in os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",") if o.strip())
    daily_token_budget: int = int(os.getenv("DAILY_TOKEN_BUDGET", "2000000"))
    # messages, conversation history and logged predictions are deleted after this many days; 0 keeps them
    retention_days: int = int(os.getenv("RETENTION_DAYS", "90"))
    price_input: float = float(os.getenv("PRICE_INPUT_PER_MTOK", "0.75"))
    price_output: float = float(os.getenv("PRICE_OUTPUT_PER_MTOK", "4.50"))
    max_question_chars: int = 600
    max_agent_steps: int = 16      # a full request makes nine tool calls and one final answer


settings = Settings()
