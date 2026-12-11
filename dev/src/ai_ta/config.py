"""Paths and settings shared by the AI TA modules."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
VAULT_ROOT = REPO_ROOT.parent

DATA_DIR = REPO_ROOT / "data"
KNOWLEDGE_MANIFEST = DATA_DIR / "knowledge" / "sources.json"
INDEX_DB = DATA_DIR / "index" / "index.sqlite"
LOG_DIR = DATA_DIR / "logs"
# Overridable so tests and trial runs do not write into my real practice history.
LEARNER_DIR = Path(os.environ.get("AI_TA_LEARNER_DIR", DATA_DIR / "learner"))

HARNESS_DIR = REPO_ROOT / "dev" / "harness"
EVAL_DIR = REPO_ROOT / "dev" / "eval"

# Knowledge bases (decision 0008 §2). "course" keeps the paths above; "aicup" reads the AI CUP 2026 docs, and
# everything it produces (runs, eval sets, tutor logs from trials) stays in the git-ignored private folder.
KNOWLEDGE_BASES = ("course", "aicup")
AICUP_PRIVATE_DIR = EVAL_DIR / "private" / "aicup"
# The tutor's turn log is a graded deliverable and append-only; trials point this elsewhere (decision 0008 §4).
TUTOR_LOG = Path(os.environ.get("AI_TA_TUTOR_LOG", LOG_DIR / "tutor" / "turns.jsonl"))


def manifest_path(kb: str = "course") -> Path:
    return KNOWLEDGE_MANIFEST if kb == "course" else DATA_DIR / "knowledge" / f"{kb}.json"


def index_path(kb: str = "course") -> Path:
    return INDEX_DB if kb == "course" else DATA_DIR / "index" / f"{kb}.sqlite"


def runs_dir(kb: str = "course") -> Path:
    """Where eval output goes: AI CUP runs restate NDA-covered material, so they never go to dev/eval/runs."""
    return EVAL_DIR / "runs" if kb == "course" else AICUP_PRIVATE_DIR / "runs"

OLLAMA_URL = os.environ.get("AI_TA_OLLAMA_URL", "http://localhost:11434")
GENERATION_MODEL = os.environ.get("AI_TA_MODEL", "qwen3.5:9b")

# Candidates compared in step 5; EMBEDDING_MODEL and RETRIEVAL_METHOD are the choice (decision 0005).
EMBEDDING_MODELS = ("bge-m3", "qwen3-embedding:0.6b", "embeddinggemma-2:270m")
EMBEDDING_MODEL = os.environ.get("AI_TA_EMBED_MODEL", "qwen3-embedding:0.6b")
RETRIEVAL_METHOD = "vector"

# Sampling temperature of the explanation step. All steps use 0 by default: at 0.3 the same question gave
# different wording every run (EXPERIENCE.md, change 9). Settable for experiments; eval runs record the
# value they used in their options.
EXPLAIN_TEMPERATURE = float(os.environ.get("AI_TA_EXPLAIN_TEMPERATURE", "0"))

# Steps that use the model's thinking mode, comma-separated from route, check, calc, explain. Off by default;
# settable for experiments, and eval runs record it (architecture §9: cost and effect per step).
THINK_STEPS = frozenset(s.strip() for s in os.environ.get("AI_TA_THINK_STEPS", "").split(",") if s.strip())
# Thinking calls follow the model card's "thinking, precise" sampling rather than greedy decoding, and get room
# for the thinking itself, which counts toward the output limit.
THINK_OPTIONS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0, "seed": 7}
THINK_EXTRA_TOKENS = 4000
