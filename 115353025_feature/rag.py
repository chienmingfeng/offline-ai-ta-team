"""RAG module: Basic char TF-IDF vs. Enhanced Hybrid RAG + Query Rewriting + Threshold."""
import re
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_chunks_basic(path):
    """Original starter chunking: split by blank lines."""
    if not path.exists():
        raise FileNotFoundError(f"Course notes not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def load_chunks_by_heading(path):
    """Extension chunking: split by '##' markdown headings so each topic stays together."""
    if not path.exists():
        raise FileNotFoundError(f"Course notes not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    sections = re.split(r"(?m)(?=^##\s+)", text)
    return [sec.strip() for sec in sections if sec.strip()]


def retrieve_basic(question, chunks, k):
    """Original starter retriever: char 2-4 gram TF-IDF with score > 0."""
    if not chunks:
        return []
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    doc_mat = vec.fit_transform(chunks)
    q_vec = vec.transform([question])
    scores = cosine_similarity(q_vec, doc_mat).ravel()
    order = scores.argsort()[::-1][: min(k, len(chunks))]
    return [(int(i) + 1, chunks[i], float(scores[i])) for i in order if scores[i] > 0]


def rewrite_query(ollama_url, model, history, question):
    """
    Extension feature (Multi-turn Query Rewriting):
    If the student asks a short follow-up like 'Why is it 0?', combine recent context
    into a standalone search query so RAG still finds the right AI CUP passage.
    """
    if not history or len(question.split()) >= 14:
        return question

    prev_questions = [m["content"] for m in history if m["role"] == "user"][-2:]
    if not prev_questions:
        return question

    try:
        res = requests.post(
            ollama_url,
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Rewrite the student's follow-up into one short standalone search query "
                            "for AI CUP 2026 solar panel defect detection docs. Return ONLY the query."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Previous questions: {prev_questions}\nFollow-up: {question}",
                    },
                ],
                "stream": False,
                "options": {"temperature": 0.0},
            },
            timeout=45,
        )
        res.raise_for_status()
        rewritten = res.json()["message"]["content"].strip().strip('"')
        return rewritten if rewritten else question
    except Exception:
        return f"{prev_questions[-1][:120]} {question}"


def retrieve_enhanced(query, chunks, k=3, min_score=0.12):
    """
    Extension feature (Hybrid TF-IDF + Similarity Threshold):
    Blends word 1-2 gram (exact terms like F1_TEXT, train_groups.csv) with char 2-4 gram
    (robust to typos/Chinese), and filters out weak matches below min_score.
    """
    if not chunks:
        return []

    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)

    w_scores = cosine_similarity(word_vec.fit_transform(chunks), word_vec.transform([query])).ravel()
    c_scores = cosine_similarity(char_vec.fit_transform(chunks), char_vec.transform([query])).ravel()
    scores = 0.7 * w_scores + 0.3 * c_scores

    order = scores.argsort()[::-1][: min(k, len(chunks))]
    return [(int(i) + 1, chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]
