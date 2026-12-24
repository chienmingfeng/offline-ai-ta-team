# 整合說明：Min Similarity (RAG) + Memory Window

把 `rag.py` 放到跟你的 `app.py` 同一個資料夾，然後在你的 `app.py` 照下面 3 步改就好（套件只需要原本的 `requests` 和 `scikit-learn`，不用額外安裝新套件）。

---

## Step 1：在 `app.py` 最上方匯入

```python
from rag import load_chunks_by_heading, retrieve_enhanced, rewrite_query
```

---

## Step 2：在側邊欄（`with st.sidebar:`）加兩個滑桿

```python
min_score = st.slider("Min Similarity", 0.0, 0.4, 0.12, 0.02)
max_turns = st.slider("Memory Window (turns)", 1, 10, 4)
```

---

## Step 3：替換原本的檢索與歷史紀錄邏輯

### (A) 套用 Min Similarity（取代原本的 `load_chunks` / `retrieve`）

```python
# （可選）多輪短追問改寫，不想多呼叫一次 Ollama 可直接用 question
search_query = rewrite_query(OLLAMA_URL, model, st.session_state.messages, question)

chunks = load_chunks_by_heading(NOTES_PATH)
retrieved = retrieve_enhanced(search_query, chunks, k=top_k, min_score=min_score)
context = "\n\n".join(f"[Course Passage {i}] {c}" for i, c, _ in retrieved)
```

> - 若沒有任何段落大於 `min_score`，`retrieved` 會是空清單 `[]`，可在 prompt 中提醒模型「教材未涵蓋此問題，不要自行捏造規則」。
> - 若你的 `course_notes.txt` 不是用 `##` 分段，改用 `load_chunks_basic(NOTES_PATH)` 即可。

### (B) 套用 Memory Window（在送給 Ollama 組裝 `messages` 的地方）

```python
# 只保留最近 max_turns 輪（1 輪 = user + assistant 共 2 則），避免塞爆小模型 context
recent_history = history[-(max_turns * 2):] if max_turns > 0 else []
for msg in recent_history:
    messages.append({"role": msg["role"], "content": msg["content"]})
```
