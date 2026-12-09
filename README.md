# 📄 AskMyDocs — chat with your documents using the Endee vector database

Upload your notes, PDFs, policies or manuals and ask questions in plain English.
AskMyDocs finds the most relevant passages with **semantic search in Endee**, then **Gemini** writes an
answer using only those passages and shows which file and page each part came from.

<!-- Add a screenshot: save it as screenshot.png in this folder and uncomment the next line -->
<!-- ![AskMyDocs](screenshot.png) -->

---

## 1. Project overview and problem statement

**Problem.** Important information is buried in long documents: HR policies, product manuals, lecture
notes, research PDFs. Keyword search (Ctrl+F) only finds exact words. Asking "how many sick leaves do I
get?" won't find a sentence that says "employees get 12 days of paid sick leave". A general chatbot
doesn't know *your* documents and may make answers up.

**Solution.** AskMyDocs uses **Retrieval-Augmented Generation (RAG)**:
- **Semantic search** finds passages by *meaning*, not exact words.
- The LLM answers **only from those passages** and **cites them**, so every answer can be checked.

**Use cases:** employees asking about company policies, students revising from their notes, customers
reading product manuals.

## 2. System design / technical approach

```
               ADD A DOCUMENT                                   ASK A QUESTION
  PDF / TXT / MD                                      "How many sick leaves do I get?"
        │                                                           │
        ▼                                                           ▼
  1. Read + split into ~600-character         4. Embed the question with Gemini
     overlapping chunks                                           │
        │                                                           ▼
        ▼                                             Endee similarity search (cosine, top-k)
  2. Embed each chunk with Gemini                     + optional filter: only chosen documents
     (gemini-embedding-001 → 768 numbers)                         │
        │                                                           ▼
        ▼                                             5. Gemini answers ONLY from the
  3. Upsert into Endee                                   retrieved passages, citing [1], [2]
     vector + text + file name                                     │
                                                                    ▼
                                                    Answer + sources (file, page, similarity)
```

| Step | What | Why |
|---|---|---|
| Chunking | Split on sentence boundaries into ~600-char pieces with ~120-char overlap | Small pieces give precise matches; overlap keeps ideas from being cut in half |
| Embeddings | Gemini `gemini-embedding-001`, 768 dimensions, separate "document" and "query" modes | Texts with similar meaning get similar vectors |
| Vector search | Endee, cosine similarity, INT8-compressed HNSW index | Finds the nearest chunks in milliseconds |
| Generation | Gemini answers from the top-k chunks with citations | Grounded answers; says "I couldn't find that" instead of guessing |

All the logic is in one file, [`rag.py`](rag.py), split into the five steps above.

## 3. How Endee is used

Endee is the vector database: it stores every chunk's embedding and finds the chunks closest to a question.

**Connect and create the index** (first run only):
```python
from endee import Endee

client = Endee()
client.set_base_url("http://localhost:8080/api/v1")
client.create_index(name="askmydocs", dimension=768, space_type="cosine", precision="int8")
index = client.get_index(name="askmydocs")
```

**Store chunks**: each record has an id, the vector, metadata returned with results, and a filter field:
```python
index.upsert([{
    "id": "leave-policy-0",
    "vector": embedding,                                   # 768 numbers from Gemini
    "meta": {"text": chunk, "file": "leave_policy.md", "page": 1},
    "filter": {"doc": "leave-policy"},
}])
```

**Search by meaning**, optionally only inside chosen documents:
```python
results = index.query(vector=question_embedding, top_k=4)
results = index.query(vector=question_embedding, top_k=4,
                      filter=[{"doc": {"$in": ["leave-policy", "ml-notes"]}}])
```

**Replace or remove a document**: delete all its chunks with one filter:
```python
index.delete_with_filter([{"doc": {"$eq": "leave-policy"}}])
```

| Endee feature | Used for |
|---|---|
| Cosine similarity index | Semantic search |
| INT8 precision | 4× less memory per vector than float32 |
| `meta` | Returns the chunk text, file and page with each result, so no second database is needed |
| `filter` with `$eq` / `$in` | "Search only in these documents" |
| `delete_with_filter` | Re-uploading a file replaces its old chunks |

## 4. Setup and execution

**Requirements:** Docker Desktop, 64-bit Python 3.10 or newer, and a free Gemini API key from
<https://aistudio.google.com/apikey>.

```bash
# 1. Start the Endee server
docker compose up -d

# 2. Create a Python environment and install (small: no local AI model)
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. Add your Gemini key
copy .env.example .env          # macOS/Linux: cp .env.example .env
# open .env and paste your key after GEMINI_API_KEY=

# 4. Check everything is connected
python cli.py health

# 5. Add the sample documents (or your own files)
python cli.py add sample_docs

# 6. Ask from the terminal...
python cli.py ask "How many sick leaves do I get?"

# 7. ...or open the web app
streamlit run app.py            # http://localhost:8501
```

**Evaluate retrieval** on the sample documents (12 questions with known answers):
```bash
python cli.py evaluate          # prints Top-1 and Top-3 accuracy
```
Top-1 accuracy: 12/12 = 100%    Top-3 accuracy: 12/12 = 100%

## 5. Project structure
```
rag.py            all the RAG logic: read, chunk, embed, store in Endee, search, answer
app.py            Streamlit web app (upload files, chat, sources, document filter)
cli.py            command line: health, add, list, ask, evaluate
sample_docs/      three small example documents (fictional company policy, ML notes, laptop FAQ)
docker-compose.yml  runs the Endee server
```

## 6. Limitations and ideas
- Scanned PDFs (images without text) aren't supported. OCR could be added.
- Next ideas: hybrid keyword + semantic search, chat memory for follow-up questions, more file types (DOCX).


![alt text](image.png)
![alt text](image-1.png)