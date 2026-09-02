# RAG Student Loans

A Retrieval-Augmented Generation chatbot that helps UGA students navigate student loans. Grounded in UGA OSFA and CFPB sources — no hallucination.

## Setup

```bash
# 1. Clone and enter the repo
git clone https://github.com/mmocklin18/rag-student-loans.git
cd rag-student-loans

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
# .\venv\Scripts\Activate.ps1  # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Anthropic API key (Windows PowerShell)
$env:ANTHROPIC_API_KEY = "sk-ant-..."

# Or create a .env file (Mac/Linux):
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
```

## Running the app

### Option A — Streamlit UI (demo)
```bash
streamlit run app.py
# Opens at http://localhost:8501
```

### Option B — FastAPI REST server
```bash
python api.py
# Opens at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### Test the API with curl
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I apply for a Direct Loan at UGA?"}'
```

## Architecture

```
User question
    ↓
HuggingFace Embeddings (all-MiniLM-L6-v2, free, local)
    ↓
FAISS similarity search (top 25 chunks)
    ↓
Cross-encoder reranker (ms-marco-MiniLM-L-6-v2, top 4)
    ↓
Claude claude-haiku-4-5 (answer generation)
    ↓
FastAPI / Streamlit response
```

## Data sources
- `data/uga_resources_all.json` — UGA financial aid resources
- `data/uga_osfa_faqs.json` — UGA OSFA FAQ
- `data/cfpb_docs.json` — CFPB student loan guidance

## Notes
- First run downloads embedding models (~180MB total) and builds the FAISS index. Subsequent runs are fast.
- No OpenAI API key required — embeddings run locally for free.
- Only `ANTHROPIC_API_KEY` is needed.
