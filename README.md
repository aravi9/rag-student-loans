# RAG Student Loans

## Run API

```bash
uvicorn api:app --reload
```

Send a POST request to `/ask` with JSON like:

```json
{"question": "How do I pay off student loans if I cannot afford them?"}
```
