from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(...)


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


app = FastAPI(title="Student Loan Q&A API")


@app.get("/", response_class=HTMLResponse)
def health_check() -> str:
    return """
    <html>
      <head>
        <title>Student Loan Q&A</title>
        <style>
          body { font-family: Arial, sans-serif; max-width: 800px; margin: 40px auto; padding: 20px; }
          form { display: flex; flex-direction: column; gap: 10px; }
          textarea, input[type=submit] { font-size: 16px; padding: 10px; }
          #result { margin-top: 20px; white-space: pre-wrap; }
          .source { margin-top: 12px; padding: 10px; border: 1px solid #ddd; border-radius: 6px; }
        </style>
      </head>
      <body>
        <h1>Student Loan Q&A</h1>
        <form id="ask-form">
          <label for="question">Ask a question about student loans</label>
          <textarea id="question" name="question" rows="4" required></textarea>
          <input type="submit" value="Ask" />
        </form>
        <div id="result"></div>
        <script>
          const form = document.getElementById('ask-form');
          const result = document.getElementById('result');
          form.addEventListener('submit', async (event) => {
            event.preventDefault();
            const question = document.getElementById('question').value;
            result.innerHTML = 'Loading...';
              try {
              const response = await fetch('/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question })
              });

              let data;
              try {
                data = await response.json();
              } catch (jsonError) {
                throw new Error('Server returned invalid JSON');
              }

              if (!response.ok) {
                const detail = data.detail || data.message || JSON.stringify(data);
                result.innerHTML = '<pre>Error: ' + (detail || 'Unknown error') + '</pre>';
                return;
              }

              const sources = Array.isArray(data.sources) ? data.sources : [];
              let html = '<h3>Answer</h3><pre>' + (data.answer || '') + '</pre>';
              if (sources.length) {
                html += '<h3>Sources</h3>';
                for (const source of sources) {
                  html += '<div class="source"><strong>' + (source.source || 'Unknown') + '</strong><br/>' + (source.content || '') + '</div>';
                }
              }
              result.innerHTML = html;
            } catch (err) {
              result.innerHTML = '<pre>Request failed: ' + err.message + '</pre>';
            }
          });
        </script>
      </body>
    </html>
    """


@app.get("/ask")
def ask_get() -> dict:
    return {"message": "Use POST /ask with a JSON body containing 'question' to get an answer."}


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest) -> AskResponse:
    try:
        from rag import qa_chain
    except Exception as exc:
        raise HTTPException(status_code=503, detail="RAG pipeline is not available") from exc

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = qa_chain.invoke({"query": question})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to generate an answer") from exc

    if not isinstance(result, dict):
        raise HTTPException(status_code=500, detail="RAG pipeline returned an invalid result")

    answer = result.get("result")
    if answer is None:
        raise HTTPException(status_code=500, detail="RAG pipeline did not return an answer")

    source_documents = result.get("source_documents")
    if source_documents is None:
        source_documents = []

    if not isinstance(source_documents, list):
        raise HTTPException(status_code=500, detail="RAG pipeline returned invalid source documents")

    sources = []
    for doc in source_documents:
        if not hasattr(doc, "metadata") or not hasattr(doc, "page_content"):
            continue

        metadata = getattr(doc, "metadata", {}) or {}
        sources.append(
            {
                "source": metadata.get("source", "unknown"),
                "content": getattr(doc, "page_content", ""),
            }
        )

    try:
        return AskResponse(answer=answer, sources=sources)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to serialize the response") from exc
