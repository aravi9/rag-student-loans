import json
import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder

from config import CUSTOM_PROMPT_TEMPLATE


env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(dotenv_path=env_path, override=True)


source_files = [
    "data/uga_resources_all.json",
    "data/uga_osfa_faqs.json",
    "data/cfpb_docs.json",
]
all_docs = []
for filepath in source_files:
    with open(filepath) as f:
        all_docs.extend(json.load(f))

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],
)

documents = []
for doc in all_docs:
    q = doc.get("question", "")
    a = doc.get("answer", "")

    text = f"Question: {q}\nAnswer: {a}" if q else a
    chunks = text_splitter.split_text(text)
    for chunk in chunks:
        if len(chunk) < 80:
            continue
        source_url = doc.get("url", "unknown")
        if "uga.edu" in source_url.lower():
            label = "UGA FAQ"
        elif any(x in source_url.lower() for x in ["consumerfinance.gov", "studentaid.gov", "ed.gov"]):
            label = "CFPB/DOE"
        else:
            label = "Other Source"

        documents.append(
            Document(
                page_content=f"[{label}] {chunk}",
                metadata={"source": source_url, "source_type": label},
            )
        )


embeddings = None
vectorstore = None
base_retriever = None
cross_encoder = None

try:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
except Exception:
    embeddings = None

if embeddings is not None:
    INDEX_DIR = "indexes/faiss_index"
    try:
        if os.path.isdir(INDEX_DIR):
            vectorstore = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
        else:
            vectorstore = FAISS.from_documents(documents, embeddings)
            vectorstore.save_local(INDEX_DIR)
    except Exception:
        vectorstore = None

if vectorstore is not None:
    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 12})
    try:
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception:
        cross_encoder = None


def rerank_retrieve(query):
    if base_retriever is None:
        return documents[:4]

    base_docs = base_retriever.vectorstore.similarity_search(query, k=25)
    if not base_docs:
        return []

    if cross_encoder is None:
        return base_docs[:4]

    pairs = [(query, doc.page_content) for doc in base_docs]
    scores = cross_encoder.predict(pairs)
    for doc, score in zip(base_docs, scores):
        doc.metadata["rerank_score"] = float(score)
    return sorted(base_docs, key=lambda doc: doc.metadata["rerank_score"], reverse=True)[:4]


class SimpleRetriever(BaseRetriever):
    def __init__(self, docs):
        super().__init__()
        self._docs = docs

    def _get_relevant_documents(self, query):
        query_terms = {term for term in query.lower().split() if term}
        scored_docs = []
        for doc in self._docs:
            content = (doc.page_content + " " + str(doc.metadata.get("source", ""))).lower()
            score = sum(1 for term in query_terms if term in content)
            if score:
                scored_docs.append((score, doc))
        scored_docs.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in scored_docs[:4]]


class RerankRetriever(BaseRetriever):
    def __init__(self):
        super().__init__()

    def _get_relevant_documents(self, query):
        return rerank_retrieve(query)


retriever = RerankRetriever() if vectorstore is not None else SimpleRetriever(documents)


llm = None
try:
    llm = ChatAnthropic(
        model="claude-3-haiku-20240307",
        temperature=0.3,
        max_tokens=400,
        api_key=(os.getenv("ANTHROPIC_API_KEY") or "").strip(),
    )
except Exception:
    llm = None


CUSTOM_PROMPT = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)


def build_answer(query):
    if isinstance(query, dict):
        query = query.get("query") or query.get("question") or ""
    if not isinstance(query, str):
        query = str(query)

    docs = retriever.invoke(query) if hasattr(retriever, "invoke") else []
    if not docs:
        docs = []

    if llm is not None:
        context = "\n\n".join(doc.page_content for doc in docs[:4])
        prompt = CUSTOM_PROMPT.format(context=context, question=query)
        try:
            response = llm.invoke(prompt)
            answer = getattr(response, "content", str(response))
            if isinstance(answer, list):
                answer = "".join(str(item) for item in answer)
            return {"result": str(answer), "source_documents": docs}
        except Exception:
            pass

    fallback_answer = ""
    if docs:
        first_doc = docs[0]
        cleaned_text = first_doc.page_content
        cleaned_text = cleaned_text.replace("[CFPB/DOE] ", "", 1)
        if cleaned_text.startswith("Question:"):
            cleaned_text = cleaned_text.split("Answer:", 1)[-1].strip()
        fallback_answer = cleaned_text or first_doc.page_content
    else:
        fallback_answer = (
            "I couldn't generate a full answer from the language model right now, "
            "but the most relevant sources are included below."
        )
    if not fallback_answer:
        fallback_answer = (
            "I couldn't generate a full answer from the language model right now, "
            "but the most relevant sources are included below."
        )
    return {"result": fallback_answer, "source_documents": docs}


qa_chain = type("QAChain", (), {"invoke": staticmethod(build_answer)})()


if __name__ == "__main__":
    question = "How do I pay off my student loans if I don't have the money right now"
    result = build_answer(question)

    print("\nQUESTION:", question)
    print("\nANSWER:", result["result"])
    print("\n--- Retrieved Chunks ---")
    for i, doc in enumerate(result["source_documents"]):
        print(f"[{i}] Source: {doc.metadata['source']}")
        print(doc.page_content[:500], "\n")