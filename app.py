"""
app.py — Streamlit chat UI for the RAG Student Loans pipeline.
Run with: streamlit run app.py
"""
import streamlit as st
from rag import ask

st.set_page_config(page_title="UGA Student Loan Assistant", page_icon="🐾")
st.title("🐾 UGA Student Loan Assistant")
st.caption("Ask anything about financial aid, FAFSA, or student loans. Answers are grounded in UGA OSFA and CFPB sources.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
if prompt := st.chat_input("Ask your question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask(prompt)
                answer = result["result"]
                sources = result["source_documents"]
                st.write(answer)
                if sources:
                    with st.expander("📚 Sources"):
                        for doc in sources:
                            st.markdown(
                                f"**{doc.metadata.get('source_type', 'Source')}** — "
                                f"[{doc.metadata.get('source', 'unknown')}]({doc.metadata.get('source', '#')})"
                            )
                            st.caption(doc.page_content[:300])
            except Exception as e:
                answer = f"Sorry, something went wrong: {e}"
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
