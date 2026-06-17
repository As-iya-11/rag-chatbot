import streamlit as st
import tempfile
import os
from rag_pipeline import (
    load_and_split_pdf,
    create_vector_store,
    build_qa_chain,
    ask_question
)

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 Ask Your PDF")
st.caption("Upload a PDF and ask questions about it")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    with st.spinner("Processing PDF... please wait!"):
        chunks = load_and_split_pdf(tmp_path)
        vector_store = create_vector_store(chunks)
        qa_chain = build_qa_chain(vector_store)
        os.unlink(tmp_path)

    st.success(f"✅ Ready! {len(chunks)} chunks indexed. Ask me anything!")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if question := st.chat_input("Ask something about your PDF..."):
        st.session_state.messages.append(
            {"role": "user", "content": question}
        )
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_question(qa_chain, question)
            st.write(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
else:
    st.info("👆 Upload a PDF to get started!")