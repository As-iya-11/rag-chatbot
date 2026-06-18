# 📄 RAG-Based PDF Q&A Chatbot

An AI-powered chatbot that lets you upload any PDF and ask questions about it using Retrieval-Augmented Generation (RAG).

## 🌐 Live Demo
👉 [Try it here](https://rag-chatbot-agent.streamlit.app)

## 🚀 Features
- Upload any PDF document
- Ask questions in natural language
- Get accurate answers from the document
- Powered by LLaMA 3 via Groq API

## 🛠️ Tech Stack
| Technology | Purpose |
|-----------|---------|
| LangChain | RAG pipeline |
| FAISS | Vector storage & similarity search |
| HuggingFace | Text embeddings |
| Groq + LLaMA 3 | Language model |
| Streamlit | Web interface |
| Python | Core language |

## ⚙️ How It Works
1. Upload a PDF file
2. PDF is split into chunks
3. Chunks are converted to embeddings
4. Embeddings stored in FAISS vector store
5. Your question is matched to relevant chunks
6. LLaMA 3 generates answer from matched chunks

## 📦 Installation

```bash
git clone https://github.com/As-iya-11/rag-chatbot.git
cd rag-chatbot
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 🔑 Setup
Create a `.env` file:

GROQ_API_KEY=your_groq_api_key_here

## ▶️ Run Locally
```bash
streamlit run app.py
```

## 👩‍💻 Developer
**Asiya** — B.Tech Computer Science (AI)
- GitHub: [As-iya-11](https://github.com/As-iya-11)
