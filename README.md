# ⚡ InfoWave AI — Unified RAG for Documents & Web

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://infowave-ai-ig.streamlit.app/)

[![CI](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)]([https://www.python.org/](https://www.python.org/))
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq-F55036)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

InfoWave AI is a high-performance **Retrieval-Augmented Generation (RAG)** application that lets you query **PDF documents and websites** with fast retrieval strategies, local FAISS disk caching, and text-to-speech output.

Built with **Streamlit, LangChain, Groq, HuggingFace Embeddings, and FAISS** — no local Ollama setup required.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[PDF Upload / Website URL] --> B[PyPDF / WebBaseLoader]
    B --> C[RecursiveCharacterTextSplitter]
    C --> D[HuggingFace Embeddings]
    D --> E[(FAISS Vector Store + Disk Cache)]
    E --> F{Query Mode}
    F -->|Full Read| G[Smart Sampling + Parallel MapReduce]
    F -->|Targeted| H[MMR Retrieval top-8]
    G --> I[Groq LLM]
    H --> I
    I --> J[Answer + gTTS Audio Output]
```

---

## 🚀 Features

### 🔍 Multi-Source Querying
- **PDF Documents:** Upload and index multiple PDF files at once using `PyPDF`.
- **Website URL:** Extract and query live webpage content using `WebBaseLoader`.

### 🧠 Smart Query Modes
- **📖 Full Read Mode (MapReduce)**
  - Smart sampling (relevance + uniform coverage) for large documents.
  - Parallel chunk scanning with `ThreadPoolExecutor`.
  - Hierarchical reduce stage for comprehensive synthesis.
- **🎯 Targeted Mode (MMR Retrieval)**
  - Fast Maximum Marginal Relevance (`MMR`, `k=8`, `fetch_k=24`) search.
  - Reduces redundant context for crisp, precise answers.

### ⚡ Performance & UX
- **FAISS Disk Caching:** Saves vector indexes and split documents to `.faiss_cache/` using content hashing so repeated queries skip re-embedding.
- **Batched Local Embeddings:** Uses HuggingFace `sentence-transformers` models on CPU (cached locally).
- **Adaptive Themes:** Built-in **Dark / Light Mode** toggle with custom CSS.
- **Text-to-Speech (TTS):** Listen to generated answers directly in the app via `gTTS`.
- **In-Memory Session Switcher:** Quickly switch between indexed PDFs and URLs within the current session.

---

## 🛠️ Tech Stack

| Layer | Technology |
| --- | --- |
| Frontend | Streamlit (custom dark/light CSS) |
| LLM | Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| Embeddings | HuggingFace (`all-MiniLM-L6-v2`, `all-mpnet-base-v2`, `bge-small-en-v1.5`, `bge-base-en-v1.5`) |
| Vector DB | FAISS (with local disk caching) |
| PDF Parsing | PyPDF |
| Web Loader | LangChain `WebBaseLoader` |
| TTS | gTTS |

---

## 📁 Project Structure

```text
InfoWave-AI/
├── .devcontainer/         # Dev container config
├── .github/
│   └── workflows/
│       └── ci.yml         # Syntax check CI workflow
├── INFOWAVEAI.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
├── .gitignore             # Git ignore rules
├── LICENSE                # MIT License
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/nitesh-kumar-pandey/InfoWave-AI.git
cd InfoWave-AI
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
# Windows (PowerShell):

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://infowave-ai-ig.streamlit.app/)

[![CI](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml)
.\venv\Scripts\Activate.ps1
# macOS / Linux:

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://infowave-ai-ig.streamlit.app/)

[![CI](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml)
# source venv/bin/activate

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://infowave-ai-ig.streamlit.app/)

[![CI](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/nitesh-kumar-pandey/InfoWave-AI/actions/workflows/ci.yml)

pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp .env.example .env
```
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Run the Application
```bash
streamlit run INFOWAVEAI.py
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

## 👤 Author

**Nitesh Kumar Pandey**
GitHub: [@nitesh-kumar-pandey](https://github.com/nitesh-kumar-pandey)
