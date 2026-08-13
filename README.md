# Document-Based RAG Chatbot
URL: https://rag-based-chatbot-djqpu63a4s2gkwmgvzesrx.streamlit.app/

A simple, lightweight, framework-free Retrieval-Augmented Generation (RAG) Chatbot built with **Python**, **OpenAI API**, **ChromaDB**, **PyMuPDF**, and **Streamlit**.

This application enables users to upload PDF documents, ask factual questions, and receive accurate answers **grounded exclusively in the document's content** with page-level source citations.

---

## 🏗️ Architecture Pipeline

```text
PDF Document (data/*.pdf)
       ↓
PyMuPDF (fitz)  ───► Extract Text (Preserve 1-based page_number)
       ↓
Text Chunker     ───► Sliding Window Chunks (Metadata: source, page, chunk_id)
       ↓
OpenAI Embeddings ───► model: text-embedding-3-small
       ↓
ChromaDB         ───► Persistent Vector Store (chroma_db/)
       ↓
User Question    ───► Question Embedding & Top-K Cosine Similarity Search
       ↓
Context Builder  ───► Strict Anti-Hallucination Grounded Prompt
       ↓
OpenAI LLM       ───► model: gpt-4o-mini (temperature: 0.0)
       ↓
Response + Sources ──► Grounded Answer & Deduplicated Page Citations
```

---

## 📂 Project Structure

```text
document-rag-chatbot/
│
├── data/
│   └── company_policy.pdf      # Sample PDF document for testing
│
├── chroma_db/                  # Persistent ChromaDB vector database directory
│
├── src/
│   ├── __init__.py             # Package initializer
│   ├── ingestion.py            # PDF text extraction & metadata-preserving chunker
│   ├── retrieval.py            # OpenAI embedding generator & ChromaDB vector store
│   ├── llm.py                  # Grounded system prompt & source deduplication
│   └── app.py                  # Streamlit chat interface
│
├── .env.example                # Template for environment variables
├── requirements.txt            # Python package dependencies
├── generate_sample_pdf.py      # Utility script to build sample PDF document
├── test_rag.py                 # Automated test suite covering 6 test scenarios
└── README.md                   # Project documentation
```

---

## ⚙️ Installation & Setup

### 1. Clone or navigate to project directory
```bash
cd document-rag-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure OpenAI API Key
Create a `.env` file in the root directory (or copy `.env.example`):
```bash
cp .env.example .env
```
Edit `.env` and set your key:
```env
OPENAI_API_KEY=sk-proj-your-actual-api-key-here
```
*(Alternatively, you can type your OpenAI API key directly inside the Streamlit sidebar).*

---

## 🚀 Running the Chatbot UI

To launch the Streamlit web application:

```bash
streamlit run src/app.py
```

Open your browser at `http://localhost:8501`.

### UI Features:
- **Document Management**: Upload new PDF documents or select existing documents from `data/`.
- **Status Dashboard**: View current active document, index status, and total chunk count.
- **Interactive Sidebar**: Configure OpenAI API Key, target LLM model (`gpt-4o-mini`, `gpt-4o`), and Top-K passage search parameter.
- **Chat Interface**: Streamlit chat interface with chat memory and deduplicated page citations (`company_policy.pdf — Page 1`).

---

## 🧪 Running Automated Tests

Run the test suite covering extraction, chunking, and 6 core evaluation scenarios:

```bash
python test_rag.py
```

### Test Coverage:
1. **Direct Factual Questions**: Verifies exact factual retrieval (e.g. probation period).
2. **Paraphrased Questions**: Ensures semantic retrieval works regardless of question phrasing.
3. **Multi-Chunk Synthesis**: Validates answers requiring facts combined across multiple sections/pages.
4. **Known Document Facts**: Tests specific metric retrieval (e.g. stipend reimbursement amounts).
5. **Absent Fact Refusal (No Hallucination)**: Verifies the model explicitly declines to answer when information is absent from the document.
6. **Follow-Up Questions**: Validates detailed sub-question answers.

---

## 🔑 Key Design Decisions

1. **Framework-Free Implementation**: Built without LangChain or LlamaIndex to keep control explicit, minimize dependencies, and demonstrate pure RAG fundamentals.
2. **PyMuPDF (`pymupdf`) Extraction**: Selected over generic PDF parsers for fast, high-fidelity text extraction with clean page number tracking.
3. **Metadata-Preserving Sliding Window Chunking**: Chunks retain `source`, `page_number`, and `chunk_id` attributes to allow exact source attribution.
4. **Idempotent Vector Indexing**: Before embedding a document, ChromaDB checks if chunks for that source file already exist, avoiding redundant OpenAI API embedding calls.
5. **Strict Grounding & Zero Hallucination**: Temperature is set to `0.0` and the system prompt mandates that the model reply `"The requested information could not be found in the provided document."` if retrieved context is insufficient.
