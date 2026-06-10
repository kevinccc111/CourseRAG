# CourseRAG

A local Retrieval-Augmented Generation (RAG) system for course materials powered by Ollama, Qwen2.5 and ChromaDB.

![CourseRAG](assets/RAG-GPT.png)

## Features

### PDF Question Answering

* Upload course PDFs
* Automatic document chunking
* Vector database indexing with ChromaDB
* Retrieval-Augmented Generation (RAG)
* Source citation support

### PDF Summarization

* One-click PDF summarization
* Optimized for local small models
* Evidence extraction + structured summarization
* Suitable for lecture notes and course materials

### Local LLM Deployment

* No OpenAI API required
* Fully offline
* Ollama integration
* Supports Qwen2.5 series models

### Chat Memory

* Conversation history retention
* Multi-turn question answering

### User Interface

* Built with Gradio
* File upload support
* PDF preview support
* Retrieval result inspection

---

## Architecture

PDF Documents

↓

PyPDFLoader

↓

Text Chunking

↓

Embedding Model

↓

ChromaDB

↓

Retriever

↓

Qwen2.5 (Ollama)

↓

Answer Generation

---

## Supported Models

### Chat Models

Recommended:

* qwen2.5:7b
* qwen2.5:14b
* deepseek-r1:7b
* llama3.1:8b

### Embedding Models

Recommended:

* nomic-embed-text
* bge-m3
* mxbai-embed-large

---

## Installation

Clone repository:

```bash
git clone https://github.com/yourname/CourseRAG.git

cd CourseRAG
```

Create environment:

```bash
conda create -n courserag python=3.11

conda activate courserag
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Install Ollama

Download:

https://ollama.com

Pull models:

```bash
ollama pull qwen2.5:7b

ollama pull nomic-embed-text
```

Start Ollama:

```bash
ollama serve
```

---

## Run Application

Start Gradio UI:

```bash
python src/raggpt_app.py
```

Optional document server:

```bash
python src/serve.py
```

Open browser:

```text
http://127.0.0.1:7860
```

---

## Project Structure

```text
CourseRAG
│
├── src/
│   ├── raggpt_app.py
│   ├── serve.py
│   └── utils/
│
├── assets/
│
├── uploads/
│
├── chroma_db/
│
├── requirements.txt
│
└── README.md
```

---

## Future Improvements

* Hybrid Retrieval (BM25 + Vector Search)
* Reranker Support
* OCR for Scanned PDFs
* Multi-file Knowledge Base
* Lecture Slide Understanding
* Agent-based Workflow

---

## License

MIT License
