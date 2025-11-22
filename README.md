# 📘 TN 11th English — AI Knowledge Retrieval System

### Hybrid RAG + Knowledge Graph (Zero-Hallucination Education Assistant)

This project is a **Research-grade RAG (Retrieval-Augmented Generation) system** built for:

### **Tamil Nadu Higher Secondary – First Year, English (Grade 11)**

Official Textbook by:
**Government of Tamil Nadu – Department of School Education**

The goal is to create an **AI-powered learning assistant** that answers questions **only** using verified textbook content, ensuring **0% hallucination**, using a combination of:

* **Neon pgvector** → Vector store for semantic retrieval
* **Neo4j Knowledge Graph** → Factual graph extraction & reasoning
* **GPT-4o-mini** → Grounded answering
* **OCR + Vision Captioning** → Handles text & image pages in the PDF
* **Material 3 Research-Lab UI** (Streamlit)

Developed by **Team 01**:
**Natraj · Araul · Mohamed Munawfer**

---

# 🚀 Features

### ✅ **Hybrid Vector + KG RAG**

* Semantic retrieval using **Neon pgvector**
* Knowledge Graph reasoning (Neo4j)
* Hybrid grounding ensures **zero hallucination**

### ✅ **FAST PDF Ingestion**

* Detects selectable text vs. image pages
* OCR fallback using Tesseract
* GPT-4o Vision captioning for image-heavy pages
* Auto chapter & section detection using AI
* Chunking + structured metadata

### ✅ **Dynamic Streamlit App (Material 3 UI)**

* Research-style clean interface
* Dynamic chapter filtering
* Evidence transparency tab
* KG visualization tab
* Modern cards, chips, shadows, clean typography

### ✅ **Zero-Hallucination Guarantee**

If answer is not grounded in chunks or KG, model refuses:

> “I don’t have enough evidence from the textbook to answer that.”

---

# 🛠️ Tech Stack

| Component        | Choice                          |
| ---------------- | ------------------------------- |
| LLM              | OpenAI GPT-4o-mini              |
| Vector DB        | **Neon** (pgvector)             |
| Knowledge Graph  | **Neo4j** AuraDB                |
| OCR              | Tesseract                       |
| Image captioning | GPT-4o Vision                   |
| Frontend         | Streamlit (Material 3 UI)       |
| Embeddings       | text-embedding-3-small          |
| Chunking         | LangChain RecursiveTextSplitter |

---

# 📂 Project Structure

```
tn11-rag-final/
│
├── data/
│   └── tn11_english.pdf
│
├── ingest_textbook.py        # FAST Mode OCR + Chunking + Captioning
├── build_kg.py               # Neo4j KG Builder
├── hybrid_rag.py             # Vector + KG Hybrid Retrieval
├── kg_visual.py              # PyVis KG Viewer
├── app.py                    # Material 3 Research Streamlit UI
│
├── requirements.txt
├── .env.example
└── README.md
```

---

# 🔧 Installation & Setup

## **1. Clone repository**

```bash
git clone <your-repo-url>
cd tn11-rag-final
```

## **2. Create virtual environment**

```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
```

## **3. Install dependencies**

```bash
pip install -r requirements.txt
```

---

# 🔑 Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

### Fill in your:

* OPENAI_API_KEY
* NEON_DATABASE_URL
* NEO4J credentials
* PDF_PATH
* TESSERACT_PATH

Example:

```env
PDF_PATH=data/tn11_english.pdf
NEON_DATABASE_URL=postgresql://user:pass@host/neondb?sslmode=require
```

---

# 📘 Step 1 — Ingest the Textbook

This script:

* Extracts text
* OCR’s image pages
* GPT-caption image-heavy pages
* AI-detects chapters
* Chunks
* Uploads to **Neon pgvector**

Run:

```bash
python ingest_textbook.py
```

---

# 🧠 Step 2 — Build Knowledge Graph

Extract factual triplets and push to Neo4j:

```bash
python build_kg.py
```

---

# 💬 Step 3 — Run the Streamlit App

```bash
streamlit run app.py
```

---

# 🧠 System Architecture (High-Level)

```
PDF → OCR + GPT Vision → Clean text → Chunking → pgvector
                                   ↘
                                     KG Triplet Extraction → Neo4j
                           
Query → Vector Search + KG Query → Hybrid Grounding → GPT-4o-mini → Final Answer
```

---

# 🧪 Zero-Hallucination Workflow

1. Retrieve top-K textbook chunks
2. Retrieve KG relations
3. Pass both to GPT with a strict grounding prompt:

   * MUST answer from evidence
   * MUST cite chunks
   * MUST refuse if no supporting text

---

# 📈 Knowledge Graph Visualization

The **KG** is displayed via PyVis in the **Knowledge Graph Tab** of the app:

* Nodes → Textbook concepts
* Edges → Relationships extracted via GPT
* Interactive visualization
* Drag, zoom, hover introspection

---

# 🏫 Educational Impact

This project demonstrates:

* AI safety for education
* Explainable retrieval
* Multi-source evidence fusion
* Zero hallucination academic QA
* Automated chapter-level metadata extraction
* KG-based concept linking

---

# 👥 Team

**Team 01**

* Natraj
* Araul
* Mohamed Munawfer

---

# 📜 License

MIT License. Free for educational & research use.

---

# 🎉 Done!

If you want a **visual architecture diagram**, **badges**, or a GitHub **preview GIF**, tell me — I’ll generate it.
