# Retrieval-Augmented QA Chatbot over Course Documents

An end-to-end Retrieval-Augmented Generation (RAG) question-answering system built over academic course documents using **PyTorch**, **Hugging Face Transformers**, **Sentence-Transformers**, **FAISS**, and **Gradio**. The system retrieves relevant document chunks via dense semantic embeddings with Cross-Encoder reranking and generates grounded answers with inline citations (`[Source X]`).

---

## 1. Project Overview & Architecture

The pipeline consists of four modular stages:
1. **Document Ingestion & Sentence-Aware Chunking (`src/data_loader.py`, `src/chunking.py`)**: Parses academic papers and course reading materials (`.pdf`, `.txt`, `.md`) and splits them at sentence boundaries with configurable chunk sizes and overlaps while preserving document metadata (`doc_id`, `title`, `chunk_id`).
2. **Dual Retrieval Engine (`src/retriever.py`)**:
   - **Lexical Baseline (`BM25Retriever`)**: Sparse keyword-based retrieval using `BM25Okapi`.
   - **Main Semantic Retriever (`DenseFaissRetriever`)**: Encodes chunks into normalized dense vectors using `BAAI/bge-large-en-v1.5`, indexes them in **FAISS** (`IndexFlatIP`), retrieves top-$4k$ candidates, and reranks them using a Cross-Encoder (`BAAI/bge-reranker-large`).
3. **Citation-Grounded Generation (`src/generator.py`)**: Uses an open-weight LLM (`Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4 quantized) with strict system prompting to answer questions exclusively from retrieved context, enforcing inline `[Source X]` citations and abstaining when evidence is absent.
4. **Interactive Chat UI (`app.py`)**: A two-panel **Gradio** web interface allowing students/instructors to chat with course documents, adjust `Top-K`, upload additional PDF/TXT materials dynamically, and inspect exact retrieved evidence passages alongside reranker scores.

---

## 2. Repository Structure

    course-rag-qa-chatbot/
    ├── data/
    │   ├── course_docs/               # 12 curated course reading materials (.txt)
    │   └── custom_50_qa.json          # 50 hand-curated QA pairs with ground-truth evidence
    ├── notebooks/
    │   └── Colab_Experiment_Runner.ipynb  # End-to-end Google Colab execution notebook
    ├── results/
    │   ├── results_summary.json       # Quantitative evaluation metrics across splits
    │   └── error_analysis_50qa.json   # Per-question predictions and failure logs
    ├── src/
    │   ├── __init__.py
    │   ├── build_course_dataset.py    # Curates course documents & 50 QA evaluation pairs
    │   ├── chunking.py                # Sentence-boundary overlapping text splitter
    │   ├── data_loader.py             # QASPER Parquet loader & local PDF/TXT reader
    │   ├── evaluate.py                # Computes Recall@k, Exact Match (EM), and F1-score
    │   ├── generator.py               # Open LLM generator with [Source X] citation rules
    │   └── retriever.py               # BM25 baseline & FAISS + BGE + Reranker retriever
    ├── app.py                         # Gradio Chat UI demo application
    ├── requirements.txt               # Python package dependencies
    ├── run_experiments.py             # Reproducible evaluation & hyperparameter tuning script
    └── README.md                      # Project documentation, results, and error analysis

---

## 3. Dataset Description

1. **Public Dataset (`allenai/qasper` via Parquet)**:
   - Uses the standard `train`, `validation`, and `test` splits of the QASPER dataset (Question Answering over Scientific Papers), which mirrors graduate-level AI/NLP course readings and provides human-annotated answers alongside ground-truth evidence spans.
   - **Validation Split**: Used for hyperparameter tuning (`chunk_size` selection between `512` and `1024` characters).
   - **Test Split**: 80 QA pairs used for out-of-sample benchmarking between the BM25 baseline and our main FAISS + Reranker model.
2. **Custom Course Benchmark (`data/custom_50_qa.json`)**:
   - Consists of **12 structured course lecture readings** (`data/course_docs/`) paired with **50 curated QA pairs** containing reference answers and ground-truth supporting passages.

---

## 4. Setup & Installation

### Hardware Requirements
- Recommended: NVIDIA GPU with >= 16GB VRAM (tested on Google Colab Pro NVIDIA L4 24GB GPU).

### Environment Setup
    git clone https://github.com/<your-username>/course-rag-qa-chatbot.git
    cd course-rag-qa-chatbot
    pip install -r requirements.txt

---

## 5. How to Run

### Step 1: Run Full Evaluation & Hyperparameter Tuning
Executes dataset preparation, validation chunk-size tuning, baseline vs. main model evaluation, and exports logs to `results/`:

    python run_experiments.py

### Step 2: Launch the Interactive Chat UI Demo
Starts the Gradio web application (with a shareable public link when run on Google Colab):

    python app.py

---

## 6. Experimental Results

### 6.1 Validation Set Hyperparameter Tuning (Chunk Size)
| Configuration | Samples | Recall@1 | Recall@3 | Recall@5 | Exact Match (EM) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `chunk_size=512, overlap=128` | 40 | 25.00% | 35.00% | 52.50% | 0.00% | **18.08%** |
| `chunk_size=1024, overlap=128` | 40 | **40.00%** | **55.00%** | **62.50%** | 0.00% | 15.18% |

*Finding*: While `chunk_size=1024` achieves higher recall, larger context windows introduce irrelevant background text that dilutes LLM answer conciseness. Thus, `chunk_size=512` was selected for all test evaluations based on higher validation F1-score.

### 6.2 Public QASPER Test Split Comparison (80 QA Pairs)
| Model | Recall@1 | Recall@3 | Recall@5 | Exact Match (EM) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`BM25` + Qwen2.5-7B)** | 6.25% | 20.00% | 23.75% | 0.00% | 10.18% |
| **Main (`FAISS + BGE-Large + Reranker` + Qwen2.5-7B)** | **15.00%** | **27.50%** | **35.00%** | 0.00% | **16.38%** |

### 6.3 Custom 50 Course QA Pairs Comparison (50 QA Pairs)
| Model | Recall@1 | Recall@3 | Recall@5 | Exact Match (EM) | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`BM25` + Qwen2.5-7B)** | 8.00% | 22.00% | 30.00% | 0.00% | 14.13% |
| **Main (`FAISS + BGE-Large + Reranker` + Qwen2.5-7B)** | **24.00%** | **42.00%** | **52.00%** | 0.00% | **19.90%** |

Across both benchmarks, replacing lexical BM25 retrieval with dense BGE embeddings + FAISS + Cross-Encoder reranking yields a **+60.9% relative F1 gain** on the public test split and a **+40.8% relative F1 gain** on the 50 course QA pairs, while tripling `Recall@1` (`8.0%` -> `24.0%`).

---

## 7. Error Analysis

Inspection of `results/error_analysis_50qa.json` reveals four primary error modes:

1. **Generative Verbosity vs. Extractive Ground-Truth Spans (`EM = 0.00%`)**:
   - Reference answers in academic QA datasets are often minimal noun phrases, whereas the instruction-tuned LLM produces complete, explanatory sentences with inline citations.
   - *Example (`custom_qa_01`)*: Ground truth is `"220 human-human dialogs"`, while the model outputs `"The AntiScam dataset contains 220 human-human dialogs [Source 1]."` Although factually exact (`F1 = 66.67%`), strict string matching yields `EM = 0.0`.
2. **Cross-Document Ambiguity in Underspecified Queries**:
   - Several questions omit explicit paper/lecture titles (e.g., `custom_qa_09`: *"What languages do they evaluate their methods on?"*; `custom_qa_40`: *"what languages did they experiment on?"*). Because all 12 course documents are indexed in a single shared FAISS space, the retriever occasionally fetches chunks from a different multilingual lecture (`Recall@5 = 0.0`), leading to cross-document confusion.
3. **Lexical/Abbreviation Mismatch in Technical Terminology**:
   - Queries referring to specific model names or datasets without surrounding context (e.g., `custom_qa_17`: *"What ad-hoc approaches are explored?"* expecting `"HolE, Vecsigrafo"`) fail when dense embeddings match generic methodology sections rather than the specific experimental table (`Recall@5 = 0.0`).
4. **Over-Conservative Abstention on Implicit Evidence**:
   - In `custom_qa_08` (*"Do they build a dataset of rumors?"*), the retriever successfully finds the relevant passage (`Recall@5 = 1.0`), but because the passage describes rumor classification features rather than explicitly stating *"we built a dataset"*, the strict anti-hallucination prompt causes the LLM to abstain (`"I cannot find the answer in the provided course documents."`).
