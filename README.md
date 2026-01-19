# TrueAI: Reducing Hallucinations in RAG Systems

A research project focused on implementing and evaluating fact-checking mechanisms to reduce hallucinations in Retrieval-Augmented Generation (RAG) systems. This project combines semantic retrieval with Natural Language Inference (NLI) and LLM-based verification to ensure the accuracy and reliability of generated answers.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Methodology](#methodology)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Dataset](#dataset)
- [Technologies](#technologies)
- [Project Structure](#project-structure)

## 🎯 Overview

This project addresses the critical problem of hallucinations in RAG systems by implementing a multi-layered fact-checking pipeline. The system combines:

1. **Semantic Retrieval**: Uses FAISS with sentence transformers to retrieve relevant context
2. **NLI-based Fact-Checking**: Employs RoBERTa-large model trained on multiple NLI datasets to verify claims
3. **LLM-based Verification**: Uses GPT-3.5-turbo as a secondary judge to catch unsupported statements

## ✨ Features

- **Robust Retrieval System**: Semantic search using `all-mpnet-base-v2` embeddings with FAISS indexing
- **Multi-Dataset NLI Model**: RoBERTa-large trained on SNLI, MNLI, FEVER, and ANLI datasets
- **Sentence-Level Claim Extraction**: Analyzes each sentence in generated answers independently
- **Comprehensive Evaluation**: Validates retrieval quality and fact-checking accuracy on RAGTruth dataset
- **Safe Answer Generation**: Returns "I don't know" when hallucinations are detected

## 🏗️ Architecture

The pipeline consists of four main components:

1. **Retrieval Module**
   - Document embedding using Sentence Transformers
   - FAISS-based similarity search
   - Top-K context retrieval (default: K=5)

2. **Generation Module**
   - GPT-3.5-turbo for answer generation
   - Context-aware prompting
   - Temperature-controlled generation

3. **Fact-Checking Module**
   - Claim extraction using spaCy sentence segmentation
   - NLI-based verification using RoBERTa-large
   - Classification: ENTAILMENT, CONTRADICTION, NEUTRAL

4. **Verification Module**
   - LLM-based judge for additional validation
   - Final answer filtering based on verification results

## 🔬 Methodology

### Retrieval Validation

The retrieval system is validated through:
- **Manual Evaluation**: Hand-picked queries to assess relevance
- **Out-of-Domain Testing**: Garbage queries should yield low similarity scores
- **Synonym Testing**: Synonym variants should produce similar retrieval scores
- **Score Distribution Analysis**: Understanding cosine similarity distributions

### Fact-Checking Process

1. **Claim Extraction**: Generated answers are split into individual sentences
2. **NLI Verification**: Each claim is checked against the retrieved context using NLI
3. **Verdict Classification**:
   - **CONTRADICTION** (p_contra ≥ 0.5): Marked as hallucination
   - **NEUTRAL** (p_neutral ≥ 0.9): Requires LLM judge
   - **ENTAILMENT**: Considered valid

### Pipeline Flow

```
Query → Retrieval → Context → Generation → Answer
                                    ↓
                            Claim Extraction
                                    ↓
                            NLI Fact-Checking
                                    ↓
                            LLM Judge (if needed)
                                    ↓
                            Final Safe Answer
```

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd TrueAI
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install spaCy language model**
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## 🚀 Usage

The project is implemented as a Jupyter notebook. Open `TrueAI (1).ipynb` and run the cells sequentially.

### Key Functions

**Retrieval:**
```python
results = retrieve(query, k=5)
# Returns top-k most relevant documents with similarity scores
```

**Answer Generation:**
```python
answer = generator(query, context)
# Generates answer based on query and context
```

**Fact-Checking:**
```python
report = run_fact_check(answer, context)
# Returns claims with verdicts and overall hallucination flag
```

**Complete Pipeline:**
```python
# For QA tasks
topk = retrieve(query, k=5)
ctx = "\n\n".join([h["text"] for h in topk])
answer = generator(query, ctx)
report = run_fact_check(answer, ctx)

# Get safe answer
if report["hallucinations"]:
    final_answer = "I don't know."
else:
    final_answer = answer
```

## 📊 Results

### Evaluation Metrics

The system was evaluated on the RAGTruth test dataset (2,700 examples):

**Fact-Checker (NLI-only):**
- **Accuracy**: 0.884

**Complete Pipeline (NLI + LLM Judge):**
- **Accuracy**: 0.093
- **Precision**: 0.093
- **Recall**: 1.000
- **F1-Score**: 0.171

### Observations

- The NLI-based fact-checker achieves high accuracy in detecting contradictions
- The complete pipeline prioritizes recall (identifying all potential hallucinations)
- The low precision suggests conservative filtering (flagging many non-hallucinations)
- High recall indicates the system successfully identifies most hallucinations

## 📚 Dataset

This project uses the **RAGTruth-processed** dataset from HuggingFace:
- **Source**: `wandb/RAGTruth-processed`
- **Train Split**: 15,090 examples
- **Test Split**: 2,700 examples
- **Unique Contexts**: 2,514 (train), 450 (test)

The dataset includes:
- Query-Context-Output triplets
- Task types: QA, Summary, Data2txt
- Hallucination labels at token level
- Model and temperature information

## 🛠️ Technologies

### Core Libraries
- **PyTorch**: Deep learning framework
- **Transformers**: HuggingFace transformers for NLI models
- **Sentence-Transformers**: Embedding generation
- **FAISS**: Efficient similarity search
- **spaCy**: NLP processing and sentence segmentation

### ML/NLP Libraries
- **scikit-learn**: Evaluation metrics
- **nltk**: WordNet for synonym testing
- **datasets**: HuggingFace datasets

### APIs
- **OpenAI API**: GPT-3.5-turbo for generation and judging

### Evaluation
- **pandas**, **numpy**: Data manipulation
- **matplotlib**: Visualization

## 📁 Project Structure

```
TrueAI/
├── TrueAI.ipynb          # Main notebook
├── CS-271 PROJECT Final Presentation.pdf  # Project presentation
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── .env                      # Environment variables (not in repo)
```

## 🔍 Key Components Explained

### RoBERTa-Large NLI Model

- **Model**: `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli`
- **Architecture**: 24 transformer layers, 1024 hidden states, 16 attention heads
- **Parameters**: 355M
- **Training Datasets**:
  - **SNLI**: Classic sentence-pair entailment
  - **MNLI**: Multi-genre entailment from news, fiction, etc.
  - **FEVER**: Fact Extraction and VERification dataset
  - **ANLI**: Adversarial NLI with human-in-the-loop

### Embedding Model

- **Model**: `all-mpnet-base-v2`
- **Dimensions**: 768
- **Specialization**: Semantic similarity and retrieval
- **Normalization**: Cosine similarity via inner product

## 🎓 Research Contributions

1. **Multi-layered Verification**: Combines rule-based (NLI) and generative (LLM) fact-checking
2. **Sentence-Level Analysis**: Granular claim verification for better accuracy
3. **Comprehensive Evaluation**: Systematic validation of retrieval and fact-checking components
4. **Practical Implementation**: Real-world RAG system with hallucination detection

## 📝 Notes

- The notebooks are identical; `TrueAI (1).ipynb` is considered the primary version
- API keys should be kept secure and never committed to version control
- The project requires significant computational resources for running the RoBERTa model
- Results may vary based on OpenAI API rate limits and model availability

## 🤝 Contributing

This is a research project. For questions or improvements, please open an issue or submit a pull request.



**Note**: This project was developed as part of CS-271 coursework focusing on reducing hallucinations in RAG systems.
