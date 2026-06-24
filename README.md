# RAG Generator Comparison: FiD, RAG-Sequence, RAG-Token

**Project 10 - Introduction to Deep Learning 2026S**

This project implements and compares three Retrieval-Augmented Generation architectures for Open-Domain Question Answering using Dense Passage Retrieval (DPR) with a pre-built FAISS index over 21 million Wikipedia passages.

## Results Summary

Evaluated on 500 questions from Natural Questions Open dataset:

| Generator | k=1 | k=5 | k=10 | Time/Q |
|-----------|-----|-----|------|--------|
| **RAG-Token** | 21.80% | **27.40%** | 26.00% | 0.4-2.5s |
| RAG-Sequence | 19.80% | 26.20% | 26.20% | 0.7-6.7s |
| FiD | 17.40% | 25.40% | 25.60% | 0.7-1.4s |

**Key Finding**: RAG-Token performs best without fine-tuning due to explicit per-token marginalization. All architectures peak at k=5; additional documents add noise without task-specific training.

## Architecture Overview

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
│   Question  │────▶│  DPR Q-Encoder   │────▶│ FAISS Index │
│             │     │  (BERT-based)    │     │ (21M docs)  │
└─────────────┘     └──────────────────┘     └──────┬──────┘
                                                    │ top-k
                                                    ▼
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
│   Answer    │◀────│   Generator      │◀────│  Passages   │
│             │     │ (FiD/RAG-S/RAG-T)│     │  (SQLite)   │
└─────────────┘     └──────────────────┘     └─────────────┘
```

### Three Generator Architectures

| Architecture | Method | Best For |
|--------------|--------|----------|
| **FiD** | Encode docs separately, concatenate, single decoder pass | Fine-tuned models |
| **RAG-Sequence** | Generate per doc, marginalize sequence log-probs | Theoretically principled |
| **RAG-Token** | Per-token marginalization over documents | Off-the-shelf models |

## Project Structure

```
IDL-G10-Approach-2-DPR-RAG-FiD/
├── src/
│   ├── __init__.py          # Device utilities
│   ├── retriever.py         # DPR retriever with FAISS index
│   ├── rag_model.py         # FiD, RAG-Sequence, RAG-Token implementations
│   ├── data.py              # NQ dataset loader
│   └── evaluation.py        # EM and F1 metrics
├── results/                 # Experiment JSON outputs
│   ├── fid_k{1,5,10}_n500.json
│   ├── rag-sequence_k{1,5,10}_n500.json
│   └── rag-token_k{1,5,10}_n500.json
├── run_experiment.py        # Single experiment runner
├── run_all_experiments.py   # Batch experiment runner
├── PRESENTATION.md          # 15-min presentation slides & script
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Setup

### Prerequisites

- Python 3.10+
- ~24GB RAM (for FAISS index)
- ~50GB disk space (for passage database)

### Installation

```bash
# Clone repository
git clone https://github.com/Danx101/IDL-G10-Approach-2-DPR-RAG-FiD.git
cd IDL-G10-Approach-2-DPR-RAG-FiD

# Create conda environment
conda create -n rag-qa python=3.10
conda activate rag-qa

# Install dependencies
pip install -r requirements.txt
```

### Data Setup

The retrieval system requires:
1. **FAISS Index** (~2.7GB): Pre-built IVF4096+PQ128 index
2. **Passage Store** (~40GB): SQLite database with 21M Wikipedia passages

Download from Facebook's DPR release:
```bash
# Download FAISS index
wget https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz

# Build passage database (run once)
python build_passage_store.py
```

## Usage

### Run Single Experiment

```bash
python run_experiment.py --generator fid --k 5 --num-examples 100
```

### Run All Experiments

```bash
python run_all_experiments.py
```

This runs all 9 experiments (3 generators × 3 k values) on 500 questions.

### Python API

```python
from src.retriever import DPRRetriever
from src.rag_model import FusionInDecoder, RAGTokenGenerator, RAGSequenceGenerator

# Initialize retriever
retriever = DPRRetriever(
    passage_store_path="data/passage_store.db",
    index_path="data/faiss_index/index.faiss"
)

# Retrieve documents
question = "When was the last time anyone was on the moon?"
docs = retriever.retrieve([question], k=5)

# Generate answer with RAG-Token
generator = RAGTokenGenerator(model_name="google/flan-t5-large", device="mps")
answers = generator.generate([question], docs)
print(answers[0])  # "December 1972"
```

## Technical Details

### DPR Retriever

- **Question Encoder**: `facebook/dpr-question_encoder-single-nq-base` (BERT)
- **Index**: IVF4096+PQ128 for efficient search over 21M vectors
- **Compression**: 768-dim → 128 bytes (6× memory reduction)
- **Search**: ~30ms per query with nprobe=64

### Generators

All generators use `google/flan-t5-large` (780M parameters) **without fine-tuning**.

#### FiD (Fusion-in-Decoder)
```python
# Encode each doc separately, concatenate for decoder
encoder_outputs = [encode(q + doc_i) for doc_i in docs]
fused = concatenate(encoder_outputs)  # (1, k*seq_len, hidden)
answer = decode(fused)  # Cross-attention over all docs
```

#### RAG-Sequence
```python
# Generate per doc, marginalize
P(y|x) = Σ_z P(z|x) · P(y|x,z)
# Uses beam search per document, selects best hypothesis
```

#### RAG-Token
```python
# Per-token marginalization
P(y_t|x) = Σ_z P(z|x) · P(y_t|x,z,y_{<t})
# Greedy decoding with weighted probability mixture
```

### Apple Silicon Compatibility

For M1/M2/M3/M4 Macs, the code handles FAISS threading issues:
```python
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
```

Retriever runs on CPU, generators use MPS acceleration.

## Results Analysis

### Why RAG-Token Wins Without Fine-Tuning

1. **Explicit marginalization**: Forces consideration of all documents via weighted sum
2. **FiD needs training**: Cross-attention patterns must be learned
3. **RAG-Sequence assumption**: Fast Decoding assumes P(y|x,z_j)≈0 for non-source docs, which fails without training

### Why k=10 Doesn't Help

Without fine-tuning, additional documents add noise rather than signal. The original FiD paper achieved 51.4% EM with k=100, but that model was **fine-tuned on Natural Questions**.

### Comparison with Published Results

| Model | NQ (EM) | Fine-tuned |
|-------|---------|------------|
| FiD (paper, k=100) | 51.4% | Yes |
| RAG-Token (paper) | 44.5% | Yes |
| **RAG-Token (ours, k=5)** | **27.4%** | **No** |
| FiD (ours, k=10) | 25.6% | No |

## References

1. Lewis et al. (2020) "[Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)" - RAG
2. Izacard & Grave (2021) "[Leveraging Passage Retrieval with Generative Models](https://arxiv.org/abs/2007.01282)" - FiD
3. Karpukhin et al. (2020) "[Dense Passage Retrieval for Open-Domain QA](https://arxiv.org/abs/2004.04906)" - DPR
4. Kwiatkowski et al. (2019) "[Natural Questions: A Benchmark for QA Research](https://aclanthology.org/Q19-1026/)" - Dataset

## License

This project is for educational purposes as part of the Introduction to Deep Learning course (192.151) at TU Wien.
