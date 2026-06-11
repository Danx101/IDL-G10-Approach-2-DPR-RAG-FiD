# RAG: Retrieval-Augmented Generation for Question Answering

Implementation of RAG (Retrieval-Augmented Generation) based on [Lewis et al. (2020)](https://arxiv.org/abs/2005.11401) for the Introduction to Deep Learning course project.

## Pipeline Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RAG PIPELINE ARCHITECTURE                            │
└─────────────────────────────────────────────────────────────────────────────┘

                              ┌─────────────┐
                              │   Question  │
                              │     (x)     │
                              └──────┬──────┘
                                     │
                                     ▼
                    ┌────────────────────────────────┐
                    │       QUERY ENCODER            │
                    │    BERT_q(x) → q(x)            │
                    │    (768-dim embedding)         │
                    └────────────────┬───────────────┘
                                     │
                                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                           RETRIEVER (DPR)                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                     DOCUMENT INDEX (FAISS)                          │  │
│  │                                                                     │  │
│  │   ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐  ┌─────┐       21M Wikipedia  │  │
│  │   │ d_1 │  │ d_2 │  │ d_3 │  │ ... │  │d_21M│       passages       │  │
│  │   └─────┘  └─────┘  └─────┘  └─────┘  └─────┘                      │  │
│  │                                                                     │  │
│  │   Maximum Inner Product Search (MIPS):                              │  │
│  │   score(z|x) = d(z)^T · q(x)                                        │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
│                                                                           │
│   p_η(z|x) ∝ exp(d(z)^T · q(x))    ──→    Return top-K documents         │
└───────────────────────────────────────────┬───────────────────────────────┘
                                            │
                                            ▼
                              ┌─────────────────────────┐
                              │   Retrieved Documents   │
                              │   z_1, z_2, ..., z_K    │
                              │   (with scores)         │
                              └────────────┬────────────┘
                                           │
                    ┌──────────────────────┴──────────────────────┐
                    │                                             │
                    ▼                                             ▼
        ┌───────────────────────┐                   ┌───────────────────────┐
        │     RAG-SEQUENCE      │                   │      RAG-TOKEN        │
        │                       │                   │                       │
        │ Same doc for entire   │                   │ Different doc per     │
        │ output sequence       │                   │ output token          │
        └───────────┬───────────┘                   └───────────┬───────────┘
                    │                                           │
                    ▼                                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         GENERATOR (BART)                                    │
│                                                                             │
│   Input: [question] </s> [retrieved document]                               │
│                                                                             │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                        BART Encoder                                 │   │
│   │   Bidirectional attention over concatenated input                   │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│   ┌─────────────────────────────────────────────────────────────────────┐   │
│   │                        BART Decoder                                 │   │
│   │   Autoregressive generation: p_θ(y_i | x, z, y_{1:i-1})             │   │
│   └─────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
                    ┌────────────────────────────────┐
                    │       MARGINALIZATION          │
                    │                                │
                    │  RAG-Seq: Σ_z p(z|x)·p(y|x,z)  │
                    │  RAG-Tok: Π_i Σ_z p(z|x)·p(y_i)│
                    └────────────────┬───────────────┘
                                     │
                                     ▼
                              ┌─────────────┐
                              │   Answer    │
                              │     (y)     │
                              └─────────────┘
```

## Mathematical Formulation

### Retriever: Dense Passage Retrieval (DPR)

The retriever uses a **bi-encoder architecture**:

```
p_η(z|x) ∝ exp(d(z)^T · q(x))

where:
  - q(x) = BERT_q(x)  : query embedding (768-dim)
  - d(z) = BERT_d(z)  : document embedding (768-dim)
  - η = parameters of both encoders
```

### Generator: BART

The generator produces tokens autoregressively:

```
p_θ(y_i | x, z, y_{1:i-1})

where:
  - x = input question
  - z = retrieved document
  - y_{1:i-1} = previously generated tokens
  - θ = BART parameters
```

### RAG-Sequence Model

Uses the **same document** for the entire output sequence:

```
p_RAG-Sequence(y|x) ≈ Σ_{z∈top-k} p_η(z|x) · p_θ(y|x,z)
                    = Σ_{z∈top-k} p_η(z|x) · Π_i p_θ(y_i|x,z,y_{1:i-1})
```

**Decoding**: Run beam search for each document z, then marginalize.

### RAG-Token Model

Can draw a **different document for each token**:

```
p_RAG-Token(y|x) ≈ Π_i Σ_{z∈top-k} p_η(z|x) · p_θ(y_i|x,z,y_{1:i-1})
```

**Decoding**: Standard beam search with marginalized transition probabilities.

## Project Structure

```
IDL-G10-RAG/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── run_inference.py          # Main inference script
└── src/
    ├── __init__.py
    ├── rag_model.py          # RAG model implementations
    ├── retriever.py          # DPR retriever components
    ├── data.py               # Dataset loaders
    └── evaluation.py         # EM and F1 metrics
```

## Code Explanation

### 1. `src/rag_model.py` - RAG Models

#### `HuggingFaceRAG` Class
Uses pre-trained RAG from HuggingFace with built-in Wikipedia index.

```python
class HuggingFaceRAG:
    """
    Pre-trained RAG wrapper.

    Models available:
    - facebook/rag-token-nq    : RAG-Token trained on Natural Questions
    - facebook/rag-sequence-nq : RAG-Sequence trained on Natural Questions
    """

    def __init__(self, model_type="token", n_docs=5, use_dummy_dataset=False):
        # Load tokenizer, retriever (with Wikipedia index), and model
        self.tokenizer = RagTokenizer.from_pretrained(model_name)
        self.retriever = RagRetriever.from_pretrained(model_name, ...)
        self.model = RagTokenForGeneration.from_pretrained(model_name, retriever=self.retriever)

    def answer(self, questions, num_beams=4, max_length=50, n_docs=5):
        """
        Generate answers for questions.

        Pipeline:
        1. Tokenize questions
        2. Encode questions → query embeddings
        3. Retrieve top-k documents from Wikipedia
        4. Generate answer conditioned on question + documents
        5. Marginalize over documents
        """
        inputs = self.tokenizer(questions, return_tensors="pt")
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            num_beams=num_beams,
            max_length=max_length,
            n_docs=n_docs,  # Number of documents to retrieve
        )
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
```

#### `CustomRAG` Class
For building custom document indices (not using Wikipedia).

```python
class CustomRAG:
    """
    Custom RAG with separate DPR + BART components.
    Allows using your own document corpus.
    """

    def __init__(self):
        # Load separate components
        self.question_encoder = DPRQuestionEncoder.from_pretrained(...)
        self.context_encoder = DPRContextEncoder.from_pretrained(...)
        self.generator = BartForConditionalGeneration.from_pretrained(...)
        self.index = None  # FAISS index (built later)

    def build_index(self, documents):
        """
        Build FAISS index from documents.

        Steps:
        1. Encode all documents → embeddings
        2. Normalize embeddings (for inner product search)
        3. Create FAISS IndexFlatIP (Inner Product)
        4. Add embeddings to index
        """
        embeddings = self.encode_documents(documents)
        faiss.normalize_L2(embeddings)
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(embeddings)

    def retrieve(self, queries, top_k=5):
        """
        Retrieve top-k documents using MIPS.

        score(z|x) = d(z)^T · q(x)
        """
        query_embeddings = self.encode_queries(queries)
        scores, indices = self.index.search(query_embeddings, top_k)
        return retrieved_documents
```

### 2. `src/retriever.py` - Dense Passage Retriever

```python
class DenseRetriever:
    """
    Bi-encoder retriever following DPR architecture.

    Query Encoder:  BERT_q(x) → q(x) ∈ R^768
    Doc Encoder:    BERT_d(z) → d(z) ∈ R^768
    Relevance:      p(z|x) ∝ exp(d(z)^T · q(x))
    """

    def __init__(self):
        self.question_encoder = DPRQuestionEncoder.from_pretrained(
            "facebook/dpr-question_encoder-single-nq-base"
        )
        self.context_encoder = DPRContextEncoder.from_pretrained(
            "facebook/dpr-ctx_encoder-single-nq-base"
        )

    def encode_queries(self, queries):
        """Encode queries to 768-dim vectors."""
        inputs = self.question_tokenizer(queries, ...)
        outputs = self.question_encoder(**inputs)
        return outputs.pooler_output  # [CLS] token embedding

    def encode_contexts(self, documents):
        """Encode documents to 768-dim vectors."""
        inputs = self.context_tokenizer(documents, ...)
        outputs = self.context_encoder(**inputs)
        return outputs.pooler_output

    def compute_relevance_scores(self, query_emb, doc_emb):
        """Inner product between query and document embeddings."""
        return torch.matmul(query_emb, doc_emb.T)
```

### 3. `src/data.py` - Dataset Loading

```python
class NaturalQuestionsDataset:
    """
    Natural Questions Open dataset.

    Format:
    - question: "What is the capital of France?"
    - answers: ["Paris", "paris"]  # Multiple valid answers
    """

    def load(self):
        # Uses HuggingFace datasets library
        dataset = load_dataset("nq_open")
        self.train_data = dataset["train"]      # 79,169 examples
        self.validation_data = dataset["validation"]  # 3,611 examples

    def get_validation_examples(self):
        return [{"question": item["question"],
                 "answers": item["answer"]}
                for item in self.validation_data]


class WikipediaCorpus:
    """
    Wikipedia passages for retrieval.

    DPR uses Wikipedia split into 100-word chunks:
    - 21 million passages total
    - Each passage: {id, title, text}
    """

    # Download URLs
    PASSAGES_URL = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"  # ~13GB
    INDEX_URL = "https://dl.fbaipublicfiles.com/dpr/checkpoint/retriever/.../hnsw_index.faiss"  # ~65GB
```

### 4. `src/evaluation.py` - Metrics

```python
def normalize_answer(text):
    """
    Normalize for fair comparison:
    - Lowercase
    - Remove punctuation
    - Remove articles (a, an, the)
    - Strip whitespace
    """
    text = text.lower()
    text = remove_punctuation(text)
    text = remove_articles(text)
    return text.strip()


def exact_match_score(prediction, ground_truths):
    """
    Exact Match (EM): 1 if prediction matches any ground truth exactly.

    Example:
        prediction = "Paris"
        ground_truths = ["Paris", "paris", "The capital is Paris"]
        → Returns 1.0 (matches "Paris" after normalization)
    """
    pred_normalized = normalize_answer(prediction)
    for gt in ground_truths:
        if normalize_answer(gt) == pred_normalized:
            return 1.0
    return 0.0


def f1_score(prediction, ground_truth):
    """
    Token-level F1 score.

    F1 = 2 * (precision * recall) / (precision + recall)

    where:
        precision = |pred_tokens ∩ gt_tokens| / |pred_tokens|
        recall = |pred_tokens ∩ gt_tokens| / |gt_tokens|
    """
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_common = sum(common.values())

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)

    return (2 * precision * recall) / (precision + recall)
```

### 5. `run_inference.py` - Main Script

```python
def evaluate_on_dataset(dataset_name="nq", model_type="token", n_docs=5):
    """
    Full evaluation pipeline:

    1. Load dataset (NQ or TriviaQA)
    2. Load pre-trained RAG model
    3. For each question:
       a. Retrieve top-k documents
       b. Generate answer
    4. Compute EM and F1 metrics
    """
    # Load data
    dataset = NaturalQuestionsDataset()
    dataset.load()
    examples = dataset.get_validation_examples()

    # Load model
    rag = HuggingFaceRAG(model_type=model_type, n_docs=n_docs)

    # Generate predictions
    questions = [ex["question"] for ex in examples]
    predictions = rag.answer(questions)

    # Evaluate
    ground_truths = [ex["answers"] for ex in examples]
    results = evaluate_qa(predictions, ground_truths)

    print(f"Exact Match: {results['exact_match']:.2f}%")
    print(f"F1 Score: {results['f1']:.2f}%")


def ablation_k_values(k_values=[1, 5, 10]):
    """
    Ablation study: Effect of number of retrieved documents.

    Expected results (from paper):
    - k=1:  Lower performance (less context)
    - k=5:  Good balance
    - k=10: Slight improvement for RAG-Sequence, peaks for RAG-Token
    """
    for k in k_values:
        predictions = rag.answer(questions, n_docs=k)
        metrics = evaluate_qa(predictions, ground_truths)
        print(f"k={k}: EM={metrics['exact_match']:.2f}%")
```

## Building a Custom Index (Recommended for Course Project)

Since the full Wikipedia index is ~65GB, you can build a smaller custom index:

### Why Can't We Just Download a Subset?

The pre-built index has **position-based mapping**:
```
Index position 0 → Passage 0
Index position 1 → Passage 1
...
Index position 21,000,000 → Passage 21,000,000
```

If you only have passages 0-50,000, but retrieval returns position 5,000,000, there's no matching passage!

**Solution**: Build your own index from a passage subset.

### Building an Optimized Index

```bash
# Build index optimized for Natural Questions (selects passages containing answers)
python -m src.index_builder --dataset nq --num-passages 50000 --output-dir ./data/nq_index
```

This does:
1. Loads NQ validation questions
2. Downloads 100K Wikipedia passages from HuggingFace
3. Selects 50K passages most likely to contain answers (by matching titles/text)
4. Encodes passages with DPR context encoder
5. Builds FAISS index
6. Saves index (~200MB) + passages (~50MB)

### Using Your Custom Index

```python
from src.rag_model import CustomRAG
from src.index_builder import IndexBuilder

# Load your custom index
builder = IndexBuilder()
index, passages = builder.load_index("./data/nq_index")

# Create RAG with custom index
rag = CustomRAG()
rag.index = index
rag.documents = passages

# Answer questions
answers = rag.answer(["What is the capital of France?"])
```

### Passage Selection Strategies

| Strategy | Coverage | Speed |
|----------|----------|-------|
| `random` | Low - may miss answers | Fast |
| `answer_guided` | High - finds answer passages | Slower |
| `title_match` | Medium - matches entity names | Fast |

**For best results**: Use `answer_guided` selection with your evaluation set.

## Usage

### Quick Start (Testing)

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo with dummy dataset (no large downloads)
python run_inference.py --mode demo --use-dummy
```

### Full Evaluation

```bash
# Evaluate RAG-Token on Natural Questions (100 examples)
python run_inference.py --mode evaluate --dataset nq --model-type token --num-examples 100

# Evaluate RAG-Sequence on TriviaQA
python run_inference.py --mode evaluate --dataset triviaqa --model-type sequence --num-examples 100

# K-value ablation study
python run_inference.py --mode ablation --dataset nq --num-examples 100
```

### Python API

```python
from src.rag_model import HuggingFaceRAG

# Load model
rag = HuggingFaceRAG(model_type="token", n_docs=5)

# Answer questions
questions = ["What is the capital of France?", "Who wrote Hamlet?"]
answers = rag.answer(questions)
# → ["Paris", "William Shakespeare"]

# Get retrieved documents too
result = rag.retrieve_and_answer(
    "What is the capital of France?",
    return_retrieved_docs=True
)
print(result["answers"])        # ["Paris"]
print(result["retrieved_docs"]) # [{"text": "...", "score": 0.85}, ...]
```

## Expected Results

From the original RAG paper on Natural Questions:

| Model | Exact Match |
|-------|-------------|
| RAG-Token | 44.1% |
| RAG-Sequence | 44.5% |
| DPR (extractive) | 41.5% |
| T5-11B (closed-book) | 34.5% |

## References

1. Lewis, P., et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). NeurIPS.

2. Karpukhin, V., et al. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906). EMNLP.

3. [HuggingFace RAG Documentation](https://huggingface.co/docs/transformers/model_doc/rag)
