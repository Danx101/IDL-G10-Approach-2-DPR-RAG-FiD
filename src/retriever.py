"""
Dense Passage Retriever (DPR) Implementation

Based on Karpukhin et al. (2020) "Dense Passage Retrieval for Open-Domain Question Answering"
and the RAG paper by Lewis et al. (2020).

The retriever uses a bi-encoder architecture:
- Query encoder: BERT_q(x) -> q(x)
- Document encoder: BERT_d(z) -> d(z)
- Relevance score: p(z|x) ∝ exp(d(z)^T @ q(x))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    DPRQuestionEncoder,
    DPRContextEncoder,
    DPRQuestionEncoderTokenizer,
    DPRContextEncoderTokenizer,
    AutoModel,
    AutoTokenizer,
)
from typing import List, Tuple, Optional, Dict, Union
import numpy as np


class DenseRetriever(nn.Module):
    """
    Dense Passage Retriever using bi-encoder architecture.

    The retriever computes relevance scores as the inner product between
    query and document embeddings:
        p_η(z|x) ∝ exp(d(z)^T @ q(x))

    where d(z) = BERT_d(z) and q(x) = BERT_q(x)
    """

    def __init__(
        self,
        question_encoder_name: str = "facebook/dpr-question_encoder-single-nq-base",
        context_encoder_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
        max_query_length: int = 256,
        max_context_length: int = 256,
        device: Optional[str] = None,
    ):
        """
        Initialize the Dense Retriever.

        Args:
            question_encoder_name: HuggingFace model name for query encoder
            context_encoder_name: HuggingFace model name for document encoder
            max_query_length: Maximum token length for queries
            max_context_length: Maximum token length for documents
            device: Device to use ('cuda' or 'cpu')
        """
        super().__init__()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_query_length = max_query_length
        self.max_context_length = max_context_length

        # Load DPR encoders
        self.question_encoder = DPRQuestionEncoder.from_pretrained(question_encoder_name)
        self.context_encoder = DPRContextEncoder.from_pretrained(context_encoder_name)

        # Load tokenizers
        self.question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(question_encoder_name)
        self.context_tokenizer = DPRContextEncoderTokenizer.from_pretrained(context_encoder_name)

        self.question_encoder.to(self.device)
        self.context_encoder.to(self.device)

        # Embedding dimension (BERT-base = 768)
        self.embedding_dim = self.question_encoder.config.hidden_size

    def encode_queries(
        self,
        queries: List[str],
        batch_size: int = 32,
    ) -> torch.Tensor:
        """
        Encode queries into dense vectors.

        Args:
            queries: List of query strings
            batch_size: Batch size for encoding

        Returns:
            Query embeddings of shape (num_queries, embedding_dim)
        """
        self.question_encoder.eval()
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(queries), batch_size):
                batch_queries = queries[i:i + batch_size]

                # Tokenize queries
                inputs = self.question_tokenizer(
                    batch_queries,
                    max_length=self.max_query_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Get embeddings (pooler output)
                outputs = self.question_encoder(**inputs)
                embeddings = outputs.pooler_output  # (batch_size, hidden_size)

                all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

    def encode_contexts(
        self,
        contexts: List[str],
        titles: Optional[List[str]] = None,
        batch_size: int = 32,
    ) -> torch.Tensor:
        """
        Encode documents/contexts into dense vectors.

        Args:
            contexts: List of document text strings
            titles: Optional list of document titles (concatenated with context)
            batch_size: Batch size for encoding

        Returns:
            Context embeddings of shape (num_contexts, embedding_dim)
        """
        self.context_encoder.eval()
        all_embeddings = []

        # Optionally prepend titles to contexts
        if titles is not None:
            contexts = [f"{title} [SEP] {ctx}" for title, ctx in zip(titles, contexts)]

        with torch.no_grad():
            for i in range(0, len(contexts), batch_size):
                batch_contexts = contexts[i:i + batch_size]

                # Tokenize contexts
                inputs = self.context_tokenizer(
                    batch_contexts,
                    max_length=self.max_context_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Get embeddings (pooler output)
                outputs = self.context_encoder(**inputs)
                embeddings = outputs.pooler_output  # (batch_size, hidden_size)

                all_embeddings.append(embeddings.cpu())

        return torch.cat(all_embeddings, dim=0)

    def compute_relevance_scores(
        self,
        query_embeddings: torch.Tensor,
        context_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute relevance scores as inner product between query and context embeddings.

        p_η(z|x) ∝ exp(d(z)^T @ q(x))

        Args:
            query_embeddings: (num_queries, embedding_dim)
            context_embeddings: (num_contexts, embedding_dim)

        Returns:
            Relevance scores of shape (num_queries, num_contexts)
        """
        # Inner product: (num_queries, num_contexts)
        scores = torch.matmul(query_embeddings, context_embeddings.T)
        return scores

    def retrieve(
        self,
        queries: List[str],
        context_embeddings: torch.Tensor,
        top_k: int = 5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieve top-k documents for each query.

        Args:
            queries: List of query strings
            context_embeddings: Pre-computed context embeddings
            top_k: Number of documents to retrieve

        Returns:
            Tuple of (scores, indices) both of shape (num_queries, top_k)
        """
        query_embeddings = self.encode_queries(queries)
        scores = self.compute_relevance_scores(query_embeddings, context_embeddings)

        # Get top-k scores and indices
        top_scores, top_indices = torch.topk(scores, k=min(top_k, scores.size(1)), dim=1)

        return top_scores, top_indices

    def forward(
        self,
        query_input_ids: torch.Tensor,
        query_attention_mask: torch.Tensor,
        context_input_ids: torch.Tensor,
        context_attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for training the retriever.

        Args:
            query_input_ids: (batch_size, query_seq_len)
            query_attention_mask: (batch_size, query_seq_len)
            context_input_ids: (batch_size, num_contexts, context_seq_len)
            context_attention_mask: (batch_size, num_contexts, context_seq_len)

        Returns:
            Tuple of (query_embeddings, context_embeddings, scores)
        """
        batch_size = query_input_ids.size(0)
        num_contexts = context_input_ids.size(1)

        # Encode queries
        query_outputs = self.question_encoder(
            input_ids=query_input_ids,
            attention_mask=query_attention_mask,
        )
        query_embeddings = query_outputs.pooler_output  # (batch_size, hidden_size)

        # Flatten contexts for batch processing
        flat_context_input_ids = context_input_ids.view(-1, context_input_ids.size(-1))
        flat_context_attention_mask = context_attention_mask.view(-1, context_attention_mask.size(-1))

        # Encode contexts
        context_outputs = self.context_encoder(
            input_ids=flat_context_input_ids,
            attention_mask=flat_context_attention_mask,
        )
        context_embeddings = context_outputs.pooler_output  # (batch_size * num_contexts, hidden_size)
        context_embeddings = context_embeddings.view(batch_size, num_contexts, -1)

        # Compute scores: (batch_size, num_contexts)
        # query: (batch_size, 1, hidden_size) @ context: (batch_size, hidden_size, num_contexts)
        scores = torch.bmm(
            query_embeddings.unsqueeze(1),
            context_embeddings.transpose(1, 2)
        ).squeeze(1)

        return query_embeddings, context_embeddings, scores


class DenseRetrieverWithIndex:
    """
    Dense Retriever with FAISS index for efficient similarity search.

    This class wraps the DenseRetriever and adds FAISS indexing for
    Maximum Inner Product Search (MIPS) over millions of documents.
    """

    def __init__(
        self,
        retriever: DenseRetriever,
        index: Optional["faiss.Index"] = None,
        documents: Optional[List[Dict]] = None,
    ):
        """
        Initialize retriever with index.

        Args:
            retriever: DenseRetriever instance
            index: Pre-built FAISS index (optional)
            documents: List of document dicts with 'text' and optionally 'title'
        """
        self.retriever = retriever
        self.index = index
        self.documents = documents or []

    def build_index(
        self,
        documents: List[Dict],
        batch_size: int = 32,
        use_gpu: bool = False,
    ) -> None:
        """
        Build FAISS index from documents.

        Args:
            documents: List of dicts with 'text' and optionally 'title'
            batch_size: Batch size for encoding
            use_gpu: Whether to use GPU for FAISS
        """
        import faiss

        self.documents = documents

        # Extract texts and titles
        texts = [doc["text"] for doc in documents]
        titles = [doc.get("title", "") for doc in documents]

        # Encode all documents
        print(f"Encoding {len(documents)} documents...")
        embeddings = self.retriever.encode_contexts(
            texts,
            titles=titles if any(titles) else None,
            batch_size=batch_size,
        )
        embeddings = embeddings.numpy().astype(np.float32)

        # Build FAISS index for inner product search
        embedding_dim = embeddings.shape[1]

        # Use IndexFlatIP for exact inner product search
        # For large corpora, use IndexHNSWFlat for approximate search
        if len(documents) > 100000:
            # Use HNSW for large corpora (faster but approximate)
            self.index = faiss.IndexHNSWFlat(embedding_dim, 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = 128
        else:
            # Use exact search for smaller corpora
            self.index = faiss.IndexFlatIP(embedding_dim)

        # Normalize embeddings for inner product search
        faiss.normalize_L2(embeddings)

        # Add embeddings to index
        self.index.add(embeddings)

        print(f"Built index with {self.index.ntotal} vectors")

    def retrieve(
        self,
        queries: List[str],
        top_k: int = 5,
    ) -> List[List[Dict]]:
        """
        Retrieve top-k documents for each query.

        Args:
            queries: List of query strings
            top_k: Number of documents to retrieve

        Returns:
            List of lists of retrieved documents with scores
        """
        import faiss

        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        # Encode queries
        query_embeddings = self.retriever.encode_queries(queries)
        query_embeddings = query_embeddings.numpy().astype(np.float32)
        faiss.normalize_L2(query_embeddings)

        # Search index
        scores, indices = self.index.search(query_embeddings, top_k)

        # Gather results
        results = []
        for i, (doc_scores, doc_indices) in enumerate(zip(scores, indices)):
            query_results = []
            for score, idx in zip(doc_scores, doc_indices):
                if idx >= 0:  # Valid index
                    doc = self.documents[idx].copy()
                    doc["score"] = float(score)
                    doc["index"] = int(idx)
                    query_results.append(doc)
            results.append(query_results)

        return results

    def save_index(self, path: str) -> None:
        """Save FAISS index to disk."""
        import faiss
        faiss.write_index(self.index, path)

    def load_index(self, path: str) -> None:
        """Load FAISS index from disk."""
        import faiss
        self.index = faiss.read_index(path)


class BM25Retriever:
    """
    BM25 retriever baseline for comparison.

    BM25 uses word overlap-based scoring as opposed to dense retrieval.
    """

    def __init__(self, documents: Optional[List[Dict]] = None):
        """
        Initialize BM25 retriever.

        Args:
            documents: List of dicts with 'text' and optionally 'title'
        """
        self.documents = documents or []
        self.bm25 = None
        self.tokenized_corpus = None

    def build_index(self, documents: List[Dict]) -> None:
        """
        Build BM25 index from documents.

        Args:
            documents: List of dicts with 'text' and optionally 'title'
        """
        from rank_bm25 import BM25Okapi

        self.documents = documents

        # Tokenize documents (simple whitespace tokenization)
        self.tokenized_corpus = []
        for doc in documents:
            text = doc.get("title", "") + " " + doc["text"]
            tokens = text.lower().split()
            self.tokenized_corpus.append(tokens)

        # Build BM25 index
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"Built BM25 index with {len(documents)} documents")

    def retrieve(
        self,
        queries: List[str],
        top_k: int = 5,
    ) -> List[List[Dict]]:
        """
        Retrieve top-k documents for each query using BM25.

        Args:
            queries: List of query strings
            top_k: Number of documents to retrieve

        Returns:
            List of lists of retrieved documents with scores
        """
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index() first.")

        results = []
        for query in queries:
            # Tokenize query
            query_tokens = query.lower().split()

            # Get BM25 scores
            scores = self.bm25.get_scores(query_tokens)

            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]

            query_results = []
            for idx in top_indices:
                doc = self.documents[idx].copy()
                doc["score"] = float(scores[idx])
                doc["index"] = int(idx)
                query_results.append(doc)

            results.append(query_results)

        return results
