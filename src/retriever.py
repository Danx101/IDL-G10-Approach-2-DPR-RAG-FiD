"""
Dense Passage Retriever (DPR) with Pre-built FAISS Index

Based on Karpukhin et al. (2020) "Dense Passage Retrieval for Open-Domain Question Answering"

Uses the pre-built Facebook DPR index from HuggingFace (21M Wikipedia passages).
"""

import torch
import numpy as np
from transformers import (
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizer,
)
from typing import List, Optional, Dict


class DPRRetriever:
    """
    DPR retriever using pre-built Facebook FAISS index (IVF4096+HNSW128+PQ128).

    This uses the pre-trained DPR question encoder with the pre-built index from
    the facebook/wiki_dpr HuggingFace dataset.

    Index details:
    - IVF4096: 4096 inverted file clusters
    - HNSW128: Hierarchical navigable small world graph for coarse quantizer
    - PQ128: Product quantization with 128 subquantizers
    - 21M passages, 768-dim embeddings, ~2.7GB on disk
    """

    def __init__(
        self,
        passage_store_path: str,
        index_path: Optional[str] = None,
        device: Optional[str] = None,
        nprobe: int = 64,
    ):
        """
        Initialize DPR retriever with pre-built FAISS index.

        Args:
            passage_store_path: Path to SQLite passage store database
            index_path: Path to FAISS index file (auto-detected if None)
            device: Device for question encoder ('cuda', 'mps', 'cpu')
            nprobe: Number of clusters to search (higher = more accurate, slower)
        """
        import sqlite3
        import os
        from src import get_device

        self.device = get_device(device)
        self.nprobe = nprobe

        # IMPORTANT: Load DPR question encoder FIRST (before FAISS)
        # Loading FAISS first causes segfaults on Apple Silicon due to memory allocation conflicts
        print("Loading DPR question encoder...")
        self.question_encoder = DPRQuestionEncoder.from_pretrained(
            "facebook/dpr-question_encoder-single-nq-base"
        )
        self.question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
            "facebook/dpr-question_encoder-single-nq-base"
        )
        self.question_encoder.to(self.device)
        self.question_encoder.eval()

        # Now load FAISS index AFTER encoder
        import faiss

        if index_path is None:
            # Auto-detect from HuggingFace cache
            cache_path = os.path.expanduser(
                "~/.cache/huggingface/hub/datasets--facebook--wiki_dpr/"
                "snapshots/0ae2454140a2d6864475c83f26e6dc9cd4ab9ce4/index/"
                "psgs_w100.nq.IVF4096_HNSW128_PQ128-IP-train.faiss"
            )
            if os.path.exists(cache_path):
                index_path = cache_path
            else:
                raise FileNotFoundError(
                    f"Pre-built DPR index not found at {cache_path}. "
                    "Download it from HuggingFace: datasets.load_dataset('facebook/wiki_dpr', 'psgs_w100.nq.no_index')"
                )

        print(f"Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(index_path)
        print(f"  Loaded index with {self.index.ntotal:,} vectors (dim={self.index.d})")

        # Set nprobe for IVF index (number of clusters to search)
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = nprobe
            print(f"  Set nprobe={nprobe}")

        # Load passage store for retrieving text
        self.passage_store_path = passage_store_path
        db_file = passage_store_path if passage_store_path.endswith('.db') else passage_store_path + '.db'
        print(f"Connecting to passage store at {db_file}...")
        self.conn = sqlite3.connect(db_file)
        self.cursor = self.conn.cursor()

        # Verify passage count matches index
        self.cursor.execute("SELECT COUNT(*) FROM passages")
        passage_count = self.cursor.fetchone()[0]
        print(f"  Passage store has {passage_count:,} passages")

        if passage_count != self.index.ntotal:
            print(f"  WARNING: Passage count ({passage_count:,}) != index count ({self.index.ntotal:,})")

        print("DPR retriever ready!")

    def encode_queries(self, queries: List[str], batch_size: int = 8) -> np.ndarray:
        """Encode queries using DPR question encoder."""
        all_embeddings = []

        # Process in small batches to avoid memory issues
        with torch.no_grad():
            for i in range(0, len(queries), batch_size):
                batch = queries[i:i + batch_size]

                inputs = self.question_tokenizer(
                    batch,
                    max_length=256,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                outputs = self.question_encoder(**inputs)
                embeddings = outputs.pooler_output.cpu().numpy().astype(np.float32)
                all_embeddings.append(embeddings)

        result = np.vstack(all_embeddings)
        return result

    def retrieve(
        self,
        queries: List[str],
        top_k: int = 5,
    ) -> List[List[Dict]]:
        """
        Retrieve top-k passages for each query using DPR.

        Args:
            queries: List of query strings
            top_k: Number of passages to retrieve per query

        Returns:
            List of lists of retrieved passages with scores.
            Each passage dict has: 'text', 'title', 'score', 'id'
        """
        import faiss
        import json

        # Encode queries
        query_embeddings = self.encode_queries(queries)

        # Normalize for inner product search (the index uses IP metric)
        faiss.normalize_L2(query_embeddings)

        # Search index
        scores, indices = self.index.search(query_embeddings, top_k)

        # Fetch passages from store
        results = []
        for query_idx in range(len(queries)):
            query_results = []
            for rank in range(top_k):
                passage_idx = int(indices[query_idx, rank])
                score = float(scores[query_idx, rank])

                if passage_idx < 0:  # Invalid index (can happen with IVF)
                    continue

                # FAISS index is 0-indexed, passage store uses 1-indexed IDs
                passage_id = passage_idx + 1

                try:
                    self.cursor.execute(
                        "SELECT data FROM passages WHERE id = ?",
                        (passage_id,)
                    )
                    row = self.cursor.fetchone()
                    if row:
                        passage = json.loads(row[0])
                        passage["score"] = score
                        passage["id"] = passage_id
                        query_results.append(passage)
                except Exception as e:
                    print(f"Error fetching passage {passage_id}: {e}")

            results.append(query_results)

        return results

    def close(self) -> None:
        """Close the SQLite connection."""
        if hasattr(self, 'conn') and self.conn is not None:
            self.conn.close()


# Backwards compatibility alias
DPRWithPrebuiltIndex = DPRRetriever
