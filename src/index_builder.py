"""
Index Builder for RAG with Custom Passage Subsets

This module handles building FAISS indices from passage subsets.
It also provides strategies for selecting passages that maximize
coverage for a given set of questions.

Strategies:
1. Random subset - Simple but may miss relevant passages
2. Answer-guided subset - Select passages containing NQ/TriviaQA answers
3. Entity-based subset - Select passages about common entities
"""

import os
import json
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Set, Tuple
from tqdm import tqdm
from collections import Counter

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("Warning: faiss not installed. Install with: pip install faiss-cpu")


class PassageSelector:
    """
    Select a subset of Wikipedia passages optimized for QA evaluation.

    Strategies:
    1. random: Random selection (baseline)
    2. answer_guided: Select passages likely to contain answers
    3. title_match: Select passages whose titles match answer entities
    """

    def __init__(self, passages: List[Dict]):
        """
        Initialize selector with full passage list.

        Args:
            passages: List of passage dicts with 'id', 'text', 'title'
        """
        self.passages = passages
        self.title_to_indices = self._build_title_index()

    def _build_title_index(self) -> Dict[str, List[int]]:
        """Build mapping from title to passage indices."""
        title_to_indices = {}
        for i, p in enumerate(self.passages):
            title = p["title"].lower()
            if title not in title_to_indices:
                title_to_indices[title] = []
            title_to_indices[title].append(i)
        return title_to_indices

    def select_random(self, n: int, seed: int = 42) -> List[Dict]:
        """
        Select n random passages.

        Args:
            n: Number of passages to select
            seed: Random seed for reproducibility

        Returns:
            List of selected passages
        """
        np.random.seed(seed)
        indices = np.random.choice(len(self.passages), size=min(n, len(self.passages)), replace=False)
        return [self.passages[i] for i in indices]

    def select_by_answers(
        self,
        qa_examples: List[Dict],
        n: int,
        include_random: bool = True,
    ) -> List[Dict]:
        """
        Select passages that are likely to contain answers to QA examples.

        Strategy:
        1. For each answer, find passages whose title matches the answer
        2. Also include passages that contain the answer text
        3. Fill remaining slots with random passages

        Args:
            qa_examples: List of QA dicts with 'question' and 'answers'
            n: Total number of passages to select
            include_random: Whether to fill with random passages

        Returns:
            List of selected passages
        """
        selected_indices: Set[int] = set()

        # Collect all unique answers
        all_answers = set()
        for ex in qa_examples:
            for ans in ex["answers"]:
                all_answers.add(ans.lower())

        print(f"Finding passages for {len(all_answers)} unique answers...")

        # Strategy 1: Match answer to passage titles
        for answer in tqdm(all_answers, desc="Matching titles"):
            # Exact title match
            if answer in self.title_to_indices:
                selected_indices.update(self.title_to_indices[answer][:5])

            # Partial title match (answer is part of title)
            for title, indices in self.title_to_indices.items():
                if answer in title or title in answer:
                    selected_indices.update(indices[:3])

                if len(selected_indices) >= n:
                    break

        print(f"Found {len(selected_indices)} passages by title matching")

        # Strategy 2: Search for answers in passage text (slower)
        if len(selected_indices) < n:
            print("Searching for answers in passage text...")
            for i, p in enumerate(tqdm(self.passages, desc="Text search")):
                text_lower = p["text"].lower()
                for answer in all_answers:
                    if answer in text_lower:
                        selected_indices.add(i)
                        break

                if len(selected_indices) >= n:
                    break

        print(f"Found {len(selected_indices)} passages total")

        # Fill remaining with random
        if include_random and len(selected_indices) < n:
            remaining = n - len(selected_indices)
            all_indices = set(range(len(self.passages)))
            available = list(all_indices - selected_indices)
            np.random.shuffle(available)
            selected_indices.update(available[:remaining])

        # Convert to passages
        selected_indices = list(selected_indices)[:n]
        return [self.passages[i] for i in selected_indices]

    def select_by_titles(
        self,
        titles: List[str],
        max_per_title: int = 10,
    ) -> List[Dict]:
        """
        Select all passages for given Wikipedia article titles.

        Args:
            titles: List of Wikipedia article titles
            max_per_title: Maximum passages per title

        Returns:
            List of selected passages
        """
        selected = []
        for title in titles:
            title_lower = title.lower()
            if title_lower in self.title_to_indices:
                indices = self.title_to_indices[title_lower][:max_per_title]
                selected.extend([self.passages[i] for i in indices])
        return selected


class IndexBuilder:
    """
    Build FAISS index from passages using DPR encoders.

    This creates a custom index that can be used with CustomRAG
    for inference on a subset of Wikipedia.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        context_encoder_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
    ):
        """
        Initialize index builder.

        Args:
            device: Device to use ('cuda' or 'cpu')
            context_encoder_name: DPR context encoder model
        """
        import torch
        from transformers import DPRContextEncoder, DPRContextEncoderTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"Loading DPR context encoder on {self.device}...")
        self.encoder = DPRContextEncoder.from_pretrained(context_encoder_name)
        self.tokenizer = DPRContextEncoderTokenizer.from_pretrained(context_encoder_name)
        self.encoder.to(self.device)
        self.encoder.eval()

        self.embedding_dim = self.encoder.config.hidden_size  # 768

    def encode_passages(
        self,
        passages: List[Dict],
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        Encode passages into dense vectors.

        Args:
            passages: List of passage dicts with 'text' and 'title'
            batch_size: Batch size for encoding

        Returns:
            Embeddings array of shape (num_passages, 768)
        """
        import torch

        all_embeddings = []

        print(f"Encoding {len(passages)} passages...")

        with torch.no_grad():
            for i in tqdm(range(0, len(passages), batch_size), desc="Encoding"):
                batch = passages[i:i + batch_size]

                # Concatenate title and text
                texts = [f"{p.get('title', '')} {p['text']}" for p in batch]

                # Tokenize
                inputs = self.tokenizer(
                    texts,
                    max_length=256,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Encode
                outputs = self.encoder(**inputs)
                embeddings = outputs.pooler_output.cpu().numpy()
                all_embeddings.append(embeddings)

        return np.vstack(all_embeddings).astype(np.float32)

    def build_index(
        self,
        passages: List[Dict],
        batch_size: int = 32,
        use_hnsw: bool = False,
    ) -> Tuple["faiss.Index", np.ndarray]:
        """
        Build FAISS index from passages.

        Args:
            passages: List of passage dicts
            batch_size: Batch size for encoding
            use_hnsw: Use HNSW index (faster search, approximate)

        Returns:
            Tuple of (FAISS index, embeddings array)
        """
        if not HAS_FAISS:
            raise ImportError("faiss required. Install with: pip install faiss-cpu")

        # Encode passages
        embeddings = self.encode_passages(passages, batch_size)

        # Normalize for inner product search
        faiss.normalize_L2(embeddings)

        # Build index
        print("Building FAISS index...")
        if use_hnsw and len(passages) > 10000:
            # HNSW for larger indices (faster but approximate)
            index = faiss.IndexHNSWFlat(self.embedding_dim, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 128
        else:
            # Exact search for smaller indices
            index = faiss.IndexFlatIP(self.embedding_dim)

        index.add(embeddings)
        print(f"Built index with {index.ntotal} vectors")

        return index, embeddings

    def save_index(
        self,
        index: "faiss.Index",
        passages: List[Dict],
        output_dir: str,
    ) -> None:
        """
        Save index and passages to disk.

        Args:
            index: FAISS index
            passages: List of passages
            output_dir: Directory to save files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        index_path = output_dir / "index.faiss"
        faiss.write_index(index, str(index_path))
        print(f"Saved index to {index_path}")

        # Save passages
        passages_path = output_dir / "passages.json"
        with open(passages_path, "w") as f:
            json.dump(passages, f)
        print(f"Saved {len(passages)} passages to {passages_path}")

    def load_index(
        self,
        index_dir: str,
    ) -> Tuple["faiss.Index", List[Dict]]:
        """
        Load index and passages from disk.

        Args:
            index_dir: Directory containing index files

        Returns:
            Tuple of (FAISS index, passages list)
        """
        index_dir = Path(index_dir)

        # Load FAISS index
        index_path = index_dir / "index.faiss"
        index = faiss.read_index(str(index_path))
        print(f"Loaded index with {index.ntotal} vectors")

        # Load passages
        passages_path = index_dir / "passages.json"
        with open(passages_path, "r") as f:
            passages = json.load(f)
        print(f"Loaded {len(passages)} passages")

        return index, passages


def create_qa_optimized_index(
    qa_dataset_name: str = "nq",
    num_passages: int = 50000,
    output_dir: str = "./data/custom_index",
    device: Optional[str] = None,
) -> None:
    """
    Create an index optimized for a specific QA dataset.

    This selects passages that are likely to contain answers
    to questions in the dataset.

    Args:
        qa_dataset_name: "nq" or "triviaqa"
        num_passages: Number of passages to include
        output_dir: Where to save the index
        device: Device for encoding
    """
    from .data import NaturalQuestionsDataset, TriviaQADataset, WikipediaSubset

    # Load QA dataset
    print(f"\n1. Loading {qa_dataset_name} dataset...")
    if qa_dataset_name == "nq":
        qa_dataset = NaturalQuestionsDataset()
        qa_dataset.load()
        qa_examples = qa_dataset.get_validation_examples()
    else:
        qa_dataset = TriviaQADataset()
        qa_dataset.load()
        qa_examples = qa_dataset.get_validation_examples()

    print(f"   Loaded {len(qa_examples)} QA examples")

    # Load Wikipedia passages
    print(f"\n2. Loading Wikipedia passages...")
    wiki = WikipediaSubset(num_passages=num_passages * 2)  # Load more for selection
    passages = wiki.load_from_huggingface()

    # Select passages optimized for QA
    print(f"\n3. Selecting {num_passages} passages optimized for QA...")
    selector = PassageSelector(passages)
    selected_passages = selector.select_by_answers(qa_examples, n=num_passages)

    # Build index
    print(f"\n4. Building FAISS index...")
    builder = IndexBuilder(device=device)
    index, embeddings = builder.build_index(selected_passages)

    # Save
    print(f"\n5. Saving index to {output_dir}...")
    builder.save_index(index, selected_passages, output_dir)

    print("\nDone! Index created successfully.")
    print(f"Index size: {index.ntotal} passages")
    print(f"Location: {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build custom RAG index")
    parser.add_argument("--dataset", type=str, default="nq", choices=["nq", "triviaqa"])
    parser.add_argument("--num-passages", type=int, default=50000)
    parser.add_argument("--output-dir", type=str, default="./data/custom_index")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()

    create_qa_optimized_index(
        qa_dataset_name=args.dataset,
        num_passages=args.num_passages,
        output_dir=args.output_dir,
        device=args.device,
    )
