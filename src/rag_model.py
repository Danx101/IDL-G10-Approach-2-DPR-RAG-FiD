"""
RAG (Retrieval-Augmented Generation) Model for Inference

Based on Lewis et al. (2020) "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"

This module provides inference-only RAG using HuggingFace's pre-trained models:
- facebook/rag-token-nq: RAG-Token model fine-tuned on Natural Questions
- facebook/rag-sequence-nq: RAG-Sequence model fine-tuned on Natural Questions

Two formulations:
1. RAG-Sequence: Uses the same document to generate the complete sequence
   p_RAG-Sequence(y|x) ≈ Σ_{z∈top-k} p_η(z|x) · Π_i p_θ(y_i|x, z, y_{1:i-1})

2. RAG-Token: Can draw a different document for each token
   p_RAG-Token(y|x) ≈ Π_i Σ_{z∈top-k} p_η(z|x) · p_θ(y_i|x, z, y_{1:i-1})
"""

import torch
from transformers import (
    RagTokenizer,
    RagRetriever,
    RagTokenForGeneration,
    RagSequenceForGeneration,
    DPRQuestionEncoder,
    DPRQuestionEncoderTokenizer,
    DPRContextEncoder,
    DPRContextEncoderTokenizer,
    BartForConditionalGeneration,
    BartTokenizer,
)
from typing import List, Tuple, Optional, Dict, Union
import numpy as np


class HuggingFaceRAG:
    """
    HuggingFace RAG model wrapper for inference.

    Uses pre-trained RAG models from HuggingFace:
    - facebook/rag-token-nq (RAG-Token trained on Natural Questions)
    - facebook/rag-sequence-nq (RAG-Sequence trained on Natural Questions)

    These models include:
    - DPR question encoder (query encoder)
    - DPR context encoder (document encoder) - used for index
    - BART generator
    - Pre-built Wikipedia index (21M passages)
    """

    def __init__(
        self,
        model_type: str = "token",  # "token" or "sequence"
        n_docs: int = 5,
        device: Optional[str] = None,
        use_dummy_dataset: bool = False,  # For testing without full wiki index
    ):
        """
        Initialize HuggingFace RAG model.

        Args:
            model_type: "token" for RAG-Token, "sequence" for RAG-Sequence
            n_docs: Number of documents to retrieve
            device: Device to use ('cuda' or 'cpu')
            use_dummy_dataset: If True, use a small dummy dataset for testing
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type
        self.n_docs = n_docs

        # Select model name based on type
        if model_type == "token":
            model_name = "facebook/rag-token-nq"
            model_class = RagTokenForGeneration
        else:
            model_name = "facebook/rag-sequence-nq"
            model_class = RagSequenceForGeneration

        print(f"Loading {model_name}...")

        # Load tokenizer
        self.tokenizer = RagTokenizer.from_pretrained(model_name)

        # Load retriever with Wikipedia index
        # Note: First run will download the Wikipedia index (~75GB)
        if use_dummy_dataset:
            # Use dummy dataset for testing (no large download)
            self.retriever = RagRetriever.from_pretrained(
                model_name,
                index_name="exact",  # Use exact search instead of HNSW
                use_dummy_dataset=True,
            )
        else:
            # Use full Wikipedia index
            self.retriever = RagRetriever.from_pretrained(
                model_name,
                index_name="compressed",  # Uses compressed index (~36GB)
            )

        # Load model
        self.model = model_class.from_pretrained(
            model_name,
            retriever=self.retriever,
        )
        self.model.to(self.device)
        self.model.eval()

        print(f"Model loaded on {self.device}")

    def answer(
        self,
        questions: Union[str, List[str]],
        num_beams: int = 4,
        max_length: int = 50,
        min_length: int = 1,
        n_docs: Optional[int] = None,
    ) -> List[str]:
        """
        Generate answers for questions.

        Args:
            questions: Single question or list of questions
            num_beams: Number of beams for beam search
            max_length: Maximum answer length
            min_length: Minimum answer length
            n_docs: Number of documents to retrieve (overrides default)

        Returns:
            List of generated answers
        """
        if isinstance(questions, str):
            questions = [questions]

        n_docs = n_docs or self.n_docs

        # Tokenize questions
        inputs = self.tokenizer(
            questions,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            # Generate answers
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                num_beams=num_beams,
                max_length=max_length,
                min_length=min_length,
                n_docs=n_docs,
            )

        # Decode answers
        answers = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        return answers

    def retrieve_and_answer(
        self,
        questions: Union[str, List[str]],
        num_beams: int = 4,
        max_length: int = 50,
        n_docs: Optional[int] = None,
        return_retrieved_docs: bool = True,
    ) -> Dict:
        """
        Retrieve documents and generate answers, returning both.

        Args:
            questions: Single question or list of questions
            num_beams: Number of beams for beam search
            max_length: Maximum answer length
            n_docs: Number of documents to retrieve
            return_retrieved_docs: Whether to return retrieved documents

        Returns:
            Dict with 'answers' and optionally 'retrieved_docs'
        """
        if isinstance(questions, str):
            questions = [questions]

        n_docs = n_docs or self.n_docs

        # Tokenize
        inputs = self.tokenizer(
            questions,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            # Get question embeddings
            question_enc_outputs = self.model.question_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            question_hidden_states = question_enc_outputs[0]

            # Retrieve documents
            docs_dict = self.retriever(
                inputs["input_ids"].cpu().numpy(),
                question_hidden_states.cpu().numpy(),
                n_docs=n_docs,
                return_tensors="pt",
            )

            # Generate
            outputs = self.model.generate(
                context_input_ids=docs_dict["context_input_ids"].to(self.device),
                context_attention_mask=docs_dict["context_attention_mask"].to(self.device),
                doc_scores=docs_dict["doc_scores"].to(self.device),
                num_beams=num_beams,
                max_length=max_length,
            )

        # Decode answers
        answers = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)

        result = {"answers": answers}

        if return_retrieved_docs:
            # Extract retrieved document info
            retrieved_docs = []
            for i in range(len(questions)):
                question_docs = []
                for j in range(n_docs):
                    doc_text = self.tokenizer.batch_decode(
                        [docs_dict["context_input_ids"][i * n_docs + j]],
                        skip_special_tokens=True,
                    )[0]
                    question_docs.append({
                        "text": doc_text,
                        "score": float(docs_dict["doc_scores"][i, j]),
                    })
                retrieved_docs.append(question_docs)
            result["retrieved_docs"] = retrieved_docs

        return result


class CustomRAG:
    """
    Custom RAG implementation using separate DPR retriever and BART generator.

    This allows using custom document indices instead of the pre-built Wikipedia.
    Useful for domain-specific retrieval or smaller corpora.
    """

    def __init__(
        self,
        question_encoder_name: str = "facebook/dpr-question_encoder-single-nq-base",
        context_encoder_name: str = "facebook/dpr-ctx_encoder-single-nq-base",
        generator_name: str = "facebook/bart-large",
        n_docs: int = 5,
        device: Optional[str] = None,
    ):
        """
        Initialize Custom RAG with separate components.

        Args:
            question_encoder_name: DPR question encoder model
            context_encoder_name: DPR context encoder model
            generator_name: BART generator model
            n_docs: Number of documents to retrieve
            device: Device to use
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.n_docs = n_docs

        print("Loading DPR question encoder...")
        self.question_encoder = DPRQuestionEncoder.from_pretrained(question_encoder_name)
        self.question_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(question_encoder_name)
        self.question_encoder.to(self.device)
        self.question_encoder.eval()

        print("Loading DPR context encoder...")
        self.context_encoder = DPRContextEncoder.from_pretrained(context_encoder_name)
        self.context_tokenizer = DPRContextEncoderTokenizer.from_pretrained(context_encoder_name)
        self.context_encoder.to(self.device)
        self.context_encoder.eval()

        print("Loading BART generator...")
        self.generator = BartForConditionalGeneration.from_pretrained(generator_name)
        self.generator_tokenizer = BartTokenizer.from_pretrained(generator_name)
        self.generator.to(self.device)
        self.generator.eval()

        # Document index (to be built)
        self.index = None
        self.documents = None

        print(f"Models loaded on {self.device}")

    def encode_queries(
        self,
        queries: List[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode queries into dense vectors."""
        all_embeddings = []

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
                embeddings = outputs.pooler_output.cpu().numpy()
                all_embeddings.append(embeddings)

        return np.vstack(all_embeddings)

    def encode_documents(
        self,
        documents: List[Dict],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode documents into dense vectors."""
        all_embeddings = []

        with torch.no_grad():
            for i in range(0, len(documents), batch_size):
                batch = documents[i:i + batch_size]
                texts = [f"{d.get('title', '')} {d['text']}" for d in batch]

                inputs = self.context_tokenizer(
                    texts,
                    max_length=256,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                outputs = self.context_encoder(**inputs)
                embeddings = outputs.pooler_output.cpu().numpy()
                all_embeddings.append(embeddings)

        return np.vstack(all_embeddings)

    def build_index(
        self,
        documents: List[Dict],
        batch_size: int = 32,
    ) -> None:
        """
        Build FAISS index from documents.

        Args:
            documents: List of dicts with 'text' and optionally 'title'
            batch_size: Batch size for encoding
        """
        import faiss

        self.documents = documents

        print(f"Encoding {len(documents)} documents...")
        embeddings = self.encode_documents(documents, batch_size)
        embeddings = embeddings.astype(np.float32)

        # Normalize for inner product search
        faiss.normalize_L2(embeddings)

        # Build index
        embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(embeddings)

        print(f"Built index with {self.index.ntotal} vectors")

    def retrieve(
        self,
        queries: List[str],
        top_k: Optional[int] = None,
    ) -> List[List[Dict]]:
        """Retrieve top-k documents for each query."""
        import faiss

        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")

        top_k = top_k or self.n_docs

        # Encode queries
        query_embeddings = self.encode_queries(queries).astype(np.float32)
        faiss.normalize_L2(query_embeddings)

        # Search
        scores, indices = self.index.search(query_embeddings, top_k)

        # Format results
        results = []
        for i in range(len(queries)):
            query_results = []
            for score, idx in zip(scores[i], indices[i]):
                if idx >= 0:
                    doc = self.documents[idx].copy()
                    doc["score"] = float(score)
                    query_results.append(doc)
            results.append(query_results)

        return results

    def answer(
        self,
        questions: Union[str, List[str]],
        num_beams: int = 4,
        max_length: int = 50,
        n_docs: Optional[int] = None,
    ) -> List[str]:
        """
        Generate answers using retrieved documents.

        Args:
            questions: Question(s) to answer
            num_beams: Number of beams for beam search
            max_length: Maximum answer length
            n_docs: Number of documents to use

        Returns:
            List of answers
        """
        if isinstance(questions, str):
            questions = [questions]

        n_docs = n_docs or self.n_docs

        # Retrieve documents
        retrieved_docs = self.retrieve(questions, top_k=n_docs)

        answers = []
        with torch.no_grad():
            for question, docs in zip(questions, retrieved_docs):
                # Concatenate question with all retrieved docs
                # Use the doc with highest score for generation (simple approach)
                if docs:
                    context = f"{docs[0].get('title', '')} {docs[0]['text']}"
                else:
                    context = ""

                input_text = f"question: {question} context: {context}"

                inputs = self.generator_tokenizer(
                    input_text,
                    max_length=512,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                outputs = self.generator.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    num_beams=num_beams,
                    max_length=max_length,
                )

                answer = self.generator_tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True,
                )
                answers.append(answer)

        return answers

    def save_index(self, path: str) -> None:
        """Save FAISS index to disk."""
        import faiss
        faiss.write_index(self.index, path)

    def load_index(self, path: str, documents: List[Dict]) -> None:
        """Load FAISS index from disk."""
        import faiss
        self.index = faiss.read_index(path)
        self.documents = documents


# Convenience functions for quick usage
def load_rag_token(device: Optional[str] = None, use_dummy: bool = False) -> HuggingFaceRAG:
    """Load pre-trained RAG-Token model."""
    return HuggingFaceRAG(model_type="token", device=device, use_dummy_dataset=use_dummy)


def load_rag_sequence(device: Optional[str] = None, use_dummy: bool = False) -> HuggingFaceRAG:
    """Load pre-trained RAG-Sequence model."""
    return HuggingFaceRAG(model_type="sequence", device=device, use_dummy_dataset=use_dummy)
