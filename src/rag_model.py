"""
RAG Generators for Open-Domain Question Answering

Implements three retrieval-augmented generation approaches:
1. FiD (Fusion-in-Decoder): Encode docs separately, concatenate, single decoder pass
2. RAG-Sequence: Generate per doc, marginalize sequence log-probs (Fast Decoding)
3. RAG-Token: Per-token marginalization over documents

All generators use T5 as the base model and accept externally retrieved documents.

References:
- FiD: Izacard & Grave (2021) "Leveraging Passage Retrieval with Generative Models"
- RAG: Lewis et al. (2020) "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
"""

import torch
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers.modeling_outputs import BaseModelOutput
from typing import List, Optional, Dict, Union, Tuple


class FusionInDecoder:
    """
    Fusion-in-Decoder (FiD) generator.

    Architecture:
    1. Encode each (question, doc) pair separately
    2. Concatenate all encoder outputs along sequence dimension
    3. Decoder cross-attends to ALL documents simultaneously

    This allows comparing/combining information across documents in a single pass.
    """

    def __init__(
        self,
        model_name: str = "google/flan-t5-large",
        device: Optional[str] = None,
    ):
        """
        Initialize FiD generator.

        Args:
            model_name: T5 model name
            device: Device ('cuda', 'mps', 'cpu')
        """
        from src import get_device
        self.device = get_device(device)

        print(f"Loading {model_name} for FiD...")
        self.model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32
        )
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)

        if self.device != "cpu":
            self.model.to(self.device)

        self.model.eval()
        print(f"FiD loaded on {self.device}")

    def _encode_passages(
        self,
        question: str,
        passages: List[Dict],
        max_length: int = 256,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode each (question, passage) pair, then concatenate.

        Returns:
            fused_encoder_output: (1, k * max_length, hidden_dim)
            fused_attention_mask: (1, k * max_length)
        """
        all_encoder_outputs = []
        all_attention_masks = []

        for passage in passages:
            title = passage.get("title", "")
            text = passage.get("text", "")
            input_text = f"question: {question} context: {title} {text}"

            inputs = self.tokenizer(
                input_text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            encoder_output = self.model.encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )

            all_encoder_outputs.append(encoder_output.last_hidden_state)
            all_attention_masks.append(inputs["attention_mask"])

        fused_encoder_output = torch.cat(all_encoder_outputs, dim=1)
        fused_attention_mask = torch.cat(all_attention_masks, dim=1)

        return fused_encoder_output, fused_attention_mask

    def generate(
        self,
        questions: Union[str, List[str]],
        documents: List[List[Dict]],
        num_beams: int = 4,
        max_length: int = 50,
        max_passage_length: int = 256,
    ) -> List[str]:
        """
        Generate answers using Fusion-in-Decoder.

        Args:
            questions: Question(s) to answer
            documents: Pre-retrieved documents for each question
            num_beams: Beam search beams
            max_length: Max answer length
            max_passage_length: Max tokens per passage

        Returns:
            List of generated answers
        """
        if isinstance(questions, str):
            questions = [questions]
            documents = [documents]

        answers = []
        with torch.no_grad():
            for question, docs in zip(questions, documents):
                if not docs:
                    answers.append("")
                    continue

                fused_encoder_output, fused_attention_mask = self._encode_passages(
                    question, docs, max_passage_length
                )

                encoder_outputs = BaseModelOutput(last_hidden_state=fused_encoder_output)

                outputs = self.model.generate(
                    encoder_outputs=encoder_outputs,
                    attention_mask=fused_attention_mask,
                    num_beams=num_beams,
                    max_length=max_length,
                )

                answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                answers.append(answer)

        return answers


class RAGSequenceGenerator:
    """
    RAG-Sequence generator with Fast Decoding.

    p(y|x) = Σ_z p(z|x) * p(y|x,z)

    Fast Decoding approximation:
    1. Run k separate beam searches (one per document)
    2. For hypothesis y from doc z_i, assume p(y|x,z_j) ≈ 0 for j ≠ i
    3. Score each hypothesis only with its source document

    This avoids the expensive cross-scoring of Thorough Decoding.
    """

    def __init__(
        self,
        model_name: str = "google/flan-t5-large",
        device: Optional[str] = None,
    ):
        """
        Initialize RAG-Sequence generator.

        Args:
            model_name: T5 model name
            device: Device ('cuda', 'mps', 'cpu')
        """
        from src import get_device
        self.device = get_device(device)

        print(f"Loading {model_name} for RAG-Sequence...")
        self.model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32
        )
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)

        if self.device != "cpu":
            self.model.to(self.device)

        self.model.eval()
        print(f"RAG-Sequence loaded on {self.device}")

    def _format_input(self, question: str, passage: Dict) -> str:
        """Format question + passage for T5 input."""
        title = passage.get("title", "")
        text = passage.get("text", "")
        return f"question: {question} context: {title} {text}"

    def generate(
        self,
        questions: Union[str, List[str]],
        documents: List[List[Dict]],
        num_beams: int = 4,
        max_length: int = 50,
        max_input_length: int = 512,
    ) -> List[str]:
        """
        Generate answers using RAG-Sequence with Fast Decoding.

        For each question:
        1. Generate num_beams hypotheses per document
        2. Score each hypothesis: log p(y|x,z) + log p(z|x)
        3. Select the best hypothesis across all documents

        Args:
            questions: Question(s) to answer
            documents: Pre-retrieved documents (with 'score' from retriever)
            num_beams: Beams per document
            max_length: Max answer length
            max_input_length: Max input tokens

        Returns:
            List of best answers
        """
        if isinstance(questions, str):
            questions = [questions]
            documents = [documents]

        answers = []

        with torch.no_grad():
            for question, docs in zip(questions, documents):
                if not docs:
                    answers.append("")
                    continue

                # Compute normalized document probabilities p(z|x) via softmax
                doc_scores = torch.tensor([doc.get("score", 1.0) for doc in docs])
                doc_probs = F.softmax(doc_scores, dim=0)
                doc_log_probs = torch.log(doc_probs + 1e-10)

                # Collect hypotheses from all documents
                all_hypotheses = []  # (answer_text, combined_score)

                for doc_idx, doc in enumerate(docs):
                    # Document prior: p(z|x) properly normalized
                    doc_log_prob = doc_log_probs[doc_idx].item()

                    # Prepare input
                    input_text = self._format_input(question, doc)
                    inputs = self.tokenizer(
                        input_text,
                        max_length=max_input_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # Generate with scores - use HF's built-in sequence scoring
                    outputs = self.model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        num_beams=num_beams,
                        num_return_sequences=num_beams,
                        max_length=max_length,
                        output_scores=True,
                        return_dict_in_generate=True,
                    )

                    # Get sequences and their scores from beam search
                    sequences = outputs.sequences

                    # Compute sequence scores using HF's compute_transition_scores
                    # This gives us the actual log probabilities used during generation
                    transition_scores = self.model.compute_transition_scores(
                        sequences, outputs.scores, outputs.beam_indices, normalize_logits=True
                    )

                    for seq_idx in range(len(sequences)):
                        seq = sequences[seq_idx]
                        answer_text = self.tokenizer.decode(seq, skip_special_tokens=True)

                        # Sum log probs for non-pad tokens (sequence log probability)
                        seq_scores = transition_scores[seq_idx]
                        # Only count actual generated tokens (not padding)
                        output_length = (seq != self.tokenizer.pad_token_id).sum() - 1  # -1 for decoder start
                        seq_log_prob = seq_scores[:output_length].sum().item()

                        # Combined score: log p(z|x) + log p(y|x,z)
                        combined_score = doc_log_prob + seq_log_prob
                        all_hypotheses.append((answer_text, combined_score))

                # Select best hypothesis
                if all_hypotheses:
                    best_answer = max(all_hypotheses, key=lambda x: x[1])[0]
                else:
                    best_answer = ""

                answers.append(best_answer)

        return answers


class RAGTokenGenerator:
    """
    RAG-Token generator.

    At each decoding step t:
    p(y_t | x, y_{<t}) = Σ_z p(z|x) * p(y_t | x, z, y_{<t})

    This marginalizes over documents at each token position.
    Expensive but theoretically more flexible than RAG-Sequence.

    Implementation uses a simplified greedy/beam approach where
    we compute the weighted average logits at each step.
    """

    def __init__(
        self,
        model_name: str = "google/flan-t5-large",
        device: Optional[str] = None,
    ):
        """
        Initialize RAG-Token generator.

        Args:
            model_name: T5 model name
            device: Device ('cuda', 'mps', 'cpu')
        """
        from src import get_device
        self.device = get_device(device)

        print(f"Loading {model_name} for RAG-Token...")
        self.model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            low_cpu_mem_usage=True,
            torch_dtype=torch.float32
        )
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)

        if self.device != "cpu":
            self.model.to(self.device)

        self.model.eval()
        print(f"RAG-Token loaded on {self.device}")

    def _format_input(self, question: str, passage: Dict) -> str:
        """Format question + passage for T5 input."""
        title = passage.get("title", "")
        text = passage.get("text", "")
        return f"question: {question} context: {title} {text}"

    def generate(
        self,
        questions: Union[str, List[str]],
        documents: List[List[Dict]],
        max_length: int = 50,
        max_input_length: int = 512,
    ) -> List[str]:
        """
        Generate answers using RAG-Token with per-token marginalization.

        For each decoding step:
        1. Compute p(y_t | x, z, y_{<t}) for each document z
        2. Weight by p(z|x) from retriever scores
        3. Select argmax of weighted sum

        Note: This is a greedy implementation. Full beam search with
        marginalization is much more complex.

        Args:
            questions: Question(s) to answer
            documents: Pre-retrieved documents (with 'score' from retriever)
            max_length: Max answer length
            max_input_length: Max input tokens

        Returns:
            List of generated answers
        """
        if isinstance(questions, str):
            questions = [questions]
            documents = [documents]

        answers = []

        with torch.no_grad():
            for question, docs in zip(questions, documents):
                if not docs:
                    answers.append("")
                    continue

                # Compute document weights from retriever scores
                doc_scores = torch.tensor([doc.get("score", 1.0) for doc in docs])
                doc_weights = F.softmax(doc_scores, dim=0).to(self.device)

                # Encode all documents
                encoded_docs = []
                for doc in docs:
                    input_text = self._format_input(question, doc)
                    inputs = self.tokenizer(
                        input_text,
                        max_length=max_input_length,
                        truncation=True,
                        padding="max_length",
                        return_tensors="pt",
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # Get encoder outputs
                    encoder_outputs = self.model.encoder(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                    )
                    encoded_docs.append({
                        "encoder_outputs": encoder_outputs,
                        "attention_mask": inputs["attention_mask"],
                    })

                # Greedy decoding with per-token marginalization
                decoder_input_ids = torch.tensor([[self.model.config.decoder_start_token_id]]).to(self.device)
                generated_tokens = []

                for _ in range(max_length):
                    # Get logits from each document
                    all_logits = []
                    for enc_doc in encoded_docs:
                        outputs = self.model(
                            encoder_outputs=enc_doc["encoder_outputs"],
                            attention_mask=enc_doc["attention_mask"],
                            decoder_input_ids=decoder_input_ids,
                        )
                        # Logits for the last position
                        logits = outputs.logits[:, -1, :]  # (1, vocab_size)
                        all_logits.append(logits)

                    # Stack: (k, vocab_size)
                    all_logits = torch.cat(all_logits, dim=0)

                    # Convert to probabilities
                    all_probs = F.softmax(all_logits, dim=-1)

                    # Weighted sum: p(y_t) = Σ_z p(z|x) * p(y_t|x,z,y_{<t})
                    marginalized_probs = torch.sum(
                        doc_weights.unsqueeze(-1) * all_probs,
                        dim=0
                    )

                    # Greedy selection
                    next_token = torch.argmax(marginalized_probs).unsqueeze(0).unsqueeze(0)

                    # Check for EOS
                    if next_token.item() == self.model.config.eos_token_id:
                        break

                    generated_tokens.append(next_token.item())
                    decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=-1)

                # Decode
                answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                answers.append(answer)

        return answers


# Convenience function for backwards compatibility
def load_generator(generator_type: str, device: Optional[str] = None, model_name: str = "google/flan-t5-base"):
    """
    Load a generator by type.

    Args:
        generator_type: 'fid', 'rag-sequence', or 'rag-token'
        device: Device to use
        model_name: T5 model name

    Returns:
        Generator instance
    """
    if generator_type == "fid":
        return FusionInDecoder(model_name=model_name, device=device)
    elif generator_type == "rag-sequence":
        return RAGSequenceGenerator(model_name=model_name, device=device)
    elif generator_type == "rag-token":
        return RAGTokenGenerator(model_name=model_name, device=device)
    else:
        raise ValueError(f"Unknown generator type: {generator_type}")
