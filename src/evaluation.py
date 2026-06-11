"""
Evaluation metrics for Question Answering.

Metrics implemented:
- Exact Match (EM): 1 if prediction matches any gold answer exactly, else 0
- Token F1: F1 score between predicted and gold answer tokens
"""

import re
import string
from collections import Counter
from typing import List, Tuple, Dict, Union


def normalize_answer(text: str) -> str:
    """
    Normalize answer text for comparison.

    Performs:
    - Lowercase
    - Remove punctuation
    - Remove articles (a, an, the)
    - Remove extra whitespace
    """
    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = "".join(ch for ch in text if ch not in string.punctuation)

    # Remove articles
    articles = ["a", "an", "the"]
    words = text.split()
    words = [w for w in words if w not in articles]
    text = " ".join(words)

    # Remove extra whitespace
    text = " ".join(text.split())

    return text


def exact_match_score(prediction: str, ground_truths: List[str]) -> float:
    """
    Compute Exact Match score.

    Args:
        prediction: Predicted answer string
        ground_truths: List of acceptable ground truth answers

    Returns:
        1.0 if normalized prediction matches any ground truth, else 0.0
    """
    prediction_normalized = normalize_answer(prediction)

    for gt in ground_truths:
        if normalize_answer(gt) == prediction_normalized:
            return 1.0

    return 0.0


def f1_score(prediction: str, ground_truth: str) -> float:
    """
    Compute token-level F1 score between prediction and ground truth.

    Args:
        prediction: Predicted answer string
        ground_truth: Ground truth answer string

    Returns:
        F1 score (0.0 to 1.0)
    """
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    # Handle empty strings
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return float(pred_tokens == gt_tokens)

    # Count common tokens
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)

    f1 = (2 * precision * recall) / (precision + recall)

    return f1


def max_f1_score(prediction: str, ground_truths: List[str]) -> float:
    """
    Compute maximum F1 score across all ground truth answers.

    Args:
        prediction: Predicted answer string
        ground_truths: List of acceptable ground truth answers

    Returns:
        Maximum F1 score across all ground truths
    """
    return max(f1_score(prediction, gt) for gt in ground_truths)


def evaluate_qa(
    predictions: List[str],
    ground_truths: List[List[str]],
) -> Dict[str, float]:
    """
    Evaluate QA predictions against ground truths.

    Args:
        predictions: List of predicted answer strings
        ground_truths: List of lists of acceptable ground truth answers

    Returns:
        Dict with 'exact_match' and 'f1' scores (averaged over all examples)
    """
    assert len(predictions) == len(ground_truths), \
        f"Number of predictions ({len(predictions)}) != ground truths ({len(ground_truths)})"

    em_scores = []
    f1_scores = []

    for pred, gts in zip(predictions, ground_truths):
        em_scores.append(exact_match_score(pred, gts))
        f1_scores.append(max_f1_score(pred, gts))

    return {
        "exact_match": sum(em_scores) / len(em_scores) * 100,  # As percentage
        "f1": sum(f1_scores) / len(f1_scores) * 100,  # As percentage
        "num_examples": len(predictions),
    }


def evaluate_retrieval(
    retrieved_docs: List[List[Dict]],
    ground_truth_docs: List[List[str]],
    k_values: List[int] = [1, 5, 10, 20],
) -> Dict[str, float]:
    """
    Evaluate retrieval quality using Recall@K.

    Args:
        retrieved_docs: Retrieved documents for each query
        ground_truth_docs: Ground truth document IDs/titles for each query
        k_values: K values for Recall@K computation

    Returns:
        Dict with Recall@K for each k value
    """
    results = {}

    for k in k_values:
        recalls = []
        for retrieved, ground_truth in zip(retrieved_docs, ground_truth_docs):
            # Get top-k retrieved doc IDs/titles
            retrieved_ids = set()
            for doc in retrieved[:k]:
                doc_id = doc.get("id") or doc.get("title", "")
                retrieved_ids.add(str(doc_id))

            # Check if any ground truth is in retrieved
            ground_truth_set = set(str(gt) for gt in ground_truth)
            hits = len(retrieved_ids & ground_truth_set)
            recall = hits / len(ground_truth_set) if ground_truth_set else 0.0
            recalls.append(recall)

        results[f"recall@{k}"] = sum(recalls) / len(recalls) * 100

    return results


class QAEvaluator:
    """
    Evaluator class for Question Answering systems.

    Supports evaluation with different k values for retrieval ablation.
    """

    def __init__(self):
        self.results = {}

    def evaluate(
        self,
        predictions: List[str],
        ground_truths: List[List[str]],
        name: str = "default",
    ) -> Dict[str, float]:
        """
        Evaluate predictions and store results.

        Args:
            predictions: List of predicted answers
            ground_truths: List of lists of ground truth answers
            name: Name for this evaluation run

        Returns:
            Evaluation metrics
        """
        metrics = evaluate_qa(predictions, ground_truths)
        self.results[name] = metrics
        return metrics

    def print_results(self) -> None:
        """Print all stored results in a table format."""
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)

        for name, metrics in self.results.items():
            print(f"\n{name}:")
            print(f"  Exact Match: {metrics['exact_match']:.2f}%")
            print(f"  F1 Score:    {metrics['f1']:.2f}%")
            print(f"  Examples:    {metrics['num_examples']}")

        print("\n" + "=" * 60)

    def compare_k_values(
        self,
        model,
        questions: List[str],
        ground_truths: List[List[str]],
        k_values: List[int] = [1, 5, 10],
    ) -> Dict[int, Dict[str, float]]:
        """
        Compare model performance with different numbers of retrieved documents.

        Args:
            model: RAG model with answer() method
            questions: List of questions
            ground_truths: Ground truth answers
            k_values: Different k values to test

        Returns:
            Dict mapping k to metrics
        """
        results = {}

        for k in k_values:
            print(f"\nEvaluating with k={k}...")

            # Generate predictions
            predictions = model.answer(questions, n_docs=k)

            # Evaluate
            metrics = evaluate_qa(predictions, ground_truths)
            results[k] = metrics

            print(f"  EM: {metrics['exact_match']:.2f}%, F1: {metrics['f1']:.2f}%")

        return results


# Example usage
if __name__ == "__main__":
    # Test evaluation functions
    predictions = [
        "Paris",
        "Albert Einstein",
        "1969",
    ]

    ground_truths = [
        ["Paris", "paris"],
        ["Albert Einstein", "Einstein"],
        ["1969", "July 1969"],
    ]

    results = evaluate_qa(predictions, ground_truths)
    print(f"Exact Match: {results['exact_match']:.2f}%")
    print(f"F1 Score: {results['f1']:.2f}%")
