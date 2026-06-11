"""
RAG Inference Script

This script demonstrates how to use the RAG model for question answering.
It supports both HuggingFace's pre-trained RAG models and custom implementations.

Usage:
    # Quick test with dummy dataset (no large downloads)
    python run_inference.py --use-dummy

    # Full evaluation on Natural Questions
    python run_inference.py --dataset nq --num-examples 100

    # Compare different k values
    python run_inference.py --dataset nq --ablation-k
"""

import argparse
import torch
from tqdm import tqdm
from typing import List, Dict

# Add src to path
import sys
sys.path.insert(0, ".")

from src.rag_model import HuggingFaceRAG, load_rag_token, load_rag_sequence
from src.data import NaturalQuestionsDataset, TriviaQADataset
from src.evaluation import QAEvaluator, evaluate_qa


def run_quick_demo(use_dummy: bool = True):
    """
    Quick demonstration of RAG inference.

    Args:
        use_dummy: Use dummy dataset (no large download)
    """
    print("\n" + "=" * 60)
    print("RAG Quick Demo")
    print("=" * 60)

    # Load model
    print("\nLoading RAG-Token model...")
    rag = HuggingFaceRAG(
        model_type="token",
        n_docs=5,
        use_dummy_dataset=use_dummy,
    )

    # Example questions
    questions = [
        "What is the capital of France?",
        "Who wrote Romeo and Juliet?",
        "When did World War II end?",
    ]

    print("\nGenerating answers...")
    for question in questions:
        print(f"\nQ: {question}")
        answers = rag.answer(question)
        print(f"A: {answers[0]}")

    # Show retrieved documents
    print("\n" + "-" * 40)
    print("With retrieved documents:")
    result = rag.retrieve_and_answer(
        "What is the capital of France?",
        return_retrieved_docs=True,
    )
    print(f"\nQuestion: What is the capital of France?")
    print(f"Answer: {result['answers'][0]}")
    print("\nRetrieved documents:")
    for i, doc in enumerate(result["retrieved_docs"][0][:3]):
        print(f"  [{i+1}] Score: {doc['score']:.4f}")
        print(f"      {doc['text'][:100]}...")


def evaluate_on_dataset(
    dataset_name: str = "nq",
    model_type: str = "token",
    n_docs: int = 5,
    num_examples: int = 100,
    use_dummy: bool = False,
):
    """
    Evaluate RAG on a QA dataset.

    Args:
        dataset_name: "nq" for Natural Questions, "triviaqa" for TriviaQA
        model_type: "token" or "sequence"
        n_docs: Number of documents to retrieve
        num_examples: Number of examples to evaluate
        use_dummy: Use dummy dataset for testing
    """
    print("\n" + "=" * 60)
    print(f"Evaluating RAG-{model_type.capitalize()} on {dataset_name.upper()}")
    print("=" * 60)

    # Load dataset
    print("\nLoading dataset...")
    if dataset_name == "nq":
        dataset = NaturalQuestionsDataset()
        dataset.load()
        examples = dataset.get_validation_examples()
    elif dataset_name == "triviaqa":
        dataset = TriviaQADataset()
        dataset.load()
        examples = dataset.get_validation_examples()
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Limit examples
    examples = examples[:num_examples]
    print(f"Evaluating on {len(examples)} examples")

    # Load model
    print("\nLoading model...")
    rag = HuggingFaceRAG(
        model_type=model_type,
        n_docs=n_docs,
        use_dummy_dataset=use_dummy,
    )

    # Generate predictions
    print("\nGenerating predictions...")
    questions = [ex["question"] for ex in examples]
    ground_truths = [ex["answers"] for ex in examples]

    predictions = []
    batch_size = 8

    for i in tqdm(range(0, len(questions), batch_size)):
        batch_questions = questions[i:i + batch_size]
        batch_answers = rag.answer(batch_questions, n_docs=n_docs)
        predictions.extend(batch_answers)

    # Evaluate
    print("\nComputing metrics...")
    results = evaluate_qa(predictions, ground_truths)

    print("\n" + "-" * 40)
    print("RESULTS:")
    print(f"  Exact Match: {results['exact_match']:.2f}%")
    print(f"  F1 Score:    {results['f1']:.2f}%")
    print(f"  Examples:    {results['num_examples']}")

    # Show some examples
    print("\n" + "-" * 40)
    print("Example predictions:")
    for i in range(min(5, len(predictions))):
        print(f"\nQ: {questions[i]}")
        print(f"Predicted: {predictions[i]}")
        print(f"Gold: {ground_truths[i]}")

    return results


def ablation_k_values(
    dataset_name: str = "nq",
    model_type: str = "token",
    k_values: List[int] = [1, 5, 10],
    num_examples: int = 100,
    use_dummy: bool = False,
):
    """
    Ablation study on number of retrieved documents (k).

    Args:
        dataset_name: Dataset to use
        model_type: RAG model type
        k_values: Different k values to compare
        num_examples: Number of examples
        use_dummy: Use dummy dataset
    """
    print("\n" + "=" * 60)
    print(f"K-Value Ablation Study")
    print(f"Model: RAG-{model_type.capitalize()}, Dataset: {dataset_name.upper()}")
    print("=" * 60)

    # Load dataset
    print("\nLoading dataset...")
    if dataset_name == "nq":
        dataset = NaturalQuestionsDataset()
        dataset.load()
        examples = dataset.get_validation_examples()
    else:
        dataset = TriviaQADataset()
        dataset.load()
        examples = dataset.get_validation_examples()

    examples = examples[:num_examples]
    questions = [ex["question"] for ex in examples]
    ground_truths = [ex["answers"] for ex in examples]

    # Load model (with max k)
    print("\nLoading model...")
    max_k = max(k_values)
    rag = HuggingFaceRAG(
        model_type=model_type,
        n_docs=max_k,
        use_dummy_dataset=use_dummy,
    )

    # Evaluate for each k
    results = {}
    for k in k_values:
        print(f"\nEvaluating with k={k}...")

        predictions = []
        batch_size = 8

        for i in tqdm(range(0, len(questions), batch_size)):
            batch_questions = questions[i:i + batch_size]
            batch_answers = rag.answer(batch_questions, n_docs=k)
            predictions.extend(batch_answers)

        metrics = evaluate_qa(predictions, ground_truths)
        results[k] = metrics

        print(f"  EM: {metrics['exact_match']:.2f}%, F1: {metrics['f1']:.2f}%")

    # Print summary table
    print("\n" + "=" * 60)
    print("SUMMARY: Effect of k on Performance")
    print("=" * 60)
    print(f"\n{'k':>5} | {'EM (%)':>10} | {'F1 (%)':>10}")
    print("-" * 30)
    for k in k_values:
        print(f"{k:>5} | {results[k]['exact_match']:>10.2f} | {results[k]['f1']:>10.2f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="RAG Inference and Evaluation")

    parser.add_argument(
        "--mode",
        type=str,
        default="demo",
        choices=["demo", "evaluate", "ablation"],
        help="Run mode: demo, evaluate, or ablation",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="nq",
        choices=["nq", "triviaqa"],
        help="Dataset to use",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="token",
        choices=["token", "sequence"],
        help="RAG model type",
    )
    parser.add_argument(
        "--n-docs",
        type=int,
        default=5,
        help="Number of documents to retrieve",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=100,
        help="Number of examples to evaluate",
    )
    parser.add_argument(
        "--use-dummy",
        action="store_true",
        help="Use dummy dataset (for testing without large downloads)",
    )
    parser.add_argument(
        "--ablation-k",
        action="store_true",
        help="Run k-value ablation study",
    )

    args = parser.parse_args()

    # Check GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if args.ablation_k or args.mode == "ablation":
        ablation_k_values(
            dataset_name=args.dataset,
            model_type=args.model_type,
            k_values=[1, 5, 10],
            num_examples=args.num_examples,
            use_dummy=args.use_dummy,
        )
    elif args.mode == "evaluate":
        evaluate_on_dataset(
            dataset_name=args.dataset,
            model_type=args.model_type,
            n_docs=args.n_docs,
            num_examples=args.num_examples,
            use_dummy=args.use_dummy,
        )
    else:
        run_quick_demo(use_dummy=args.use_dummy)


if __name__ == "__main__":
    main()
