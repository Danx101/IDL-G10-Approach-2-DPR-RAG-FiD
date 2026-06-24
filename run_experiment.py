#!/usr/bin/env python3
"""
Run DPR + Generator Comparison Experiment

Compares three generator architectures on Natural Questions:
- FiD (Fusion-in-Decoder): Encode docs separately, concatenate, single decode
- RAG-Sequence: Generate per doc, marginalize sequence log-probs
- RAG-Token: Per-token marginalization over documents

Usage:
    python run_experiment.py --generator fid --k 5 --num-examples 100
    python run_experiment.py --generator rag-sequence --k 5 --num-examples 100
    python run_experiment.py --generator rag-token --k 5 --num-examples 100
    python run_experiment.py --all  # Run all generators
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import gc
import json
import time
from tqdm import tqdm
from datasets import load_dataset

from src.retriever import DPRRetriever
from src.rag_model import FusionInDecoder, RAGSequenceGenerator, RAGTokenGenerator
from src.evaluation import exact_match_score, max_f1_score


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", type=str, default="fid",
                        choices=["fid", "rag-sequence", "rag-token"],
                        help="Generator type")
    parser.add_argument("--k", type=int, default=5,
                        help="Number of passages to retrieve")
    parser.add_argument("--num-examples", type=int, default=100,
                        help="Number of examples to evaluate")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda, mps, cpu)")
    parser.add_argument("--all", action="store_true",
                        help="Run all generators")
    parser.add_argument("--output-dir", type=str, default="results",
                        help="Output directory")
    return parser.parse_args()


def load_nq_dataset(num_examples: int):
    """Load Natural Questions dataset."""
    print(f"Loading NQ dataset ({num_examples} examples)...")
    dataset = load_dataset("google-research-datasets/nq_open", split="validation")
    examples = [{"question": item["question"], "answers": item["answer"]} for item in dataset][:num_examples]
    questions = [ex["question"] for ex in examples]
    ground_truths = [ex["answers"] for ex in examples]
    print(f"Loaded {len(examples)} examples")
    return questions, ground_truths


def retrieve_passages(questions: list, k: int, device: str):
    """Retrieve passages using DPR."""
    print(f"\nLoading DPR retriever...")
    retriever = DPRRetriever(
        passage_store_path='data/passage_store.db',
        device=device,
        nprobe=64
    )

    print(f"Retrieving passages (k={k})...")
    start = time.time()
    retrieved_docs = retriever.retrieve(questions, top_k=k)
    retrieval_time = time.time() - start
    print(f"Retrieval time: {retrieval_time:.2f}s")

    # Free memory
    retriever.close()
    del retriever
    gc.collect()

    return retrieved_docs, retrieval_time


def run_generator(
    generator_type: str,
    questions: list,
    documents: list,
    ground_truths: list,
    device: str,
    k: int,
):
    """Run a generator and compute metrics."""
    print(f"\n{'='*60}")
    print(f"Running {generator_type.upper()} generator (k={k})")
    print(f"{'='*60}")

    # Load generator
    if generator_type == "fid":
        generator = FusionInDecoder(device=device)
    elif generator_type == "rag-sequence":
        generator = RAGSequenceGenerator(device=device)
    elif generator_type == "rag-token":
        generator = RAGTokenGenerator(device=device)
    else:
        raise ValueError(f"Unknown generator: {generator_type}")

    # Generate answers
    print(f"\nGenerating answers...")
    start = time.time()
    predictions = []

    for i in tqdm(range(len(questions)), desc=f"{generator_type}"):
        question = questions[i]
        docs = documents[i]

        if generator_type == "fid":
            answer = generator.generate([question], [docs], num_beams=4, max_length=50)[0]
        elif generator_type == "rag-sequence":
            answer = generator.generate([question], [docs], num_beams=4, max_length=50)[0]
        elif generator_type == "rag-token":
            answer = generator.generate([question], [docs], max_length=50)[0]

        predictions.append(answer)

    generation_time = time.time() - start
    print(f"Generation time: {generation_time:.2f}s ({generation_time/len(questions):.2f}s per question)")

    # Evaluate
    em_scores = []
    f1_scores = []
    for pred, gts in zip(predictions, ground_truths):
        em = exact_match_score(pred, gts)
        f1 = max_f1_score(pred, gts)
        em_scores.append(em)
        f1_scores.append(f1)

    metrics = {
        "generator": generator_type,
        "k": k,
        "num_examples": len(predictions),
        "exact_match": sum(em_scores) / len(em_scores) * 100,
        "f1": sum(f1_scores) / len(f1_scores) * 100,
        "generation_time": generation_time,
        "time_per_question": generation_time / len(questions),
    }

    print(f"\nResults for {generator_type.upper()} (k={k}):")
    print(f"  Exact Match: {metrics['exact_match']:.2f}%")
    print(f"  F1 Score:    {metrics['f1']:.2f}%")
    print(f"  Time:        {generation_time:.2f}s total, {metrics['time_per_question']:.2f}s/question")

    # Free memory
    del generator
    gc.collect()

    return metrics, predictions


def main():
    args = parse_args()

    # Determine device
    if args.device:
        device = args.device
    else:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"Using device: {device}")

    # Load dataset
    questions, ground_truths = load_nq_dataset(args.num_examples)

    # Retrieve passages (shared across all generators)
    retrieved_docs, retrieval_time = retrieve_passages(questions, args.k, device)

    # Determine which generators to run
    if args.all:
        generators = ["fid", "rag-sequence", "rag-token"]
    else:
        generators = [args.generator]

    # Run experiments
    all_results = {}
    for gen_type in generators:
        metrics, predictions = run_generator(
            gen_type, questions, retrieved_docs, ground_truths, device, args.k
        )
        metrics["retrieval_time"] = retrieval_time
        all_results[gen_type] = metrics

        # Save detailed results
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = f"{args.output_dir}/{gen_type}_k{args.k}_n{args.num_examples}.json"

        # Build detailed results for report
        detailed_results = {
            "config": {
                "generator": gen_type,
                "k": args.k,
                "num_examples": args.num_examples,
                "device": device,
                "model": "google/flan-t5-base",
            },
            "metrics": metrics,
            "examples": [
                {
                    "question": questions[i],
                    "prediction": predictions[i],
                    "ground_truth": ground_truths[i],
                    "em": exact_match_score(predictions[i], ground_truths[i]),
                    "f1": max_f1_score(predictions[i], ground_truths[i]),
                    "retrieved_titles": [d.get("title", "") for d in retrieved_docs[i][:3]],
                }
                for i in range(min(20, len(predictions)))  # Store 20 examples for analysis
            ],
        }

        with open(output_file, 'w') as f:
            json.dump(detailed_results, f, indent=2)
        print(f"Saved results to {output_file}")

    # Print summary
    if len(generators) > 1:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"{'Generator':<15} {'EM':>8} {'F1':>8} {'Time/Q':>10}")
        print("-" * 45)
        for gen_type, metrics in all_results.items():
            print(f"{gen_type:<15} {metrics['exact_match']:>7.2f}% {metrics['f1']:>7.2f}% {metrics['time_per_question']:>9.2f}s")


if __name__ == "__main__":
    main()
