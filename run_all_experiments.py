#!/usr/bin/env python3
"""
Run all generator comparison experiments.

Compares three RAG generator architectures:
- FiD (Fusion-in-Decoder)
- RAG-Sequence
- RAG-Token

With k ∈ {1, 5, 10} retrieved passages on 500 NQ validation examples.

Runs in single process to avoid subprocess/FAISS segfault issues on Apple Silicon.
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gc
import json
import time
from tqdm import tqdm
from datasets import load_dataset

from src.retriever import DPRRetriever
from src.rag_model import FusionInDecoder, RAGSequenceGenerator, RAGTokenGenerator
from src.evaluation import exact_match_score, max_f1_score

NUM_EXAMPLES = 500
DEVICE = "cpu"  # Using CPU for retriever to avoid MPS/FAISS segfault
GENERATOR_DEVICE = "mps"  # Generators can still use MPS
OUTPUT_DIR = "results"

# Experiments to run: (generator_type, k)
# Project requires k ∈ {1, 5, 10}
EXPERIMENTS = [
    ("fid", 1),
    ("fid", 5),
    ("fid", 10),
    ("rag-sequence", 1),
    ("rag-sequence", 5),
    ("rag-sequence", 10),
    ("rag-token", 1),
    ("rag-token", 5),
    ("rag-token", 10),
]


def load_generator(gen_type, device):
    """Load generator by type."""
    if gen_type == "fid":
        return FusionInDecoder(device=device)
    elif gen_type == "rag-sequence":
        return RAGSequenceGenerator(device=device)
    elif gen_type == "rag-token":
        return RAGTokenGenerator(device=device)
    else:
        raise ValueError(f"Unknown generator: {gen_type}")


def run_generator(gen_type, generator, questions, documents, k):
    """Run generator and return predictions."""
    predictions = []
    for i in tqdm(range(len(questions)), desc=f"{gen_type} k={k}"):
        question = questions[i]
        docs = documents[i]

        if gen_type == "fid":
            answer = generator.generate([question], [docs], num_beams=4, max_length=50)[0]
        elif gen_type == "rag-sequence":
            answer = generator.generate([question], [docs], num_beams=4, max_length=50)[0]
        elif gen_type == "rag-token":
            answer = generator.generate([question], [docs], max_length=50)[0]

        predictions.append(answer)

    return predictions


def main():
    print("=" * 70)
    print("RUNNING ALL EXPERIMENTS")
    print(f"Examples: {NUM_EXAMPLES}, Device: {DEVICE}")
    print("=" * 70)

    # Step 1: Load dataset once
    print(f"\nLoading NQ dataset ({NUM_EXAMPLES} examples)...")
    dataset = load_dataset("google-research-datasets/nq_open", split="validation")
    examples = [{"question": item["question"], "answers": item["answer"]} for item in dataset][:NUM_EXAMPLES]
    questions = [ex["question"] for ex in examples]
    ground_truths = [ex["answers"] for ex in examples]
    print(f"Loaded {len(examples)} examples")

    # Step 2: Retrieve passages for max k (20) - can reuse for smaller k
    max_k = max(k for _, k in EXPERIMENTS)
    print(f"\nLoading DPR retriever...")
    retriever = DPRRetriever(
        passage_store_path='data/passage_store.db',
        device=DEVICE,
        nprobe=64
    )

    print(f"Retrieving passages (k={max_k})...")
    start = time.time()
    all_retrieved_docs = retriever.retrieve(questions, top_k=max_k)
    retrieval_time = time.time() - start
    print(f"Retrieval time: {retrieval_time:.2f}s")

    # Free retriever memory
    retriever.close()
    del retriever
    gc.collect()

    # Step 3: Run experiments
    all_results = {}

    for exp_idx, (gen_type, k) in enumerate(EXPERIMENTS, 1):
        print(f"\n{'='*60}")
        print(f"[{exp_idx}/{len(EXPERIMENTS)}] {gen_type.upper()} with k={k}")
        print(f"{'='*60}")

        # Slice docs to k
        retrieved_docs = [[doc for doc in docs[:k]] for docs in all_retrieved_docs]

        # Load generator (use MPS for generation, CPU was only for retriever)
        generator = load_generator(gen_type, GENERATOR_DEVICE)

        # Generate
        start = time.time()
        predictions = run_generator(gen_type, generator, questions, retrieved_docs, k)
        generation_time = time.time() - start

        # Evaluate
        em_scores = []
        f1_scores = []
        for pred, gts in zip(predictions, ground_truths):
            em_scores.append(exact_match_score(pred, gts))
            f1_scores.append(max_f1_score(pred, gts))

        metrics = {
            "generator": gen_type,
            "k": k,
            "num_examples": len(predictions),
            "exact_match": sum(em_scores) / len(em_scores) * 100,
            "f1": sum(f1_scores) / len(f1_scores) * 100,
            "generation_time": generation_time,
            "time_per_question": generation_time / len(questions),
            "retrieval_time": retrieval_time,
        }

        print(f"\nResults for {gen_type.upper()} (k={k}):")
        print(f"  Exact Match: {metrics['exact_match']:.2f}%")
        print(f"  F1 Score:    {metrics['f1']:.2f}%")
        print(f"  Time:        {generation_time:.2f}s total, {metrics['time_per_question']:.2f}s/question")

        all_results[f"{gen_type}_k{k}"] = metrics

        # Save detailed results
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        output_file = f"{OUTPUT_DIR}/{gen_type}_k{k}_n{NUM_EXAMPLES}.json"

        detailed_results = {
            "config": {
                "generator": gen_type,
                "k": k,
                "num_examples": NUM_EXAMPLES,
                "device": DEVICE,
                "model": "google/flan-t5-large",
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
                for i in range(min(20, len(predictions)))
            ],
        }

        with open(output_file, 'w') as f:
            json.dump(detailed_results, f, indent=2)
        print(f"Saved results to {output_file}")

        # Free generator memory
        del generator
        gc.collect()

    # Final summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Generator':<15} {'k':>3} {'EM':>8} {'F1':>8} {'Time/Q':>10}")
    print("-" * 50)
    for key, metrics in all_results.items():
        print(f"{metrics['generator']:<15} {metrics['k']:>3} {metrics['exact_match']:>7.2f}% {metrics['f1']:>7.2f}% {metrics['time_per_question']:>9.2f}s")


if __name__ == "__main__":
    main()
