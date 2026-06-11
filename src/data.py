"""
Data loading utilities for QA datasets and Wikipedia corpus.

Supported datasets:
- Natural Questions (NQ) - Open domain version
- TriviaQA

Wikipedia corpus options:
1. Full DPR Wikipedia (~21M passages, ~13GB) - for production
2. Subset of Wikipedia (~100K passages) - for testing/development
3. HuggingFace wiki_dpr - streaming access
"""

import os
import json
import gzip
import csv
from typing import List, Dict, Tuple, Optional, Iterator
from pathlib import Path
from tqdm import tqdm

# Try importing datasets library
try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    print("Warning: 'datasets' library not installed. Install with: pip install datasets")


class NaturalQuestionsDataset:
    """
    Natural Questions Open dataset for open-domain QA.

    The dataset contains questions from Google Search with answers
    derived from Wikipedia articles.

    Statistics:
    - Train: 79,168 examples
    - Validation: 3,610 examples

    Format:
    - question: "who got the first nobel prize in physics"
    - answer: ["Wilhelm Conrad Röntgen"]
    """

    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize NQ dataset.

        Args:
            data_dir: Directory to cache the dataset
        """
        self.data_dir = data_dir or os.path.expanduser("~/.cache/nq_open")
        self.train_data = None
        self.validation_data = None

    def load(self) -> None:
        """Load the dataset from HuggingFace."""
        if not HAS_DATASETS:
            raise ImportError("datasets library required. Install with: pip install datasets")

        print("Loading Natural Questions Open dataset...")
        dataset = load_dataset("nq_open", cache_dir=self.data_dir)

        self.train_data = dataset["train"]
        self.validation_data = dataset["validation"]

        print(f"Loaded {len(self.train_data)} training examples")
        print(f"Loaded {len(self.validation_data)} validation examples")

    def get_train_examples(self) -> List[Dict]:
        """Get training examples as list of dicts."""
        if self.train_data is None:
            self.load()

        examples = []
        for item in self.train_data:
            examples.append({
                "question": item["question"],
                "answers": item["answer"],  # List of valid answers
            })
        return examples

    def get_validation_examples(self) -> List[Dict]:
        """Get validation examples as list of dicts."""
        if self.validation_data is None:
            self.load()

        examples = []
        for item in self.validation_data:
            examples.append({
                "question": item["question"],
                "answers": item["answer"],
            })
        return examples

    def __len__(self) -> int:
        if self.train_data is None:
            return 0
        return len(self.train_data) + len(self.validation_data)


class TriviaQADataset:
    """
    TriviaQA dataset for open-domain QA.

    Contains trivia questions with answers from various sources.

    Statistics:
    - Train: ~78,785 examples
    - Validation: ~8,837 examples
    """

    def __init__(self, data_dir: Optional[str] = None, subset: str = "rc"):
        """
        Initialize TriviaQA dataset.

        Args:
            data_dir: Directory to cache the dataset
            subset: Dataset subset ("rc" for reading comprehension, "unfiltered")
        """
        self.data_dir = data_dir or os.path.expanduser("~/.cache/triviaqa")
        self.subset = subset
        self.train_data = None
        self.validation_data = None

    def load(self) -> None:
        """Load the dataset from HuggingFace."""
        if not HAS_DATASETS:
            raise ImportError("datasets library required. Install with: pip install datasets")

        print(f"Loading TriviaQA ({self.subset}) dataset...")
        dataset = load_dataset("trivia_qa", self.subset, cache_dir=self.data_dir)

        self.train_data = dataset["train"]
        self.validation_data = dataset["validation"]

        print(f"Loaded {len(self.train_data)} training examples")
        print(f"Loaded {len(self.validation_data)} validation examples")

    def get_train_examples(self) -> List[Dict]:
        """Get training examples as list of dicts."""
        if self.train_data is None:
            self.load()

        examples = []
        for item in self.train_data:
            # TriviaQA has multiple answer aliases
            answers = item["answer"]["aliases"] if item["answer"]["aliases"] else [item["answer"]["value"]]
            examples.append({
                "question": item["question"],
                "answers": answers,
            })
        return examples

    def get_validation_examples(self) -> List[Dict]:
        """Get validation examples as list of dicts."""
        if self.validation_data is None:
            self.load()

        examples = []
        for item in self.validation_data:
            answers = item["answer"]["aliases"] if item["answer"]["aliases"] else [item["answer"]["value"]]
            examples.append({
                "question": item["question"],
                "answers": answers,
            })
        return examples


class WikipediaPassages:
    """
    Wikipedia passages for retrieval.

    The DPR Wikipedia corpus consists of ~21 million 100-word passages
    extracted from Wikipedia articles.

    File format (psgs_w100.tsv.gz):
    - TSV with columns: id, text, title
    - id: passage ID (1 to ~21M)
    - text: ~100 word passage
    - title: Wikipedia article title

    Example row:
        1    "Aaron is a figure in the Torah..."    Aaron
    """

    # DPR Wikipedia resources
    PASSAGES_URL = "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz"

    def __init__(self, data_dir: Optional[str] = None):
        """
        Initialize Wikipedia passages.

        Args:
            data_dir: Directory to store/load data
        """
        self.data_dir = Path(data_dir or os.path.expanduser("~/.cache/wiki_dpr"))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.passages_file = self.data_dir / "psgs_w100.tsv.gz"
        self.passages = None

    def download(self, force: bool = False) -> None:
        """
        Download Wikipedia passages (~13GB compressed).

        Args:
            force: Force re-download even if file exists
        """
        if self.passages_file.exists() and not force:
            print(f"Passages file already exists: {self.passages_file}")
            return

        print(f"Downloading Wikipedia passages (~13GB)...")
        print(f"URL: {self.PASSAGES_URL}")
        print(f"Destination: {self.passages_file}")

        import urllib.request
        urllib.request.urlretrieve(self.PASSAGES_URL, self.passages_file)
        print("Download complete!")

    def load(self, max_passages: Optional[int] = None) -> List[Dict]:
        """
        Load Wikipedia passages from file.

        Args:
            max_passages: Maximum number of passages to load (for testing)
                         - None: load all ~21M passages
                         - 100000: load first 100K (good for development)
                         - 10000: load first 10K (quick testing)

        Returns:
            List of passage dicts with 'id', 'text', 'title'
        """
        if not self.passages_file.exists():
            raise FileNotFoundError(
                f"Passages file not found: {self.passages_file}\n"
                "Run download() first or use WikipediaSubset for smaller data."
            )

        print(f"Loading passages from {self.passages_file}...")
        if max_passages:
            print(f"  (limiting to first {max_passages:,} passages)")

        passages = []

        with gzip.open(self.passages_file, "rt", encoding="utf-8") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)  # Skip header

            for i, row in enumerate(tqdm(reader, desc="Loading passages")):
                if max_passages and i >= max_passages:
                    break

                if len(row) >= 3:
                    passages.append({
                        "id": row[0],
                        "text": row[1],
                        "title": row[2],
                    })

        self.passages = passages
        print(f"Loaded {len(passages):,} passages")
        return passages

    def get_passage(self, idx: int) -> Dict:
        """Get a single passage by index."""
        if self.passages is None:
            raise ValueError("Passages not loaded. Call load() first.")
        return self.passages[idx]

    def search_by_title(self, title: str, limit: int = 10) -> List[Dict]:
        """Find passages from a specific Wikipedia article."""
        if self.passages is None:
            raise ValueError("Passages not loaded. Call load() first.")

        results = []
        for p in self.passages:
            if p["title"].lower() == title.lower():
                results.append(p)
                if len(results) >= limit:
                    break
        return results


class WikipediaSubset:
    """
    Small Wikipedia subset for development and testing.

    Instead of downloading 13GB, this creates a small subset from
    HuggingFace's wiki_dpr dataset or generates sample data.

    Options:
    1. Load from HuggingFace wiki_dpr (streaming, no full download)
    2. Use sample passages (built-in, no download)
    """

    # Sample passages for quick testing (no download needed)
    SAMPLE_PASSAGES = [
        {"id": "1", "title": "Paris", "text": "Paris is the capital and most populous city of France. It has an estimated population of 2,102,650 residents in an area of more than 105 square kilometres. Since the 17th century, Paris has been one of Europe's major centres of finance, diplomacy, commerce, fashion, gastronomy, science, and arts."},
        {"id": "2", "title": "France", "text": "France, officially the French Republic, is a country primarily located in Western Europe. France is a unitary semi-presidential republic with its capital in Paris, the country's largest city and main cultural and commercial centre."},
        {"id": "3", "title": "Eiffel Tower", "text": "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer Gustave Eiffel, whose company designed and built the tower. Locally nicknamed 'La dame de fer', it was constructed from 1887 to 1889."},
        {"id": "4", "title": "William Shakespeare", "text": "William Shakespeare was an English playwright, poet and actor. He is widely regarded as the greatest writer in the English language and the world's greatest dramatist. He is often called England's national poet and the 'Bard of Avon'."},
        {"id": "5", "title": "Hamlet", "text": "The Tragedy of Hamlet, Prince of Denmark, often shortened to Hamlet, is a tragedy written by William Shakespeare sometime between 1599 and 1601. It is Shakespeare's longest play, with 29,551 words."},
        {"id": "6", "title": "Albert Einstein", "text": "Albert Einstein was a German-born theoretical physicist, widely acknowledged to be one of the greatest and most influential physicists of all time. Einstein is best known for developing the theory of relativity, but he also made important contributions to the development of the theory of quantum mechanics."},
        {"id": "7", "title": "Theory of Relativity", "text": "The theory of relativity usually encompasses two interrelated theories by Albert Einstein: special relativity and general relativity, proposed and published in 1905 and 1915, respectively."},
        {"id": "8", "title": "World War II", "text": "World War II or the Second World War, often abbreviated as WWII or WW2, was a global war that lasted from 1939 to 1945. It involved the vast majority of the world's countries—including all of the great powers—forming two opposing military alliances: the Allies and the Axis powers."},
        {"id": "9", "title": "Moon Landing", "text": "A Moon landing is the arrival of a spacecraft on the surface of the Moon. The United States' Apollo 11 was the first crewed mission to land on the Moon, on 20 July 1969. There were six crewed U.S. landings between 1969 and 1972."},
        {"id": "10", "title": "Neil Armstrong", "text": "Neil Alden Armstrong was an American astronaut and aeronautical engineer who became the first person to walk on the Moon. He was also a naval aviator, test pilot, and university professor."},
    ]

    def __init__(self, num_passages: int = 10000):
        """
        Initialize Wikipedia subset.

        Args:
            num_passages: Number of passages to load (10K-100K recommended)
        """
        self.num_passages = num_passages
        self.passages = None

    def load_sample(self) -> List[Dict]:
        """Load built-in sample passages (no download)."""
        self.passages = self.SAMPLE_PASSAGES.copy()
        print(f"Loaded {len(self.passages)} sample passages")
        return self.passages

    def load_from_huggingface(self, num_passages: Optional[int] = None) -> List[Dict]:
        """
        Load passages from HuggingFace wiki_dpr dataset.

        This streams data without downloading the full 13GB file.

        Args:
            num_passages: Number of passages to load
        """
        if not HAS_DATASETS:
            raise ImportError("datasets library required")

        num_passages = num_passages or self.num_passages

        print(f"Loading {num_passages:,} passages from HuggingFace wiki_dpr...")

        # Load subset using streaming
        dataset = load_dataset(
            "wiki_dpr",
            "psgs_w100.multiset.no_index",
            split=f"train[:{num_passages}]",
        )

        self.passages = []
        for i, item in enumerate(tqdm(dataset, total=num_passages, desc="Loading")):
            self.passages.append({
                "id": str(i),
                "text": item["text"],
                "title": item["title"],
            })

        print(f"Loaded {len(self.passages):,} passages")
        return self.passages

    def get_passages(self) -> List[Dict]:
        """Get loaded passages."""
        if self.passages is None:
            self.load_sample()
        return self.passages


def download_all_resources(data_dir: Optional[str] = None) -> None:
    """
    Download all required resources for RAG.

    Args:
        data_dir: Base directory for data storage
    """
    data_dir = Path(data_dir or os.path.expanduser("~/.cache/rag_data"))

    print("=" * 60)
    print("RAG Data Download Script")
    print("=" * 60)

    # Download QA datasets
    print("\n1. Downloading Natural Questions dataset...")
    nq = NaturalQuestionsDataset(str(data_dir / "nq"))
    nq.load()

    print("\n2. Downloading TriviaQA dataset...")
    tqa = TriviaQADataset(str(data_dir / "triviaqa"))
    tqa.load()

    # Note about Wikipedia
    print("\n3. Wikipedia corpus options:")
    print()
    print("   Option A: Sample passages (built-in, no download)")
    print("             >>> from src.data import WikipediaSubset")
    print("             >>> wiki = WikipediaSubset()")
    print("             >>> passages = wiki.load_sample()")
    print()
    print("   Option B: Small subset from HuggingFace (~100K passages)")
    print("             >>> wiki = WikipediaSubset(num_passages=100000)")
    print("             >>> passages = wiki.load_from_huggingface()")
    print()
    print("   Option C: Full DPR Wikipedia (~21M passages, ~13GB)")
    print("             >>> wiki = WikipediaPassages()")
    print("             >>> wiki.download()")
    print("             >>> passages = wiki.load()")

    print("\n" + "=" * 60)
    print("QA datasets downloaded!")
    print("=" * 60)


if __name__ == "__main__":
    # Example usage
    print("Loading Natural Questions validation set...")
    nq = NaturalQuestionsDataset()
    nq.load()

    examples = nq.get_validation_examples()
    print(f"\nExample question: {examples[0]['question']}")
    print(f"Answers: {examples[0]['answers']}")

    print("\n" + "-" * 40)
    print("Loading sample Wikipedia passages...")
    wiki = WikipediaSubset()
    passages = wiki.load_sample()

    print(f"\nExample passage:")
    print(f"  Title: {passages[0]['title']}")
    print(f"  Text: {passages[0]['text'][:100]}...")
