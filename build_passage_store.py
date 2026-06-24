"""
Build PassageStore - Disk-backed passage database for efficient ID lookup.

This allows retrieving passages by ID without loading all 21M passages into RAM.
Uses SQLite for reliable storage of millions of passages.
"""

import argparse
import ijson
import sqlite3
import json
from pathlib import Path
from tqdm import tqdm
import time


def build_passage_store(passages_path: str, store_path: str):
    """
    Build passage store from JSON file using SQLite.

    Args:
        passages_path: Path to JSON file with passages
        store_path: Path for the SQLite database file (will add .db extension)
    """
    store_file = Path(store_path + ".db")
    store_file.parent.mkdir(parents=True, exist_ok=True)

    # Remove existing database
    if store_file.exists():
        store_file.unlink()

    print(f"Building passage store from {passages_path}...")
    print(f"Output: {store_file}")

    # Create SQLite database
    conn = sqlite3.connect(str(store_file))
    cursor = conn.cursor()

    # Create table with id as primary key and passage data as JSON
    cursor.execute('''
        CREATE TABLE passages (
            id TEXT PRIMARY KEY,
            data TEXT NOT NULL
        )
    ''')

    start_time = time.time()
    count = 0
    batch = []
    batch_size = 10000

    # Stream passages and add to database
    with open(passages_path, 'rb') as f:
        for passage in tqdm(ijson.items(f, 'item'), desc="Indexing passages", unit=" docs"):
            # Use passage ID as key (or index if no ID)
            passage_id = str(passage.get('id', count))

            # Store as JSON
            batch.append((passage_id, json.dumps(passage)))
            count += 1

            # Batch insert every 10k passages for performance
            if len(batch) >= batch_size:
                cursor.executemany('INSERT INTO passages VALUES (?, ?)', batch)
                conn.commit()
                batch = []

    # Insert remaining passages
    if batch:
        cursor.executemany('INSERT INTO passages VALUES (?, ?)', batch)
        conn.commit()

    # Create index for fast lookups (if not already created by PRIMARY KEY)
    print("Creating index...")
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_id ON passages(id)')
    conn.commit()
    conn.close()

    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"Passage store built successfully!")
    print(f"  Total passages: {count:,}")
    print(f"  Time elapsed: {elapsed/60:.1f} minutes")
    print(f"  Database location: {store_file}")

    # Check database size
    total_size = store_file.stat().st_size
    print(f"  Database size: {total_size / (1024**3):.2f} GB")
    print(f"{'='*60}")


def test_passage_store(store_path: str, test_ids: list = None):
    """
    Test the passage store with sample lookups.

    Args:
        store_path: Path to the SQLite database
        test_ids: List of passage IDs to test (default: ['1', '100', '1000'])
    """
    if test_ids is None:
        test_ids = ['1', '100', '1000', '10000']

    # Add .db extension if not present
    db_file = store_path if store_path.endswith('.db') else store_path + '.db'

    print(f"\nTesting passage store: {db_file}")

    # Open SQLite database
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    # Get total count
    cursor.execute('SELECT COUNT(*) FROM passages')
    total = cursor.fetchone()[0]
    print(f"Total passages in store: {total:,}")

    print(f"\nTesting lookups for IDs: {test_ids}")
    for pid in test_ids:
        cursor.execute('SELECT data FROM passages WHERE id = ?', (pid,))
        result = cursor.fetchone()

        if result:
            passage = json.loads(result[0])
            print(f"\n  ID {pid}:")
            print(f"    Title: {passage.get('title', 'N/A')}")
            print(f"    Text: {passage.get('text', '')[:100]}...")
        else:
            print(f"\n  ID {pid}: Not found")

    conn.close()


def lookup_passages(store_path: str, passage_ids: list):
    """
    Look up specific passages by ID (utility function).

    Args:
        store_path: Path to the SQLite database
        passage_ids: List of passage IDs to retrieve

    Returns:
        List of passage dicts
    """
    # Add .db extension if not present
    db_file = store_path if store_path.endswith('.db') else store_path + '.db'

    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()

    passages = []
    for pid in passage_ids:
        pid_str = str(pid)
        cursor.execute('SELECT data FROM passages WHERE id = ?', (pid_str,))
        result = cursor.fetchone()

        if result:
            passages.append(json.loads(result[0]))
        else:
            passages.append(None)

    conn.close()
    return passages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build passage store for efficient ID lookup")
    parser.add_argument(
        "--passages-path",
        type=str,
        default="data/wiki_dpr_passages.json",
        help="Path to passages JSON file"
    )
    parser.add_argument(
        "--store-path",
        type=str,
        default="data/passage_store",
        help="Path for passage store database (without extension)"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test the store after building"
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Only test existing store, don't build"
    )
    parser.add_argument(
        "--test-ids",
        type=str,
        nargs='+',
        default=['1', '100', '1000', '10000', '100000'],
        help="IDs to test"
    )

    args = parser.parse_args()

    if not args.test_only:
        build_passage_store(args.passages_path, args.store_path)

    if args.test or args.test_only:
        test_passage_store(args.store_path, args.test_ids)
