
import math
import random
import statistics
import time

from collections import Counter, defaultdict

from research_engine import BM25Index


class PythonBM25Index:
    """Pure Python reference implementation."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.document_count = len(documents)
        self.postings = defaultdict(list)
        self.document_lengths = []

        for doc_id, document in enumerate(documents):
            tokens = self.tokenize(document)
            self.document_lengths.append(len(tokens))

            for term, frequency in Counter(tokens).items():
                self.postings[term].append(
                    (doc_id, frequency)
                )

        self.average_length = (
            sum(self.document_lengths)
            / self.document_count
        )

    @staticmethod
    def tokenize(text):
        cleaned = "".join(
            char if char.isalnum() else " "
            for char in text
        )
        return [
            token.lower()
            for token in cleaned.split()
        ]

    def search(self, query, top_k=5):
        scores = defaultdict(float)
        terms = sorted(set(self.tokenize(query)))

        for term in terms:
            postings = self.postings.get(term, [])

            if not postings:
                continue

            df = len(postings)

            idf = math.log(
                1.0
                + (self.document_count - df + 0.5)
                / (df + 0.5)
            )

            for doc_id, frequency in postings:
                dl = self.document_lengths[doc_id]

                normalization = self.k1 * (
                    1.0 - self.b
                    + self.b * dl / self.average_length
                )

                score = (
                    idf
                    * frequency
                    * (self.k1 + 1.0)
                    / (frequency + normalization)
                )

                scores[doc_id] += score

        return sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:top_k]


def generate_documents(count, words_per_document=150):
    rng = random.Random(42)

    vocabulary = [
        f"term{i}" for i in range(5000)
    ]

    return [
        " ".join(
            rng.choices(
                vocabulary,
                k=words_per_document,
            )
        )
        for _ in range(count)
    ]


def generate_queries(count=100):
    rng = random.Random(123)

    return [
        " ".join(
            f"term{rng.randrange(5000)}"
            for _ in range(5)
        )
        for _ in range(count)
    ]


def benchmark_build(engine, documents, repeats=3):
    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        index = engine(documents)
        elapsed = time.perf_counter() - start

        timings.append(elapsed)
        del index

    return statistics.median(timings)


def benchmark_search(index, queries, repeats=5):
    timings = []

    # Warm-up
    for query in queries[:10]:
        index.search(query, top_k=10)

    for _ in range(repeats):
        start = time.perf_counter()

        for query in queries:
            index.search(query, top_k=10)

        elapsed = time.perf_counter() - start
        timings.append(elapsed / len(queries))

    return statistics.median(timings)


def verify_equivalence(python_index, rust_index, queries):
    for query in queries:
        python_results = python_index.search(
            query, top_k=10
        )
        rust_results = rust_index.search(
            query, top_k=10
        )

        assert len(python_results) == len(rust_results)

        for python_result, rust_result in zip(
            python_results, rust_results
        ):
            assert python_result[0] == rust_result[0]

            assert math.isclose(
                python_result[1],
                rust_result[1],
                rel_tol=1e-9,
                abs_tol=1e-12,
            )


def run_benchmark(document_count):
    print(f"\n{'=' * 60}")
    print(f"Documents: {document_count:,}")
    print(f"{'=' * 60}")

    documents = generate_documents(document_count)
    queries = generate_queries()

    python_build = benchmark_build(
        PythonBM25Index, documents
    )

    rust_build = benchmark_build(
        BM25Index, documents
    )

    python_index = PythonBM25Index(documents)
    rust_index = BM25Index(documents)

    verify_equivalence(
        python_index,
        rust_index,
        queries,
    )

    python_search = benchmark_search(
        python_index, queries
    )

    rust_search = benchmark_search(
        rust_index, queries
    )

    print("Ranking and score equivalence: PASSED")

    print("\nIndex construction:")
    print(f"Python:  {python_build:.6f} s")
    print(f"Rust:    {rust_build:.6f} s")
    print(
        f"Speedup: {python_build / rust_build:.2f}x"
    )

    print("\nSearch latency per query:")
    print(f"Python:  {python_search * 1000:.4f} ms")
    print(f"Rust:    {rust_search * 1000:.4f} ms")
    print(
        f"Speedup: {python_search / rust_search:.2f}x"
    )


if __name__ == "__main__":
    for size in [1000, 5000, 10000]:
        run_benchmark(size)
