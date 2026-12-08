"""Measure held-out accuracy and local routing latency: python -m training.benchmark_router."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from backend.router import DATA_DIR, Complexity, ModelRouter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", nargs="?", type=Path, default=(DATA_DIR / "routing_validation.tsv"),
        help="TSV with complexity and query columns",
    )
    parser.add_argument("--details", action="store_true", help="show all individual routes")
    parser.add_argument("--repeats", type=int, default=30, help="warm passes over the full test set")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    # Fixture IDs make this benchmark independent of credentials and deployment settings.
    router = ModelRouter("Qwen", "Claude")
    with args.dataset.open(encoding="utf-8") as file:
        examples = list(csv.DictReader(file, delimiter="\t"))
    if not examples or any(
        row.get("complexity") not in Complexity or not row.get("query", "").strip()
        for row in examples
    ):
        parser.error("the dataset must contain nonempty queries labelled simple or complex")

    started = perf_counter_ns()
    router.route_query(examples[0]["query"])
    print(f"First route including model loading: {(perf_counter_ns() - started) / 1e6:.2f} ms")

    durations = [[] for _ in examples]
    routes = {}
    for _ in range(args.repeats):
        for row, times in zip(examples, durations):
            question = row["query"]
            started = perf_counter_ns()
            route = router.route_query(question)
            times.append((perf_counter_ns() - started) / 1e6)
            if question in routes and routes[question] != route:
                raise RuntimeError(f"Inconsistent route for {question!r}")
            routes[question] = route

    counts = Counter()
    for row, times in zip(examples, durations):
        selected = routes[row["query"]].primary
        expected = "Qwen" if row["complexity"] == Complexity.SIMPLE else "Claude"
        counts[expected, selected] += 1
        if args.details or selected != expected:
            print(f"{expected=} | {selected=} | {median(times):.3f} ms | {row['query']}")

    correct = counts["Qwen", "Qwen"] + counts["Claude", "Claude"]
    print(f"Correct routes: {correct}/{len(examples)} ({correct / len(examples):.1%})")
    for name in ("Qwen", "Claude"):
        hits = counts[name, name]
        expected_count = sum(n for (expected, _), n in counts.items() if expected == name)
        predicted_count = sum(n for (_, selected), n in counts.items() if selected == name)
        precision = hits / predicted_count if predicted_count else 0
        recall = hits / expected_count if expected_count else 0
        print(f"{name}: {hits}/{expected_count} recalled, precision {precision:.1%}, recall {recall:.1%}")
    print(f"Unnecessary Claude calls: {counts['Qwen', 'Claude']}; complex cases sent to Qwen: {counts['Claude', 'Qwen']}")
    all_times = [ms for times in durations for ms in times]
    p95 = quantiles(all_times, n=100, method="inclusive")[94] if len(all_times) > 1 else all_times[0]
    print(f"{len(all_times)} warm routes: median {median(all_times):.3f} ms, p95 {p95:.3f} ms")


if __name__ == "__main__":
    main()
