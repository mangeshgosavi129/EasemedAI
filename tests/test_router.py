import csv
import unittest
from collections import Counter
from unittest.mock import patch

from backend.router import DATA_DIR, Complexity, ModelRouter, classify_instruction
from training.train_router import train_classifier


def corpus(split):
    with (DATA_DIR / f"routing_{split}.tsv").open(encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


class LocalClassifierTests(unittest.TestCase):
    def test_runtime_matches_training_pipeline(self):
        vectorizer, classifier = train_classifier()
        queries = ["VIAL vial VIAL", "unseenword", "What’s the per-strip price in ₹?"]
        for split in ("train", "validation"):
            queries.extend(row["query"] for row in corpus(split))
        expected = classifier.predict(vectorizer.transform(queries))
        actual = [classify_instruction(query) == Complexity.COMPLEX for query in queries]
        self.assertEqual(actual, expected.tolist())

    def test_splits_are_unique_disjoint_and_labelled(self):
        seen = set()
        for split in ("train", "validation"):
            rows = corpus(split)
            for row in rows:
                with self.subTest(split=split, query=row["query"]):
                    normalized = " ".join(row["query"].casefold().split())
                    self.assertTrue(normalized)
                    self.assertNotIn(normalized, seen)
                    seen.add(normalized)
                    self.assertIn(row["complexity"], {"simple", "complex"})

    def test_balanced_quotation_splits(self):
        for split, size in (("train", 150), ("validation", 100)):
            rows = corpus(split)
            self.assertEqual(set(rows[0]), {"complexity", "query"})
            self.assertEqual(Counter(row["complexity"] for row in rows),
                             {"simple": size, "complex": size})

    def test_large_evaluation_per_class(self):
        totals = Counter()
        correct = Counter()
        for example in corpus("validation"):
            expected = example["complexity"]
            totals[expected] += 1
            correct[expected] += classify_instruction(example["query"]) == expected
        self.assertGreaterEqual(sum(correct.values()) / sum(totals.values()), 0.95)
        for expected in Complexity:
            with self.subTest(target=expected):
                self.assertGreaterEqual(totals[expected], 100)
                self.assertGreaterEqual(correct[expected] / totals[expected], 0.90)

    def test_manual_routes_use_configured_model_ids(self):
        router = ModelRouter("local-qwen", "private-claude")
        for level, primary, fallback in [
            (Complexity.SIMPLE, "local-qwen", "private-claude"),
            (Complexity.COMPLEX, "private-claude", "local-qwen"),
        ]:
            with self.subTest(level=level):
                route = router.select(level)
                self.assertEqual((route.primary, route.fallback), (primary, fallback))

    def test_automatic_routes_preserve_configuration_and_emit_selection(self):
        router = ModelRouter("Qwen", "Claude")
        for query, expected in [
            ("Which rate is printed for each vial?", Complexity.SIMPLE),
            ("Explain why the invoices show a discrepancy.", Complexity.COMPLEX),
        ]:
            with self.subTest(query=query), patch("backend.router.log_selection") as logged:
                route = router.route_query(query)
                model_ids = ("Qwen", "Claude") if expected == Complexity.SIMPLE else ("Claude", "Qwen")
                self.assertEqual((route.primary, route.fallback), model_ids)
                logged.assert_called_once_with(*model_ids, expected.value)

    def test_unicode_and_case_normalization(self):
        normal = classify_instruction("List the quoted prices.")
        self.assertEqual(normal, Complexity.SIMPLE)
        self.assertEqual(classify_instruction("ＬＩＳＴ　ＴＨＥ　ＱＵＯＴＥＤ　ＰＲＩＣＥＳ。"), normal)

    def test_negation_and_mixed_intent(self):
        for query, expected in [
            ("Copy every quoted price without recommending a supplier.", Complexity.SIMPLE),
            ("Extract the invoice IDs and then recommend which offer to accept.", Complexity.COMPLEX),
            ("Do not compare bids, just extract their unit rates.", Complexity.SIMPLE),
            ("Do not compare delivery schedules but recommend a supplier based on price.", Complexity.COMPLEX),
        ]:
            with self.subTest(query=query):
                self.assertEqual(classify_instruction(query), expected)

    def test_empty_or_invalid_query_has_no_route(self):
        router = ModelRouter("Qwen", "Claude")
        for invalid in (None, 0, "", "\t\n"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                router.route_query(invalid)
