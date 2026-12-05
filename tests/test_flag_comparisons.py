import unittest

from src.feafea import CompiledConfig, Evaluator


class TestFlagComparisons(unittest.TestCase):
    def test_ordered_comparisons_handle_incompatible_types(self):
        for source, literal in [
            ({"variants": ["a", "b"], "default": "a"}, "1"),
            ({"variants": [1, 2], "default": 1}, "'a'"),
            ({"default": False}, "'a'"),
        ]:
            for operator in ("<", "<=", ">", ">="):
                with self.subTest(source=source, literal=literal, operator=operator):
                    config = CompiledConfig.from_dict({
                        "flags": {"source": source, "target": {"default": False}},
                        "rules": {"r": {"filter": f"flag:source {operator} {literal}", "variants": {"target": True}}},
                    })
                    self.assertFalse(Evaluator().evaluate(config, "target"))

    def test_ordered_comparisons_still_match_compatible_types(self):
        for source, literal in [
            ({"variants": ["a", "b"], "default": "a"}, "'b'"),
            ({"variants": [1, 2], "default": 1}, "2"),
            ({"default": False}, "1"),
        ]:
            with self.subTest(source=source):
                config = CompiledConfig.from_dict({
                    "flags": {"source": source, "target": {"default": False}},
                    "rules": {"r": {"filter": f"flag:source < {literal}", "variants": {"target": True}}},
                })
                self.assertTrue(Evaluator().evaluate(config, "target"))
