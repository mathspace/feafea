import unittest

from src.feafea import CompiledConfig, Evaluator


class TestEngineStates(unittest.TestCase):
    def test_config_without_flags_compiles(self):
        for config in ({}, {"filters": {"unused": "attr:x = 1"}}):
            with self.subTest(config=config):
                compiled = CompiledConfig.from_dict(config)
                self.assertEqual(Evaluator().evaluate_all(compiled, []), {})

    def test_shared_filter_is_not_a_cycle(self):
        config = CompiledConfig.from_dict({
            "flags": {"target": {"default": False}},
            "filters": {"common": "attr:x = 1", "left": "filter:common", "right": "filter:common"},
            "rules": {"r": {"filter": "filter:left and filter:right", "variants": {"target": True}}},
        })
        self.assertTrue(Evaluator().evaluate(config, "target", {"x": 1}))
        self.assertFalse(Evaluator().evaluate(config, "target", {"x": 2}))

    def test_filter_cycle_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "circular reference"):
            CompiledConfig.from_dict({
                "flags": {"target": {"default": False}},
                "filters": {"first": "filter:second", "second": "filter:first"},
                "rules": {"r": {"filter": "filter:first", "variants": {"target": True}}},
            })
