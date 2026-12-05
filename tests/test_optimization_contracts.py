import unittest

import jsonschema

from src.feafea import CompiledConfig, Evaluator, _config_schema, _hash_percent


class TestOptimizationContracts(unittest.TestCase):
    def test_split_buckets_are_stable(self):
        # Exact buckets from the original MD5-based implementation.
        for value, seed, expected in (
            ("", "", "0x1.a058184eea5dbp+5"),
            ("u123", "rollout", "0x1.db6e52d493bf4p+5"),
            ("東京", "group", "0x1.2c95f2c6f9181p+6"),
        ):
            with self.subTest(value=value, seed=seed):
                self.assertEqual(_hash_percent(value, seed).hex(), expected)

    def test_set_validation_tracks_element_type_during_iteration(self):
        class First(str):
            pass

        class Second(str):
            pass

        first = First("first")
        second = Second("second")

        class ChangingSet(set):
            def __iter__(self):
                yield first
                first.__class__ = Second
                yield second

        config = CompiledConfig.from_dict({"flags": {"feature": {"default": False}}})
        self.assertFalse(Evaluator().evaluate(config, "feature", {"values": ChangingSet([first, second])}))

    def test_schema_validation_selects_the_same_error(self):
        invalid_configs = [
            {"flags": "invalid"},
            {"flags": {"a": {"default": 1}}},
            {"flags": {"a": {"default": False, "extra": 1}}},
            {"flags": {}, "rules": {"r": {"variants": {}}}},
            {"flags": {}, "unexpected": True},
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(jsonschema.ValidationError) as expected:
                    jsonschema.validate(config, _config_schema)
                with self.assertRaises(jsonschema.ValidationError) as actual:
                    CompiledConfig.from_dict(config)
                self.assertEqual(str(actual.exception), str(expected.exception))
                self.assertEqual(list(actual.exception.absolute_path), list(expected.exception.absolute_path))
                self.assertEqual(list(actual.exception.absolute_schema_path), list(expected.exception.absolute_schema_path))

    def test_serialized_config_preserves_evaluation(self):
        config = CompiledConfig.from_dict({
            "flags": {"feature": {"default": False}},
            "rules": {"enabled": {"filter": "attr:country = 'AU'", "variants": {"feature": True}}},
        })
        restored = CompiledConfig.from_bytes(config.to_bytes())
        self.assertEqual(restored.checksum, config.checksum)
        evaluator = Evaluator()
        for attributes in ({"country": "AU"}, {"country": "NZ"}, {}):
            with self.subTest(attributes=attributes):
                self.assertEqual(evaluator.evaluate(restored, "feature", attributes), evaluator.evaluate(config, "feature", attributes))
