import unittest

from src.feafea import CompiledConfig, Evaluator


class TestCompilerSharing(unittest.TestCase):
    def test_rule_dependency_diamond_and_back_edge(self):
        definition = {
            "flags": {name: {"default": False} for name in ("leaf", "left", "right", "root")},
            "rules": {
                "set_leaf": {"filter": "attr:eligible", "variants": {"leaf": True}},
                "set_left": {"filter": "flag:leaf", "variants": {"left": True}},
                "set_right": {"filter": "flag:leaf", "variants": {"right": True}},
                "set_root": {"filter": "flag:left and flag:right", "variants": {"root": True}},
            },
        }
        compiled = CompiledConfig.from_dict(definition)
        evaluator = Evaluator()
        for eligible in (True, False):
            self.assertIs(evaluator.evaluate(compiled, "root", {"eligible": eligible}), eligible)

        definition["rules"]["set_leaf"]["filter"] = "flag:root"
        with self.assertRaisesRegex(ValueError, "circular reference"):
            CompiledConfig.from_dict(definition)

    def test_compiled_predicates_keep_their_own_bindings(self):
        def compile_config(first, second, gate, available):
            flags = {name: {"default": False} for name in ("first", "second", "gate_flag")}
            flags["available"] = {"default": available}
            return CompiledConfig.from_dict({
                "flags": flags,
                "rules": {
                    "gate": {"enabled": gate, "priority": 1, "variants": {"gate_flag": True}},
                    "first_set": {
                        "filter": f"(filter:missing or attr:id in [{first}]) and rule:gate and flag:available",
                        "split_group": "shared",
                        "variants": {"first": True},
                    },
                    "second_set": {
                        "filter": f"(filter:missing or attr:id in [{second}]) and rule:gate and flag:available",
                        "split_group": "shared",
                        "variants": {"second": True},
                    },
                },
            })

        configs = [
            (compile_config(10, 20, True, True), 10, 20),
            (compile_config(20, 10, True, True), 20, 10),
            (compile_config(10, 20, False, True), None, None),
            (compile_config(10, 20, True, False), None, None),
        ]
        evaluator = Evaluator()
        for compiled, first_id, second_id in configs:
            for cfg in (compiled, CompiledConfig.from_bytes(compiled.to_bytes())):
                for user_id in (10, 20):
                    with self.subTest(first=first_id, second=second_id, user=user_id):
                        actual = evaluator.evaluate_all(cfg, ["first", "second"], {"id": user_id})
                        self.assertEqual(actual, {"first": user_id == first_id, "second": user_id == second_id})
