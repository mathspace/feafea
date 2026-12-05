"""Benchmark representative compilation and evaluation paths with timeit."""

import argparse
import json
import statistics
import timeit
from pathlib import Path

from src.feafea import CompiledConfig, Evaluator


def make_config(size):
    return {
        "flags": {f"feature_{i}": {"default": False} for i in range(size)},
        "filters": {"eligible": "attr:country in ['AU', 'NZ'] and attr:age >= 18"},
        "rules": {
            f"rule_{i}": {
                "filter": "filter:eligible and insplit(attr:user, 0, 50)",
                "variants": {f"feature_{i}": True},
                "split_group": f"group_{i}",
            }
            for i in range(size)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write median seconds per operation to JSON")
    parser.add_argument("--compare", type=Path, help="compare with a previously saved JSON result")
    parser.add_argument("--repeat", type=int, default=7)
    args = parser.parse_args()
    small = make_config(1)
    large = make_config(30)
    compiled = CompiledConfig.from_dict(large)
    default_only = CompiledConfig.from_dict({"flags": {"feature": {"default": False}}})
    evaluator = Evaluator()
    recorded = Evaluator(record_evaluations=True)
    attrs = {"country": "AU", "age": 32, "user": "user_42", "groups": {"a", "b", "c"}}
    all_names = list(compiled.flags)

    def evaluate_recorded():
        recorded.evaluate(compiled, "feature_0", attrs)
        recorded.pop_evaluations()

    cases = {
        "compile_empty": lambda: CompiledConfig.from_dict({}),
        "compile_small": lambda: CompiledConfig.from_dict(small),
        "compile_large": lambda: CompiledConfig.from_dict(large),
        "evaluate_default": lambda: evaluator.evaluate(default_only, "feature", {}),
        "evaluate_single": lambda: evaluator.evaluate(compiled, "feature_0", attrs),
        "evaluate_no_match": lambda: evaluator.evaluate(compiled, "feature_0", {"country": "US", "age": 32}),
        "evaluate_all": lambda: evaluator.evaluate_all(compiled, all_names, attrs),
        "evaluate_recorded": evaluate_recorded,
    }
    baseline = json.loads(args.compare.read_text()) if args.compare else {}
    results = {}
    for name, func in cases.items():
        timer = timeit.Timer(func)
        loops, _ = timer.autorange()
        samples = timer.repeat(repeat=args.repeat, number=loops)
        elapsed = statistics.median(samples) / loops
        results[name] = elapsed
        comparison = f"  ({baseline[name] / elapsed:.2f}x baseline)" if name in baseline else ""
        print(f"{name:20} {elapsed * 1e6:10.2f} us/op{comparison}", flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
