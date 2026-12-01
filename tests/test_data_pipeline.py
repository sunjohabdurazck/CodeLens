import random

from codelens.data.dedup import (
    cluster_near_duplicates,
    cross_split_leaks,
    normalise_identifiers,
)
from codelens.data.extract import (
    classify_task,
    detect_language,
    extract_code_blocks,
    iter_pairs,
)
from codelens.data.split import repeated_group_kfold, split_records, verify_no_leakage


# ---------------- extraction regressions ---------------------------------------------------
def test_cpp_fence_regression():
    # Original regex returned [("unknown", "and")] for this input.
    text = "```c++\nint main(){return 0;}\n```\nand\n```python\nprint(1)\n```\n"
    blocks = list(extract_code_blocks(text))
    assert [b[0] for b in blocks] == ["cpp", "python"]
    assert "int main" in blocks[0][1] and blocks[1][1] == "print(1)"


def test_csharp_alias_and_tilde_fence():
    assert list(extract_code_blocks("```c#\nConsole.WriteLine(1);\n```"))[0][0] == "csharp"
    assert list(extract_code_blocks("~~~js\nlet a = 1;\n~~~"))[0][0] == "javascript"


def test_language_heuristic_only_when_confident():
    assert detect_language("def f(x):\n    return x\n", "unknown") == ("python", "heuristic")
    assert detect_language("x", "unknown")[0] == "unknown"
    assert detect_language("print(1)", "python") == ("python", "fence")


def test_one_record_per_turn_with_primary_block():
    conv = {"id": "c1", "turns": [
        {"role": "user", "text": "Write a function that adds two numbers in python please"},
        {"role": "assistant", "text": "```python\ndef add(a, b):\n    return a + b  # primary block here\n```\nrun:\n```bash\npython x.py --flag value\n```"},
    ]}
    pairs = list(iter_pairs([conv], min_code_chars=10))
    assert len(pairs) == 1 and pairs[0].n_code_blocks == 2 and pairs[0].language == "python"


def test_context_dependent_flag():
    conv = {"id": "c2", "turns": [
        {"role": "user", "text": "Write a python function to sort a list of ints"},
        {"role": "assistant", "text": "```python\ndef s(x):\n    return sorted(x)\n    # done\n```"},
        {"role": "user", "text": "fix the above code so it handles None"},
        {"role": "assistant", "text": "```python\ndef s(x):\n    return sorted(x or [])\n    # ok\n```"},
    ]}
    pairs = list(iter_pairs([conv], min_code_chars=10))
    assert [p.context_dependent for p in pairs] == [False, True]


def test_task_classifier_smoke():
    assert classify_task("Fix this error: TypeError") == "debugging"
    assert classify_task("Implement binary search algorithm") == "algorithm"


# ---------------- dedup -------------------------------------------------------------------
def test_near_duplicates_cluster_and_distinct_do_not():
    a = "Write a python function that returns the sum of a list of integers and handles empty input"
    b = "write a Python function that returns the sum of a list of integers, and handles empty input!"
    c = "Create a REST endpoint in Flask that authenticates a user with a JWT token"
    ids = cluster_near_duplicates([a, b, c], threshold=0.7)
    assert ids[0] == ids[1] and ids[2] != ids[0]


def test_identifier_normalisation_catches_renames():
    x = "def total(items):\n    t = 0\n    for item in items:\n        t += item\n    return t"
    y = "def calc(xs):\n    s = 0\n    for e in xs:\n        s += e\n    return s"
    assert normalise_identifiers(x) == normalise_identifiers(y)


# ---------------- split: the properties that matter --------------------------------------
def _toy_records(n_groups=60, seed=0):
    rng = random.Random(seed)
    recs = []
    for g in range(n_groups):
        base_prompt = f"task {g}: " + " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "sort", "parse", "merge", "graph"]) for _ in range(14)) + f" variant{g}"
        base_code = f"def f{g}(x):\n    return [v * {g} for v in x if v % {g + 2} == 0]\n# {g}\n"
        for k in range(rng.randint(1, 4)):  # several generations / duplicates per group
            recs.append({"conversation_id": f"conv{g}", "turn_index": k, "prompt": base_prompt + ("" if k == 0 else " ."),
                         "code": base_code + "\n" * k, "user_hash": f"u{g % 40}"})
    return recs


def test_split_has_no_group_conversation_or_user_leakage_and_is_deterministic():
    recs = _toy_records()
    fr = {"train": 0.7, "val": 0.15, "test": 0.15}
    ids1, groups1, splits1, man1 = split_records(recs, fr, seed=7)
    ids2, groups2, splits2, man2 = split_records(list(reversed(recs)), fr, seed=7)
    verify_no_leakage(recs, splits1, groups1)
    # deterministic regardless of input order
    a = dict(zip(ids1, splits1))
    b = dict(zip(ids2, splits2))
    assert a == b
    assert {s: v["sha256"] for s, v in man1["splits"].items()} == {s: v["sha256"] for s, v in man2["splits"].items()}


def test_cross_split_near_duplicate_audit_is_empty():
    recs = _toy_records()
    ids, groups, splits, _ = split_records(recs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=3)
    tr = [r["prompt"] for r, s in zip(recs, splits) if s == "train"]
    te = [r["prompt"] for r, s in zip(recs, splits) if s == "test"]
    assert cross_split_leaks(tr, te, threshold=0.8) == []


def test_naive_conversation_split_would_leak_but_group_split_does_not():
    # Same prompt text in two *different* conversations: conversation-level split can separate them.
    recs = [{"conversation_id": f"c{i}", "turn_index": 0, "prompt": "Write a function to reverse a linked list in place",
             "code": "def rev(h):\n    p=None\n    while h:\n        h.next,p,h=p,h,h.next\n    return p", "user_hash": f"u{i}"}
            for i in range(10)]
    ids, groups, splits, _ = split_records(recs, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    assert len(set(splits)) == 1  # the 10 clones form one group -> cannot be separated


def test_repeated_group_kfold_never_splits_a_group():
    groups = [i // 3 for i in range(60)]
    for r, f, tr, te in repeated_group_kfold(groups, k=5, repeats=2, seed=1):
        assert not ({groups[i] for i in tr} & {groups[i] for i in te})
