"""Drop conversations already used in other samples (matched by conversation_hash)."""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--exclude", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seen = set()
    for path in a.exclude:
        with open(path, encoding="utf-8") as f:
            for line in f:
                seen.add(json.loads(line)["conversation_hash"])
    kept = total = 0
    with open(a.raw, encoding="utf-8") as fin, open(a.out, "w", encoding="utf-8") as fout:
        for line in fin:
            total += 1
            if json.loads(line)["conversation_hash"] not in seen:
                fout.write(line)
                kept += 1
    print(f"read {total} conversations, kept {kept} new ones")


if __name__ == "__main__":
    main()
