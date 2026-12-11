#!/usr/bin/env python3
"""Per-sample musical metrics of generated samples next to length-matched data.

Pooled metrics (`sp-midi metrics DIR`) let sparse samples dominate, because a
fixed number of tokens covers more bars when there are few notes in them. This
prints medians over samples instead, and cuts the reference streams to the
same number of tokens. "stuck" is the share of samples where one drum makes up
90% or more of the notes.

  python3 scripts/sample-stats.py --reference data/drums20k/val-tokens \\
    lstm=data/drums20k/lstm/gen-compare,data/drums20k/lstm-s43/gen-compare

Each argument is NAME=DIR[,DIR...]; directories are pooled, e.g. over seeds.
Reads event-format tokens only. Needs target/release/sp-midi.
"""

import argparse
import collections
import json
import statistics
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "target/release/sp-midi"


def measure(path, codec):
    run = subprocess.run(
        [BIN, "metrics", path, "--json", "--codec", codec],
        capture_output=True, text=True, check=True,
    )
    result = json.loads(run.stdout)
    notes = collections.Counter(t for t in path.read_text().split() if t[0] == "N")
    total = sum(notes.values())
    result["stuck"] = total > 0 and notes.most_common(1)[0][1] >= 0.9 * total
    return result


def cut_streams(directory, length, output):
    """Opening `length` tokens of every stream at least that long."""
    for path in sorted(directory.glob("*.tok")):
        tokens = path.read_text().split()[:length]
        if len(tokens) < length:
            continue
        while not tokens[-1].startswith(("D", "R")):  # end on a whole event
            tokens.pop()
        (output / path.name).write_text(" ".join(tokens + ["<EOS>"]))
    return sorted(output.glob("*.tok"))


def report(name, paths, codec):
    with ThreadPoolExecutor() as pool:
        rows = list(pool.map(lambda path: measure(path, codec), paths))

    def quartiles(key):
        return statistics.quantiles([r[key] for r in rows if r[key] is not None], n=4)

    low, mid, high = quartiles("notes_per_active_bar")
    sparse = sum(r["notes_per_active_bar"] <= 5 for r in rows) / len(rows)
    stuck = sum(r["stuck"] for r in rows) / len(rows)
    print(
        f"{name:20} {len(rows):5} {mid:6.1f} ({low:4.1f}-{high:4.1f}) "
        f"{quartiles('polyphony')[1]:5.2f} {quartiles('repeat_1')[1]:5.2f} "
        f"{quartiles('repeat_4')[1]:5.2f} {sparse:6.0%} {stuck:6.0%}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--length", type=int, default=896, help="tokens per sample")
    parser.add_argument("samples", nargs="*", metavar="NAME=DIR[,DIR...]")
    args = parser.parse_args()
    codec = args.reference / "codec.json"

    print(f"{'':20} {'n':>5} {'notes/abar':>18} {'poly':>5} {'rep1':>5} {'rep4':>5} "
          f"{'<=5/ab':>6} {'stuck':>6}")
    for sample in args.samples:
        name, _, directories = sample.partition("=")
        report(name, [p for d in directories.split(",") for p in sorted(Path(d).glob("*.tok"))], codec)
    with tempfile.TemporaryDirectory() as output:
        report("data", cut_streams(args.reference, args.length, Path(output)), codec)


if __name__ == "__main__":
    main()
