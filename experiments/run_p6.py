"""Offline P6. Prepare, verify frozen inputs, then run into a new directory."""

import argparse
import csv
import io
import json
from pathlib import Path

from mico_network.data_io import ROOT_DIR, sha256_file
from mico_network.p6.inputs import load_inputs, require
from mico_network.p6.simulator import scenarios

SPEC = ROOT_DIR / "experiments/p6"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    config = json.loads((SPEC / "config.json").read_text())
    reference, full, strict, semantic, matrix, hashes = load_inputs()
    cases = scenarios(reference, config)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=cases[0].record(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(c.record() for c in cases)
    hashes["experiments/p6/config.json"] = sha256_file(SPEC / "config.json")
    frozen = {
        "scenarios.csv": buffer.getvalue(),
        "inputs.json": json.dumps(hashes, indent=2, sort_keys=True) + "\n",
        "qwen3.csv": matrix.to_csv(),
    }
    if args.stage == "prepare":
        args.out.mkdir(parents=True, exist_ok=False)
        for name, value in frozen.items():
            (args.out / name).write_text(value)
        print(f"Prepared {len(cases)} scenarios")
        return
    for name, value in frozen.items():
        require(
            (ROOT_DIR / "outputs/p6/design" / name).read_bytes() == value.encode(),
            f"Design drift: {name}",
        )
    from mico_network.p6.experiment import run

    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, config, cases, full, strict, semantic, matrix)


if __name__ == "__main__":
    main()
