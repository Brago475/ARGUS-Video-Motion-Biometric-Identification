"""Creates subject-disjoint train/val/test splits and freezes them in splits.json.

Datasets already in the file keep their assignment, so a test subject can never
move into training later. --force rebuilds the named datasets.
"""

import argparse
import json
from collections import Counter

from loaders.base import make_splits
from loaders.registry import LOADERS, get_loader
from pipeline.config import drive_root, load_config, splits_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="*", help="datasets to add (default: all configured)")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data_cfg = load_config("datasets")
    root = drive_root(data_cfg)
    split_cfg = data_cfg["splits"]
    path = splits_path(data_cfg)

    if path.exists():
        with open(path) as f:
            splits = json.load(f)
    else:
        splits = {"seed": split_cfg["seed"], "ratios": split_cfg["ratios"], "datasets": {}}

    names = args.dataset or [n for n in data_cfg["datasets"] if n in LOADERS]
    for name in names:
        if name in splits["datasets"] and not args.force:
            print(f"{name}: kept existing split")
            continue
        subjects = get_loader(name).subjects(data_cfg["datasets"][name], root)
        splits["datasets"][name] = make_splits(subjects, splits["ratios"], splits["seed"])

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(splits, f, indent=2, sort_keys=True)

    for name in names:
        counts = Counter(splits["datasets"][name].values())
        print(f"{name}: {sum(counts.values())} subjects  "
              f"train {counts['train']}  val {counts['val']}  test {counts['test']}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()