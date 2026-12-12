"""Recreate the source variants outside the repository. No build or Git ref changes."""
import argparse
import io
from pathlib import Path
import subprocess
import zipfile

from instrument import instrument, replace


REPO = Path(__file__).resolve().parents[3]
BASE = "bc80fb7"
HIST = "297545b"
STAGED = "8750d37"


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="new scratch directory")
    root = parser.parse_args().root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    variants = dict(tag="v0.1.65", baseline=BASE, borrow=BASE, move=HIST, both=HIST,
                    probe_old=BASE, probe_new=HIST, staged=STAGED)
    for name, commit in variants.items():
        dest = root / name
        raw = git("archive", "--format=zip", commit, "CMakeLists.txt", "ctboost", "include",
                  "src", "cuda", "tests/native")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            archive.extractall(dest)
        if name in ("borrow", "move"):
            path = "src/core/tree_build_cpu.cpp"
            # This one file contains both the root move and child borrowing.
            revision = HIST if name == "borrow" else BASE
            text = git("show", f"{revision}:{path}").decode("utf-8")
            move = "options.distributed, std::move(local_node_stats))"
            copy = "options.distributed, local_node_stats)"
            if name == "borrow":
                text = replace(text, move, copy)
                text = replace(text, "#include <utility>\n", "")
            else:
                text = replace(text, copy, move)
                text = replace(text, "#include <limits>", "#include <limits>\n#include <utility>")
            (dest / path).write_text(text, encoding="utf-8")
        if name.startswith("probe"):
            instrument(dest)
        print(name, commit)


if __name__ == "__main__":
    main()
