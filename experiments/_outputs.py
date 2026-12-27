"""Keep new experiment artifacts separate from the measured reference tree."""

from pathlib import Path


def add_root(parser):
    parser.add_argument("--output-root", type=Path, default=Path("runs/local"),
                        help="Parent for fresh experiment directories (default runs/local)")


def writable(path):
    """Reject aliases of the reference tree, including resolved links and '..'."""
    resolved = path.resolve()
    for base in (Path.cwd(), Path(__file__).resolve().parents[1]):
        for name in ("results", "benchmarks"):
            if resolved.is_relative_to((base/name).resolve()):
                raise ValueError(f"The {name} archive is read-only. Choose a separate output root.")
    return path
