# TSV/FASTA helpers, SafeCSV, file checks

from pathlib import Path
from typing import Union


def tail_lines(path: Union[str, Path], n: int) -> str:
    """Return the last ``n`` lines of a text file ("" if missing or ``n <= 0``)."""
    path = Path(path)
    if n <= 0 or not path.exists():
        return ""
    lines = path.read_text(errors="replace").splitlines()
    return "\n".join(lines[-n:])
