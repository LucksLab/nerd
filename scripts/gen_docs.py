#!/usr/bin/env python3
"""Regenerate docs/reference/ and AGENTS.md from the workflow and engine specs.

    python scripts/gen_docs.py          # write the files
    python scripts/gen_docs.py --check  # exit 1 if any file is out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nerd.specs.agents import render_agents_md  # noqa: E402
from nerd.specs.render import reference_docs  # noqa: E402


def expected() -> Dict[Path, str]:
    files = {ROOT / "docs" / "reference" / name: text for name, text in reference_docs().items()}
    files[ROOT / "AGENTS.md"] = render_agents_md()
    return files


def stale_files() -> List[Path]:
    """Files whose content differs from the specs, plus reference pages that should not exist."""
    files = expected()
    stale = [path for path, text in files.items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    reference = ROOT / "docs" / "reference"
    if reference.is_dir():
        stale += sorted(set(reference.glob("*.md")) - set(files))
    return stale


def main() -> int:
    parser = argparse.ArgumentParser(description="Regenerate docs/reference/ and AGENTS.md.")
    parser.add_argument("--check", action="store_true", help="Only report stale files.")
    args = parser.parse_args()
    stale = stale_files()
    files = expected()
    for path in stale:
        print("%s %s" % ("stale:" if args.check else "wrote:", path.relative_to(ROOT)))
        if args.check:
            continue
        if path in files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(files[path], encoding="utf-8")
        else:
            path.unlink()
    return 1 if (args.check and stale) else 0


if __name__ == "__main__":
    sys.exit(main())
