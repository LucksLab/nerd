"""Bundle docs/design/fixtures/*.json into fixtures.js so the prototype opens from file:// (no server, no CDN)."""
import json
from pathlib import Path

here = Path(__file__).parent
fix = {p.stem: json.loads(p.read_text()) for p in sorted((here.parent / "fixtures").glob("*.json"))}
(here / "fixtures.js").write_text("window.FIX = " + json.dumps(fix, separators=(",", ":")) + ";\n")
print("wrote fixtures.js:", ", ".join(fix))
