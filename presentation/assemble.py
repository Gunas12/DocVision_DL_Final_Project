"""Refresh the ordered Beamer body from the five speaker-owned slide sources."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
frames = {}
for path in sorted((ROOT / "slides").glob("u*.tex")):
    source = path.read_text(encoding="utf-8")
    for frame in re.findall(r"\\begin\{frame\}.*?\\end\{frame\}", source, re.DOTALL):
        match = re.search(r"\{S(\d+)\b", frame)
        if match is None or int(match[1]) in frames:
            raise ValueError(f"Missing or duplicate slide number in {path.name}")
        # Insert timing inside the frame body, after its title.
        end_title = frame.index("}", match.end())
        frames[int(match[1])] = (
            frame[: end_title + 1] + r"\paceframe{}" + frame[end_title + 1 :]
        )
if set(frames) != set(range(1, 15)):
    raise ValueError("Expected slide titles numbered S1 through S14")
(ROOT / "build").mkdir(exist_ok=True)
(ROOT / "build" / "ordered.tex").write_text(
    "\n\n".join(frames[i] for i in range(1, 15)) + "\n", encoding="utf-8"
)
