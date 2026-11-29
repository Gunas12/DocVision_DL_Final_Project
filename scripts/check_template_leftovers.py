"""Fail if the report or slides still contain template or placeholder text.

Checked: report/report.tex, report/sections/*.tex, presentation/main.tex, presentation/slides/*.tex.
Leftover template text is an automatic deduction, so run this before every freeze.

Usage: python scripts/check_template_leftovers.py   (exit code 1 if anything is found)
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = [
    r"\bTODO\b",
    r"\bFIXME\b",
    r"\bTBD\b",
    r"lorem ipsum",
    r"Write only your own section",
    r"Identify applicable fund",
    r"Authors' Names?",
    r"Name of Author",
    r"line 1 \(of Affiliation\)",
    r"line 2: name of organization",
    r"email address or ORCID",
    r"component, formatting, style, styling, insert",
    r"This document is a model and instructions",
    r"\\section\{Ease of Use\}",
    r"Heading 5",
    r"\[to be filled\]|\[fill in\]|\?\?\?",
]
REGEX = re.compile("|".join(PATTERNS), re.IGNORECASE)


def content_lines(path: Path) -> list[tuple[int, str]]:
    """(line number, text) of non-comment lines; a trailing `% ...` comment is kept for scanning."""
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        out.append((i, line))
    return out


def has_body(path: Path) -> bool:
    """True if the file has at least one non-empty, non-comment line."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s and not s.startswith("%"):
            return True
    return False


def main() -> int:
    files = [ROOT / "report" / "report.tex", ROOT / "presentation" / "main.tex"]
    files += sorted((ROOT / "report" / "sections").glob("*.tex"))
    files += sorted((ROOT / "presentation" / "slides").glob("*.tex"))
    problems: list[str] = []

    for path in files:
        if not path.exists():
            problems.append(f"{path.relative_to(ROOT)}: file is missing")
            continue
        rel = path.relative_to(ROOT)
        for n, line in content_lines(path):
            if REGEX.search(line):
                problems.append(f"{rel}:{n}: {line.strip()[:100]}")
        if rel.parts[:2] == ("report", "sections") and not has_body(path):
            problems.append(f"{rel}: section is empty (comments only)")

    abstract = ROOT / "report" / "sections" / "abstract.tex"
    if abstract.exists():
        text = abstract.read_text(encoding="utf-8", errors="replace")
        if "github.com" not in text or "v1.0-final" not in text:
            problems.append("report/sections/abstract.tex: must end with the GitHub link and the tag v1.0-final")

    if problems:
        print(f"{len(problems)} problem(s) found:")
        print("\n".join(problems))
        return 1
    print("No template leftovers found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())