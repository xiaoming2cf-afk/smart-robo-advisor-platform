"""Inventory the teaching app at a Git commit and check a local code PDF.

Examples (run from the repository root):
    python scripts/check_teaching_source.py --ref HEAD
    python scripts/check_teaching_source.py --ref HEAD --json
    python scripts/check_teaching_source.py --ref HEAD --verify-pdf path/to/code.pdf

The inventory needs only Git and Python 3.12. PDF verification also needs pypdf.
Nothing is written to the repository and no web service or database is used.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Fix the assembly order, independent of directory listing and platform locale.
BACKEND = "__init__ app accounts database classroom trading engine grades cutover archive"
FRONTEND = (
    "api.ts simulation.ts format.ts MarketSky.tsx Portrait.tsx Auth.tsx Shared.tsx "
    "Account.tsx Student.tsx Trading.tsx Review.tsx Reports.tsx teacher/ui.tsx "
    "teacher/Confirm.tsx teacher/Classes.tsx teacher/Accounts.tsx teacher/Overview.tsx "
    "teacher/Reports.tsx Teacher.tsx Platform.tsx"
)
ORDER = (
    *("backend/education/" + f + ".py" for f in BACKEND.split()),
    "src/main.tsx",
    *("src/education/" + f for f in FRONTEND.split()),
)


@dataclass(frozen=True)
class Line:
    path: str
    number: int
    text: str

    @property
    def substantive(self) -> bool:
        # Conservative layout budget for the current sources, not a language parser.
        # Standalone comments and one-line Python docstrings still appear in the PDF.
        return not self.text.lstrip().startswith(("#", '"""', "//", "/*", "* ", "*/"))

    @property
    def location(self) -> str:
        return f"{self.path}:{self.number}"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def inventory(ref: str):
    commit = git("rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()
    paths = git("ls-tree", "-rz", "--name-only", commit, "--", "src/education",
                "src/main.tsx", "backend/education").decode().split("\0")
    files = {p for p in paths if p.endswith((".tsx", ".ts", ".py"))}
    if files != set(ORDER) or len(set(ORDER)) != len(ORDER):
        raise ValueError(f"Review the teaching source list: {sorted(files ^ set(ORDER))}")
    info, lines = [], []
    for path in ORDER:
        content = git("show", commit + ":" + path)
        raw = content.decode("utf-8-sig").splitlines()
        rows = [Line(path, i, s) for i, s in enumerate(raw, 1) if s.strip()]
        info.append(dict(path=path, physical=len(raw), nonempty=len(rows),
                         sha256=sha256(content).hexdigest()))
        lines.extend(rows)
    return commit, info, lines


def paginate(lines: list[Line]) -> list[list[Line]]:
    """Spread entire source over full pages before taking any extracts."""
    positions = [i for i, row in enumerate(lines) if row.substantive]
    count = max(1, len(positions) // 52)
    cuts = [0] + [positions[i * len(positions) // count] for i in range(1, count)] + [len(lines)]
    return [lines[i:j] for i, j in zip(cuts, cuts[1:])]


def selected(pages: list[list[Line]]) -> list[int]:
    return (list(range(len(pages))) if len(pages) <= 60
            else [*range(30), *range(len(pages) - 30, len(pages))])


def compact(s: str) -> str:
    return "".join(s.split())


def verify_pdf(path: Path, pages, indices):
    """Compare every page body in source order, ignoring typographic whitespace."""
    from pypdf import PdfReader

    pdf = PdfReader(path)
    if len(pdf.pages) != len(indices):
        raise ValueError(f"Expected {len(indices)} pages, found {len(pdf.pages)}")
    for n, (page, i) in enumerate(zip(pdf.pages, indices), 1):
        width, height = float(page.mediabox.width), float(page.mediabox.height)
        if abs(width - 595.28) > 1 or abs(height - 841.89) > 1:
            raise ValueError(f"Page {n} is not portrait A4")
        expected = compact("".join(row.text for row in pages[i]))
        # The local template emits five header lines and two footer lines.
        # Compare the complete body, so an extra or repeated row also fails.
        rows = page.extract_text().splitlines()
        if len(rows) < 8 or compact(rows[2]) != f"{n:02}/{len(indices):02}":
            raise ValueError(f"Wrong or missing page number on page {n}")
        if not expected or expected != compact("".join(rows[5:-2])):
            raise ValueError(f"Page {n} content differs, starting at {pages[i][0].location}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--verify-pdf", type=Path)
    args = parser.parse_args()
    commit, info, lines = inventory(args.ref)
    pages = paginate(lines)
    indices = selected(pages)
    if args.verify_pdf:
        verify_pdf(args.verify_pdf, pages, indices)
    totals = dict(files=len(info), physical=sum(f["physical"] for f in info),
                  nonempty=len(lines), full_pages=len(pages), selected_pages=len(indices))
    spans = [dict(page=n, full_page=i + 1, first=pages[i][0].location,
                  last=pages[i][-1].location, rows=len(pages[i])) for n, i in enumerate(indices, 1)]
    if args.json:
        print(json.dumps(dict(commit=commit, totals=totals, files=info, pages=spans), indent=2))
    else:
        print(commit)
        print("".join(f"{f['physical']:5} {f['nonempty']:5}  {f['path']}\n" for f in info),
              end="")
        print(totals)
        if args.verify_pdf:
            print("Verified PDF page count, page sizes and ordered content.")


if __name__ == "__main__":
    main()
