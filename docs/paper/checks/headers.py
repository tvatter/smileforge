"""Do numbers.tex and all files of tables/ come from one run?

make_numbers.py starts each of them with the same line: a hash of the results
that it read, and the commit of the evaluation code. A file with another line,
or without one, was typed, or left from an earlier run. This script needs
neither the results nor the evaluation code.
"""

from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
START = "% Results "

files = [PAPER / "numbers.tex", *sorted((PAPER / "tables").glob("*.tex"))]
heads = {}
for path in files:
  with path.open() as f:
    heads.setdefault(f.readline().strip(), []).append(path.name)
wrong = [
  f"no header: {', '.join(names)}"
  for head, names in heads.items()
  if not head.startswith(START)
]
if len(heads) > 1:
  wrong += [f"{len(names)} of {len(files)}: {h}" for h, names in heads.items()]
if any("-dirty" in head for head in heads):
  wrong.append("the evaluation code had changes that were not committed")
if len(files) < 2:
  wrong.append("no tables")
if wrong:
  raise SystemExit("\n  ".join(["FAILED: numbers of several runs", *wrong]))
print(f"{len(files)} files with one header: {next(iter(heads))}")
