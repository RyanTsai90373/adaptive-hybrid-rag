#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tectonic --untrusted --keep-logs final_report.tex
python3 - <<'PY'
from pathlib import Path
import re
from pypdf import PdfReader

path = Path('final_report.pdf')
reader = PdfReader(path)
reference_pages = [i + 1 for i, p in enumerate(reader.pages)
                   if re.search(r'(?m)^REFERENCES\s*$', p.extract_text())]
if not reference_pages:
    raise SystemExit('Cannot identify references boundary; inspect PDF manually.')
main_pages = reference_pages[0] - 1
print(f'PDF pages: {len(reader.pages)}; main text pages: {main_pages}')
if main_pages > 6:
    raise SystemExit('Main text exceeds the six-page course limit.')
PY
