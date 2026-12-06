"""Build a local code ZIP and PDF copy; does not upload or change Git history."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'submission')
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error('output directory exists; choose a new directory')
    pdf = ROOT / 'docs/report/final_report.pdf'
    reader = PdfReader(pdf)
    references = next((i for i, page in enumerate(reader.pages)
                       if re.search(r'(?m)^REFERENCES\s*$', page.extract_text())), None)
    if references is None or references > 6:
        parser.error('report has no clear references boundary or exceeds six main pages')
    names = subprocess.check_output(['git', 'ls-files', '-c', '-o', '--exclude-standard', '-z'], cwd=ROOT)
    files = sorted({name.decode() for name in names.split(b'\0') if name})
    manifest = {'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'includes_uncommitted_work': bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
                'report': {'main_pages': references, 'total_pages': len(reader.pages),
                           'format': 'acmart sigconf,nonacm, following recovered milestone',
                           'original_course_template_confirmed': False},
                'pending_external_actions': ['Team review of content and contributions',
                                            'Confirm original course template when available',
                                            'Confirm staff access and upload PDF/code to Canvas',
                                            'Save submission receipts',
                                            'Each member submits individual team dynamics form'],
                'files': {}}
    for name in files:
        p = ROOT / name
        if p.is_file() and not p.is_relative_to(args.output_dir.resolve()):
            size = p.stat().st_size
            if size > 100_000_000:
                parser.error(f'{name} exceeds 100 MB; supply download/generation instructions instead')
            manifest['files'][name] = {'bytes': size, 'sha256': digest(p)}
    args.output_dir.mkdir(parents=True)
    archive = args.output_dir / 'adaptive-hybrid-rag-code.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in manifest['files']:
            z.write(ROOT / name, arcname=f'adaptive-hybrid-rag/{name}')
    with zipfile.ZipFile(archive) as z:
        corrupt = z.testzip()
        if corrupt:
            raise ValueError(f'ZIP integrity failure: {corrupt}')
    output_pdf = args.output_dir / 'final_report.pdf'
    shutil.copyfile(pdf, output_pdf)
    manifest['deliverables'] = {p.name: {'bytes': p.stat().st_size, 'sha256': digest(p)}
                                for p in (archive, output_pdf)}
    (args.output_dir / 'submission-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Prepared {len(manifest["files"])} files in {archive} ({archive.stat().st_size / 1_000_000:.1f} MB).')
    print(f'PDF: {references} main pages, {len(reader.pages)} total pages. No upload performed.')


if __name__ == '__main__':
    main()
