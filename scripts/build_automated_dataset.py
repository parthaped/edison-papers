"""
Automated Edison Dataset Builder

Parses Volume 9 PDF, fetches IIIF manifests + images from edisondigital.rutgers.edu,
and generates clean dataset JSONs. All output goes to automated/.

Usage:
  python build_automated_dataset.py              # process all documents
  python build_automated_dataset.py --limit 10   # process first 10 only
"""

import fitz
import json
import re
import sys
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError, URLError

BASE = Path(__file__).parent
PDF_PATH = BASE / 'Volume 9_project_muse_84205-full.pdf'
AUTO = BASE / 'automated'

IIIF_BASE = 'https://edisondigital.rutgers.edu/iiif/2'
FETCHABLE_PREFIXES = {'D', 'LB', 'PT', 'X', 'PM', 'SC'}
RATE_LIMIT = 1.0

LIGATURES = {'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl'}

BOOK_TYPES = [
    'ADfS', 'ADf', 'ADS', 'ALS', 'TLS',
    'AD', 'AL', 'DS', 'LS', 'PD', 'PL', 'TD', 'TL',
    'Df', 'D', 'L', 'M', 'X',
]
BOOK_TYPE_PAT = '|'.join(re.escape(t) for t in BOOK_TYPES)
TAED_RE = re.compile(r'^(' + BOOK_TYPE_PAT + r')\b.*?\(TAED\s+([A-Z0-9]+)\)', re.MULTILINE)
MONTHS = r'(?:January|February|March|April|May|June|July|August|September|October|November|December)'

BOOK_TYPE_MAP = {
    'ADfS': 'Autograph Draft Signed', 'ADf': 'Autograph Draft',
    'ADS': 'Autograph Document Signed', 'ALS': 'Autograph Letter Signed',
    'TLS': 'Typed Letter Signed', 'AD': 'Autograph Document',
    'AL': 'Autograph Letter', 'DS': 'Document Signed',
    'LS': 'Letter Signed', 'PD': 'Printed Document',
    'PL': 'Printed Letter', 'TD': 'Typed Document',
    'TL': 'Typed Letter', 'Df': 'Draft',
    'D': 'Document', 'L': 'Letter', 'M': 'Model',
    'X': 'Experimental Note',
    'PT': 'Patent series', 'SC': 'Scrapbook/Clippings', 'PM': 'Published Materials',
}


# ── Step 1: Parse PDF ──────────────────────────────────────────────────────────

def parse_pdf():
    print('Step 1: Parsing Volume 9 PDF...')
    doc = fitz.open(str(PDF_PATH))
    full_text = ''
    for i in range(56, min(1056, doc.page_count)):
        text = doc[i].get_text()
        for lig, rep in LIGATURES.items():
            text = text.replace(lig, rep)
        text = re.sub(r'\n\s*' + MONTHS + r'[–—\-][A-Za-z]+\s+\d{4}\s*\n', '\n', text)
        text = re.sub(r'\n\s*\d{1,4}\s*\n', '\n', text)
        full_text += text + '\n'
    doc.close()

    parts = re.split(r'[–—](\d{4})[–—]', full_text)
    documents = []
    for idx in range(1, len(parts) - 1, 2):
        doc_num, segment = parts[idx], parts[idx + 1]
        m = TAED_RE.search(segment)
        if not m:
            continue
        raw = segment[:m.start()].strip()
        post = segment[m.start():]

        fn_nums = {int(x.group(1)) for x in re.finditer(r'(?:^|\n)\s*(\d+)\.\s+[A-Z]', post)}
        markers = {x.group(1) for x in re.finditer(r'(?:^|[.\s])\s*([a-e])(?=["“”A-Z])', post)}

        cleaned = _clean_transcription(raw, fn_nums, markers)
        documents.append({
            'doc_num': doc_num, 'taed_code': m.group(2),
            'book_type_abbr': m.group(1), 'transcription': cleaned,
        })

    print(f'  Parsed {len(documents)} documents')
    return documents


def _clean_transcription(raw, fn_nums, markers):
    lines = []
    for line in raw.split('\n'):
        s = line.strip()
        if re.match(r'^(To |From )[A-Z][a-z]', s) and len(s.split()) <= 6:
            continue
        if re.match(r'^' + MONTHS, s) and len(s.split()) <= 4:
            continue
        if re.match(r'^\d{1,4}$', s):
            continue
        lines.append(line)
    text = '\n'.join(lines)

    for n in sorted(fn_nums, reverse=True):
        text = re.sub(r'(?<=[a-zA-Z.,;:!?\x27\x22\]\)>–—.])' + re.escape(str(n))
                       + r'(?=[\s\n.,;:!?]|$|[A-Z<\x22\x27])', '', text)
    for mk in sorted(markers):
        text = re.sub(r'(?<=[.,;:!?\]\)>–—])' + re.escape(mk) + r'(?=\s|$)', '', text)

    return re.sub(r'\s+', ' ', text).strip()


# ── Step 2: Fetch manifests + images, save transcripts ─────────────────────────

def _fetch(url):
    time.sleep(RATE_LIMIT)
    req = Request(url, headers={'User-Agent': 'Edison-Dataset-Builder/1.0'})
    try:
        with urlopen(req, timeout=30) as resp:
            return resp.read()
    except (HTTPError, URLError):
        return None


def fetch_all(documents, limit=None):
    manifest_dir = AUTO / 'raw_manifest'
    images_dir = AUTO / 'images'
    transcript_dir = AUTO / 'transcripts'
    for d in [manifest_dir, images_dir, transcript_dir, AUTO / 'dataset']:
        d.mkdir(parents=True, exist_ok=True)

    fetchable = [d for d in documents
                 if re.match(r'^([A-Z]+)', d['taed_code']).group(1) in FETCHABLE_PREFIXES]
    if limit:
        fetchable = fetchable[:limit]

    print(f'\nStep 2: Fetching {len(fetchable)} documents from edisondigital.rutgers.edu...')
    stats = {'manifests': 0, 'images': 0, 'not_found': 0}

    for i, doc in enumerate(fetchable):
        taed = doc['taed_code']
        print(f'  [{i+1}/{len(fetchable)}] {taed}', end=' ')

        data = _fetch(f'{IIIF_BASE}/{taed}/manifest')
        if not data:
            print('- not found')
            stats['not_found'] += 1
            continue

        manifest = json.loads(data)
        ids = [Path(c['images'][0]['resource']['@id']).stem
               for c in manifest['sequences'][0]['canvases']]
        print(f'- {len(ids)} page(s)')

        name = f'{ids[0]}.json' if len(ids) == 1 else f'{ids[0]}-{ids[-1]}.json'
        (manifest_dir / name).write_text(json.dumps(manifest, indent=4, ensure_ascii=False), encoding='utf-8')
        stats['manifests'] += 1

        for canvas in manifest['sequences'][0]['canvases']:
            url = canvas['images'][0]['resource']['@id']
            stem = Path(url).stem
            img_path = images_dir / f'{stem}.jpg'
            if not img_path.exists():
                img_data = _fetch(url)
                if img_data:
                    img_path.write_bytes(img_data)
                    stats['images'] += 1

        tx_name = name.replace('.json', '.txt')
        (transcript_dir / tx_name).write_text(doc['transcription'], encoding='utf-8')

    print(f'  Done: {stats["manifests"]} manifests, {stats["images"]} images, {stats["not_found"]} not found')


# ── Step 3: Generate dataset JSONs ─────────────────────────────────────────────

def _get_meta(metadata, label):
    for item in metadata:
        if item.get('label') == label:
            return item.get('value')
    return None


def _get_book_type(image_url):
    doc_id = image_url.split('/original/')[1].split('/')[0]
    prefix = re.match(r'^([A-Za-z]+)', doc_id)
    if not prefix:
        return None
    prefix = prefix.group(1)
    for length in range(min(4, len(prefix)), 0, -1):
        if prefix[:length] in BOOK_TYPE_MAP:
            return BOOK_TYPE_MAP[prefix[:length]]
    return None


def build_dataset():
    manifest_dir = AUTO / 'raw_manifest'
    images_dir = AUTO / 'images'
    transcript_dir = AUTO / 'transcripts'
    dataset_dir = AUTO / 'dataset'
    dataset_dir.mkdir(exist_ok=True)

    print(f'\nStep 3: Generating dataset JSONs...')
    count = 0

    for mf_path in sorted(manifest_dir.glob('*.json')):
        manifest = json.loads(mf_path.read_text(encoding='utf-8'))
        meta = manifest.get('metadata', [])
        canvases = manifest['sequences'][0]['canvases']

        # Find transcript
        tx_path = transcript_dir / f'{mf_path.stem}.txt'
        if not tx_path.exists():
            first_id = mf_path.stem.split('-')[0]
            for f in transcript_dir.glob('*.txt'):
                if f.stem.startswith(first_id):
                    tx_path = f
                    break
        transcription = tx_path.read_text(encoding='utf-8').strip() if tx_path.exists() else ''

        doc_type = _get_meta(meta, 'Type') or 'Unknown'
        subject = _get_meta(meta, 'Subject')

        metadata_out = {
            'doc_id': _get_meta(meta, 'Document ID'),
            'date': _get_meta(meta, 'Date'),
            'timestamp': _get_meta(meta, 'Timestamp'),
            'author': _get_meta(meta, 'Author'),
            'recipient': _get_meta(meta, 'Recipient'),
            'mentioned': _get_meta(meta, 'Mentioned'),
            'subject': subject if isinstance(subject, list) else ([subject] if subject else []),
            'folder_id': _get_meta(meta, 'Folder ID'),
            'microfilm_id': _get_meta(meta, 'Microfilm ID'),
            'source': _get_meta(meta, 'Publisher') or 'Thomas A. Edison Papers, Rutgers University',
            'rights': _get_meta(meta, 'Rights'),
            'license': _get_meta(meta, 'License'),
        }

        for page_num, canvas in enumerate(canvases, start=1):
            image_id = Path(canvas['images'][0]['resource']['@id']).stem
            if not (images_dir / f'{image_id}.jpg').exists():
                continue

            resource = canvas['images'][0]['resource']
            entry = {
                'id': image_id,
                'page': page_num,
                'doc_type': doc_type,
                'book_type': _get_book_type(resource['@id']),
                'image_path': f'images/{image_id}.jpg',
                'image_url': resource['@id'],
                'width': resource['width'],
                'height': resource['height'],
                'transcription': transcription,
                'metadata': metadata_out,
                'split': 'test',
            }
            out_path = dataset_dir / f'{image_id}.json'
            out_path.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding='utf-8')
            count += 1

    print(f'  Generated {count} dataset JSONs in automated/dataset/')


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    limit = None
    if '--limit' in sys.argv:
        limit = int(sys.argv[sys.argv.index('--limit') + 1])

    documents = parse_pdf()
    fetch_all(documents, limit=limit)
    build_dataset()
