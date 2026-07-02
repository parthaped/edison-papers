"""One-time cleanup: strip embedded HTML from cached PaddleOCR-VL outputs."""
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OCR_DIR = BASE / 'outputs' / 'ocr' / 'paddleocr-vl'

fixed = 0
for f in sorted(OCR_DIR.glob('*.json')):
    d = json.loads(f.read_text(encoding='utf-8'))
    pred = d.get('prediction', '')
    if '<' in pred and '>' in pred:
        cleaned = re.sub(r'<[^>]+>', '', pred)
        cleaned = re.sub(r'  +', ' ', cleaned).strip()
        if cleaned != pred:
            print(f'{f.stem}: {len(pred)} -> {len(cleaned)} chars (removed HTML)')
            d['prediction'] = cleaned
            f.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding='utf-8')
            fixed += 1

print(f'\nFixed {fixed} files')
