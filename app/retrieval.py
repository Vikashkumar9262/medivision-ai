import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data' / 'knowledge.json'

def tokens(text):
    return set(re.findall(r'[a-z0-9]+|[\u0900-\u097f]+', text.lower()))

def retrieve(query, limit=3):
    q = tokens(query)
    notes = json.loads(DATA.read_text(encoding='utf-8'))
    ranked = sorted(((len(q & tokens(n['keywords'])), n) for n in notes), key=lambda x:x[0], reverse=True)
    return [n for score,n in ranked if score > 0][:limit]
