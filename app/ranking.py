"""Lightweight, deterministic reranking; optional local neural reranker."""
import os
import re
import unicodedata
from pathlib import Path
from functools import lru_cache

STOP = set('a an the is are of in on and or to for with what how does do explain describe me please using about from'.split())

def normalize(text):
    # NFC preserves medical superscripts and units; expand only common ligatures.
    text = unicodedata.normalize('NFC', text).translate(str.maketrans({'ﬀ':'ff','ﬁ':'fi','ﬂ':'fl','ﬃ':'ffi','ﬄ':'ffl','\u00ad':''}))
    # Preserve hard hyphens: a line-end hyphen can be medically meaningful.
    text = re.sub(r'-[ \t]*\r?\n[ \t]*', '-', text)
    return ' '.join(text.split())

def terms(text):
    return [w for w in re.findall(r'[^\W_]+',normalize(text).casefold()) if w not in STOP]

def rerank(query, candidates):
    """Candidates carry fused rank; boost exact term coverage and topic heading."""
    q = set(terms(query)); topic = terms(query)
    def score(n):
        words=set(terms(n['note'])); heading=set(terms(n['note'][:100])); overlap=len(q & words)/max(1,len(q))
        return n['rrf'] + .025*overlap + .012*(bool(topic) and topic[-1] in heading)
    return sorted(candidates,key=lambda n:(-score(n),n['chunk_id']))

@lru_cache(maxsize=1)
def neural_model(path):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(path, device='cpu', max_length=384, local_files_only=True, trust_remote_code=False)

def optional_neural(query, candidates):
    """Explicitly configured local checkpoint only; no automatic download."""
    path=os.getenv('MEDIVISION_RERANKER_PATH','').strip()
    if not path or not candidates:
        return candidates, False
    if not Path(path).is_dir():
        raise ValueError('Reranker path must be an existing local model directory.')
    scores=neural_model(path).predict([(query,n['note']) for n in candidates],batch_size=2,show_progress_bar=False)
    return [n for _,n in sorted(zip(scores,candidates),key=lambda pair:float(pair[0]),reverse=True)], True
