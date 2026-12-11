"""Ephemeral PDF text extraction and local vector retrieval. No file persistence."""
from io import BytesIO
import re
import json
import httpx
from .retrieval import DATA

MAX_PDF=10*1024*1024
MAX_PAGES=50
MAX_CHUNKS=150


def pdf_notes(raw):
    from pypdf import PdfReader
    if not raw or len(raw)>MAX_PDF or not raw.startswith(b'%PDF-'):
        raise ValueError('Choose a valid PDF under 10 MB.')
    try:
        reader=PdfReader(BytesIO(raw))
        if reader.is_encrypted or len(reader.pages)>MAX_PAGES:
            raise ValueError('Use an unencrypted PDF of at most 50 pages.')
        notes=[]
        for page_no,page in enumerate(reader.pages,1):
            text=' '.join((page.extract_text() or '').split())
            for offset in range(0,len(text),900):
                if len(notes)>=MAX_CHUNKS:
                    raise ValueError('PDF exceeds 150 text chunks. Upload a shorter excerpt.')
                notes.append({'id':f'pdf-{page_no}-{offset}','title':f'Uploaded PDF, page {page_no}','url':None,'keywords':'','note':text[offset:offset+1050]})
        if not notes:
            raise ValueError('No extractable text. Scanned PDFs require OCR (not included).')
        return notes
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('Unable to extract PDF text.') from exc


def embed(texts):
    import numpy as np
    vectors=[]
    with httpx.Client(timeout=120,trust_env=False) as client:
        for start in range(0,len(texts),16):
            r=client.post('http://127.0.0.1:11434/api/embed',json={'model':'nomic-embed-text:latest','input':texts[start:start+16],'keep_alive':'30s'})
            r.raise_for_status()
            vectors.extend(r.json()['embeddings'])
    a=np.asarray(vectors,dtype=np.float32)
    if a.ndim!=2 or len(a)!=len(texts) or not np.isfinite(a).all():
        raise ValueError('Invalid embeddings')
    norm=np.linalg.norm(a,axis=1,keepdims=True)
    if (norm==0).any():
        raise ValueError('Zero embedding')
    return np.ascontiguousarray(a/norm)


def retrieve_semantic(query, uploaded=(), limit=3):
    import numpy as np
    notes=list(uploaded) or json.loads(DATA.read_text(encoding='utf-8'))
    arr=embed(['search_query: '+query]+['search_document: '+n['title']+' '+n['note'] for n in notes])
    query_vec, docs=arr[:1],arr[1:]
    k=min(limit,len(notes))
    try:
        import faiss
    except ImportError:
        ids=np.argsort(-(docs@query_vec[0]))[:k]
        method='numpy cosine'
    else:
        index=faiss.IndexFlatIP(docs.shape[1]);index.add(docs)
        _, ids=index.search(query_vec,k);ids=ids[0]
        method='FAISS cosine'
    return [notes[int(i)] for i in ids if i>=0],method
