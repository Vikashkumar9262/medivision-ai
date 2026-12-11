"""Local public/synthetic PDF library. SQLite is canonical; FAISS is rebuilt on query.
Run ingestion in a separate terminal with the web server idle on low-memory PCs.
"""
import argparse
import hashlib
import os
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
load_dotenv()
from . import semantic, ranking

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'data' / 'library' / 'library.sqlite3'
MAX_BYTES = 250 * 1024 * 1024
MAX_PAGES = 2000
MAX_CHUNKS = 100000
DIM = 768


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    con.execute('PRAGMA journal_mode=WAL')
    con.executescript('''
    CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, title TEXT NOT NULL,
      pages INTEGER NOT NULL, next_page INTEGER NOT NULL DEFAULT 0,
      empty_pages INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, doc TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
      page INTEGER NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL);
    CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc);
    CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(text, content='chunks', content_rowid='id');
    CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
      INSERT INTO terms(rowid,text) VALUES(new.id,new.text); END;
    CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
      INSERT INTO terms(terms,rowid,text) VALUES('delete',old.id,old.text); END;
    ''')
    return con


def digest(path):
    if path.stat().st_size > MAX_BYTES:
        raise ValueError('PDF exceeds 250 MB.')
    h = hashlib.sha256()
    with path.open('rb') as f:
        if f.read(5) != b'%PDF-':
            raise ValueError('Not a PDF.')
        f.seek(0)
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def chunk(text):
    text = ranking.normalize(text)
    if len(text) > 500000:
        raise ValueError('Page text exceeds processing limit.')
    parts=[]; start=0
    while start<len(text):
        end=min(start+800,len(text))
        if end<len(text):
            # Prefer a sentence boundary, then a word boundary, near the cap.
            segment=text[start+600:end]
            boundaries=list(re.finditer(r'[.!?]\s',segment))
            if boundaries: end=start+600+boundaries[-1].end()
            else:
                space=segment.rfind(' ')
                if space>=0: end=start+600+space+1
        parts.append(text[start:end])
        if end==len(text): break
        start=end-150
    return parts


def ocr_page(pdf, i):
    import pytesseract
    executable = os.getenv('TESSERACT_CMD') or shutil.which('tesseract')
    if not executable and Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe').is_file():
        executable = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    if not executable:
        raise RuntimeError('Tesseract not found. Set TESSERACT_CMD.')
    pytesseract.pytesseract.tesseract_cmd = executable
    page = pdf[i]
    try:
        w,h = page.get_size()
        scale = min(200/72, (12_000_000/max(w*h,1))**0.5)
        bitmap = page.render(scale=scale)
        try:
            img = bitmap.to_pil().convert('RGB')
            try:
                return pytesseract.image_to_string(img,lang=os.getenv('OCR_LANG','eng'),timeout=120)
            finally:
                img.close()
        finally:
            bitmap.close()
    finally:
        page.close()


def ingest(path, *, allow_ocr=True, progress=print):
    from pypdf import PdfReader
    import pypdfium2
    path = Path(path)
    doc_id = digest(path)
    with path.open('rb') as f, closing(connect()) as con:
        reader = PdfReader(f)
        if reader.is_encrypted or not 1 <= len(reader.pages) <= MAX_PAGES:
            raise ValueError('Use an unencrypted PDF of 1–2000 pages.')
        pages = len(reader.pages)
        with con:
            con.execute('INSERT OR IGNORE INTO docs(id,title,pages) VALUES(?,?,?)',(doc_id,path.name,pages))
        row = con.execute('SELECT * FROM docs WHERE id=?',(doc_id,)).fetchone()
        start = row['next_page']
        if start == pages:
            progress('Already indexed: '+doc_id)
            return doc_id
        pdf = None
        try:
            for i in range(start,pages):
                text = reader.pages[i].extract_text() or ''
                if len(text.strip()) < 30 and allow_ocr:
                    if pdf is None:
                        pdf = pypdfium2.PdfDocument(str(path))
                    text = ocr_page(pdf,i) or text
                parts = chunk(text)
                # Embed outside write transaction; a complete page commits atomically.
                records = []
                for j in range(0,len(parts),8):
                    batch = parts[j:j+8]
                    arr = semantic.embed(['search_document: '+s for s in batch])
                    if arr.shape != (len(batch),DIM):
                        raise ValueError('Unexpected embedding dimension.')
                    records.extend((doc_id,i+1,s,v.astype('<f4').tobytes()) for s,v in zip(batch,arr))
                with con:
                    con.execute('BEGIN IMMEDIATE')
                    current = con.execute('SELECT next_page FROM docs WHERE id=?',(doc_id,)).fetchone()
                    if current is None or current[0] != i:
                        raise RuntimeError('Library changed during ingestion; restart command.')
                    count = con.execute('SELECT count(*) FROM chunks').fetchone()[0]
                    if count+len(records)>MAX_CHUNKS:
                        raise ValueError('Library chunk limit reached; delete unused documents.')
                    con.executemany('INSERT INTO chunks(doc,page,text,vector) VALUES(?,?,?,?)',records)
                    con.execute('UPDATE docs SET next_page=?, empty_pages=empty_pages+? WHERE id=?',(i+1,int(not parts),doc_id))
                progress(f'{i+1}/{pages} pages | {len(parts)} chunks | {path.name}')
        finally:
            if pdf is not None:
                pdf.close()
    return doc_id


def list_docs():
    with closing(connect()) as con:
        return [dict(x) for x in con.execute('SELECT id,title,pages,next_page,empty_pages FROM docs ORDER BY title')]


def delete(doc_id):
    with closing(connect()) as con, con:
        return bool(con.execute('DELETE FROM docs WHERE id=?',(doc_id,)).rowcount)


def search(query, limit=4, doc_id=None):
    """Fuse ranks from normalized cosine and FTS5 BM25, completed docs only.
    Stream vector blocks to avoid holding the whole index in RAM. FAISS when present.
    """
    try:
        import faiss
    except ImportError:
        faiss = None
    if not 1 <= limit <= 20:
        raise ValueError('limit must be 1–20')
    query = ranking.normalize(query)
    q = semantic.embed(['search_query: '+query])
    if q.shape != (1,DIM):
        raise ValueError('Unexpected query embedding dimension.')
    top = []
    with closing(connect()) as con:
        con.execute('BEGIN')
        scope = ' AND d.id=?' if doc_id else ''
        params = (doc_id,) if doc_id else ()
        cursor = con.execute('SELECT c.id,c.vector FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.next_page=d.pages'+scope, params)
        while True:
            rows = cursor.fetchmany(512)
            if not rows:
                break
            arr = np.ascontiguousarray(np.vstack([np.frombuffer(r['vector'],dtype='<f4') for r in rows]),dtype=np.float32)
            if faiss is not None:
                index = faiss.IndexFlatIP(DIM)
                index.add(arr)
                scores, ids = index.search(q,min(24,len(rows)))
                hits = [(float(s),rows[int(i)]['id']) for s,i in zip(scores[0],ids[0]) if i>=0]
            else:
                scores = arr @ q[0]
                hits = [(float(scores[i]),rows[int(i)]['id']) for i in np.argsort(-scores)[:24]]
            top = sorted(top+hits,reverse=True)[:24]
        if not top:
            return [], 'library empty'
        ranks = {i:1/(60+r) for r,(_,i) in enumerate(top,1)}
        words = list(dict.fromkeys(ranking.terms(query)))[:32]
        if words:
            expr = ' OR '.join('"'+w+'"' for w in words)
            lexical = con.execute('''SELECT terms.rowid FROM terms JOIN chunks c ON c.id=terms.rowid
                JOIN docs d ON d.id=c.doc WHERE terms MATCH ? AND d.next_page=d.pages'''+scope+' ORDER BY bm25(terms) LIMIT 24',(expr,*params))
            for r,row in enumerate(lexical,1):
                i=row[0]; ranks[i]=ranks.get(i,0)+1/(60+r)
        candidates=[]
        for i in sorted(ranks,key=ranks.get,reverse=True):
            row=con.execute('SELECT c.*,d.title FROM chunks c JOIN docs d ON d.id=c.doc WHERE c.id=?',(i,)).fetchone()
            candidates.append({'id':f'library-{i}','chunk_id':i,'doc_id':row['doc'],'page':row['page'],
                'title':f"{row['title']}, page {row['page']}",'url':None,'note':ranking.normalize(row['text']),'rrf':ranks[i]})
        candidates=ranking.rerank(query,candidates)
        candidates, neural=ranking.optional_neural(query,candidates[:24])
        notes=[]; seen=set()
        for n in candidates:
            key=(n['doc_id'],n['page'])
            if key in seen: continue
            seen.add(key)
            # Neighboring chunks on the same page, never another document/page.
            neighbors=con.execute('SELECT id,text FROM chunks WHERE doc=? AND page=? ORDER BY id',(n['doc_id'],n['page'])).fetchall()
            ix=next(j for j,r in enumerate(neighbors) if r['id']==n['chunk_id'])
            n['note']='\n'.join(ranking.normalize(r['text']) for r in neighbors[max(0,ix-1):ix+2])[:1800]
            notes.append(n)
            if len(notes)>=limit: break
    return notes, 'library hybrid BM25 + '+('FAISS' if faiss is not None else 'NumPy')+' + '+('neural rerank' if neural else 'lexical rerank')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    add=sub.add_parser('ingest');add.add_argument('path');add.add_argument('--no-ocr',action='store_true')
    sub.add_parser('list')
    rem=sub.add_parser('delete');rem.add_argument('id')
    find=sub.add_parser('search');find.add_argument('query');find.add_argument('--doc-id');find.add_argument('--limit',type=int,default=4)
    args=p.parse_args()
    if args.command=='ingest': print('Document ID:',ingest(args.path,allow_ocr=not args.no_ocr))
    elif args.command=='list':
        for d in list_docs(): print(d)
    elif args.command=='delete': print('Deleted' if delete(args.id) else 'Not found')
    else:
        notes,method=search(args.query,args.limit,args.doc_id); print(method)
        for n in notes: print(n['title'],n['note'])

if __name__=='__main__': main()
