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
from . import semantic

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
    text = ' '.join(text.split())
    if len(text) > 500000:
        raise ValueError('Page text exceeds processing limit.')
    return [text[i:i+800] for i in range(0,len(text),650) if text[i:i+800].strip()]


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


def search(query, limit=4):
    """Fuse ranks from normalized cosine and FTS5 BM25, completed docs only.
    Stream vector blocks to avoid holding the whole index in RAM. FAISS when present.
    """
    try:
        import faiss
    except ImportError:
        faiss = None
    q = semantic.embed(['search_query: '+query])
    if q.shape != (1,DIM):
        raise ValueError('Unexpected query embedding dimension.')
    top = []
    with closing(connect()) as con:
        con.execute('BEGIN')
        cursor = con.execute('SELECT c.id,c.vector FROM chunks c JOIN docs d ON d.id=c.doc WHERE d.next_page=d.pages')
        while True:
            rows = cursor.fetchmany(512)
            if not rows:
                break
            arr = np.ascontiguousarray(np.vstack([np.frombuffer(r['vector'],dtype='<f4') for r in rows]),dtype=np.float32)
            if faiss is not None:
                index = faiss.IndexFlatIP(DIM)
                index.add(arr)
                scores, ids = index.search(q,min(15,len(rows)))
                hits = [(float(s),rows[int(i)]['id']) for s,i in zip(scores[0],ids[0]) if i>=0]
            else:
                scores = arr @ q[0]
                hits = [(float(scores[i]),rows[int(i)]['id']) for i in np.argsort(-scores)[:15]]
            top = sorted(top+hits,reverse=True)[:15]
        if not top:
            return [], 'library empty'
        ranks = {i:1/(60+r) for r,(_,i) in enumerate(top,1)}
        words = list(dict.fromkeys(re.findall(r'[^\W_]+',query.casefold())))[:32]
        if words:
            expr = ' OR '.join('"'+w+'"' for w in words)
            lexical = con.execute('''SELECT terms.rowid FROM terms JOIN chunks c ON c.id=terms.rowid
                JOIN docs d ON d.id=c.doc WHERE terms MATCH ? AND d.next_page=d.pages ORDER BY bm25(terms) LIMIT 15''',(expr,))
            for r,row in enumerate(lexical,1):
                i=row[0]; ranks[i]=ranks.get(i,0)+1/(60+r)
        notes=[]
        for i in sorted(ranks,key=ranks.get,reverse=True)[:limit]:
            row=con.execute('SELECT c.*,d.title FROM chunks c JOIN docs d ON d.id=c.doc WHERE c.id=?',(i,)).fetchone()
            notes.append({'id':f'library-{i}','title':f"{row['title']}, page {row['page']}",'url':None,'note':row['text']})
    return notes, 'library hybrid BM25 + '+('FAISS' if faiss is not None else 'NumPy')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    add=sub.add_parser('ingest');add.add_argument('path');add.add_argument('--no-ocr',action='store_true')
    sub.add_parser('list')
    rem=sub.add_parser('delete');rem.add_argument('id')
    find=sub.add_parser('search');find.add_argument('query')
    args=p.parse_args()
    if args.command=='ingest': print('Document ID:',ingest(args.path,allow_ocr=not args.no_ocr))
    elif args.command=='list':
        for d in list_docs(): print(d)
    elif args.command=='delete': print('Deleted' if delete(args.id) else 'Not found')
    else:
        notes,method=search(args.query); print(method)
        for n in notes: print(n['title'],n['note'])

if __name__=='__main__': main()
