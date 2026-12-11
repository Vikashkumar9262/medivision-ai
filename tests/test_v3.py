from contextlib import closing
import numpy as np
import pytest
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from fastapi.testclient import TestClient
from app import library, semantic, router
from app.main import app

@pytest.fixture
def store(tmp_path,monkeypatch):
    monkeypatch.setattr(library,'DB',tmp_path/'library.sqlite3')
    def embed(texts):
        arr=np.zeros((len(texts),768),dtype=np.float32)
        for i,t in enumerate(texts): arr[i,0 if 'tuberculosis' in t.lower() else 1]=1
        return arr
    monkeypatch.setattr(semantic,'embed',embed)
    return tmp_path


def test_resume_and_duplicates(store,monkeypatch):
    path=store/'sample.pdf'
    w=PdfWriter();w.add_blank_page(100,100);w.add_blank_page(100,100);w.write(path)
    calls=[]
    def ocr(pdf,i):
        calls.append(i)
        if i==1: raise RuntimeError('interrupted')
        return 'Tuberculosis educational sample page one.'
    monkeypatch.setattr(library,'ocr_page',ocr)
    with pytest.raises(RuntimeError): library.ingest(path)
    assert library.list_docs()[0]['next_page']==1
    assert library.search('tuberculosis')[0]==[]
    monkeypatch.setattr(library,'ocr_page',lambda pdf,i:'Asthma educational sample page two.')
    doc=library.ingest(path)
    assert library.list_docs()[0]['next_page']==2
    assert library.ingest(path)==doc
    with closing(library.connect()) as con:
        assert con.execute('select count(*) from chunks').fetchone()[0]==2
    notes,method=library.search('tuberculosis')
    assert 'page 1' in notes[0]['title'] and 'BM25' in method
    assert library.delete(doc)
    assert library.list_docs()==[] and library.search('tuberculosis')[0]==[]


def test_local_library_chat(monkeypatch):
    monkeypatch.setattr(library,'search',lambda q:([{'id':'a','title':'sample.pdf, page 1','url':None,'note':'Sample'}],'hybrid'))
    monkeypatch.setattr(router,'generate',lambda *a:'Mock answer')
    res=TestClient(app).post('/api/chat',data={'message':'explain','rag':'library'})
    assert res.status_code==200 and res.json()['sources'][0]['title']=='sample.pdf, page 1'


def test_library_cloud_rejected(monkeypatch):
    monkeypatch.setenv('MOONSHOT_API_KEY','test-secret')
    r=TestClient(app).post('/api/chat',data={'message':'hello','rag':'library','model':'kimi','cloud_consent':'true'})
    assert r.status_code==422


def test_library_empty(monkeypatch):
    monkeypatch.setattr(library,'search',lambda q:([],'library empty'))
    assert TestClient(app).post('/api/chat',data={'message':'hello','rag':'library'}).status_code==422


def test_invalid_pdf(store):
    path=store/'bad.pdf';path.write_bytes(b'not pdf')
    with pytest.raises(ValueError): library.ingest(path)


def test_chunk_overlap():
    text=''.join(str(i%10) for i in range(1500))
    parts=library.chunk(text)
    assert parts[0][-150:]==parts[1][:150]


def test_ocr_real_if_available(store):
    import shutil
    if not shutil.which('tesseract'): pytest.skip('Tesseract not on PATH')
    import pypdfium2
    from PIL import ImageFont
    img=Image.new('RGB',(1000,400),'white')
    try: font=ImageFont.truetype('DejaVuSans.ttf',40)
    except OSError: font=ImageFont.truetype(r'C:\Windows\Fonts\arial.ttf',40)
    ImageDraw.Draw(img).text((30,50),'Tuberculosis educational sample',font=font,fill='black')
    path=store/'scan.pdf';img.save(path,'PDF')
    pdf=pypdfium2.PdfDocument(str(path))
    try: assert 'Tuberculosis' in library.ocr_page(pdf,0)
    finally: pdf.close()
