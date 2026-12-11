from contextlib import closing
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app import library,semantic,ranking,router,evaluate
from app.main import app

@pytest.fixture
def corpus(tmp_path,monkeypatch):
    monkeypatch.setattr(library,'DB',tmp_path/'db.sqlite3')
    monkeypatch.delenv('MEDIVISION_RERANKER_PATH',raising=False)
    v=np.zeros(768,dtype='<f4');v[0]=1
    monkeypatch.setattr(semantic,'embed',lambda texts:np.tile(v,(len(texts),1)))
    a,b,c='a'*64,'b'*64,'c'*64
    with closing(library.connect()) as con,con:
        con.executemany('INSERT INTO docs(id,title,pages,next_page) VALUES(?,?,?,?)',[(a,'A.pdf',2,2),(b,'B.pdf',1,1),(c,'C.pdf',2,1)])
        con.executemany('INSERT INTO chunks(doc,page,text,vector) VALUES(?,?,?,?)',[(a,1,'Propofol background.',v.tobytes()),(a,1,'Propofol mechanism of action educational sample.',v.tobytes()),(a,2,'Unrelated page.',v.tobytes()),(b,1,'Propofol sample from another book.',v.tobytes()),(c,1,'Propofol incomplete book.',v.tobytes())])
    return a,b,c

def test_normalization():
    assert ranking.normalize('eﬀect  ﬁrst mg/kg/h α² non-\nselective')=='effect first mg/kg/h α² non-selective'

def test_chunk_bounds():
    parts=library.chunk(('Sentence ends here. '*100))
    assert max(map(len,parts))<=800 and parts[0][-150:]==parts[1][:150]

def test_scope_and_neighbors(corpus):
    a,b,c=corpus
    notes,method=library.search('Mechanism of action of propofol',doc_id=a)
    assert notes[0]['page']==1 and 'background' in notes[0]['note'] and 'mechanism' in notes[0]['note']
    assert all(n['doc_id']==a for n in notes) and len({n['page'] for n in notes})==len(notes)
    assert 'lexical rerank' in method and not library.search('propofol',doc_id=c)[0]

def test_catalog(corpus):
    res=TestClient(app).get('/api/library');assert res.status_code==200 and len(res.json())==3

def test_filtered_chat(corpus,monkeypatch):
    a,b,c=corpus
    def answer(model,prompt,history,notes,image):
        assert 'evidence is insufficient' in prompt and all(n['doc_id']==a for n in notes)
        return 'Mock answer'
    monkeypatch.setattr(router,'generate',answer)
    r=TestClient(app).post('/api/chat',data={'message':'propofol','rag':'library','doc_id':a})
    assert r.status_code==200 and 'excerpt' in r.json()['sources'][0]

def test_invalid_doc():
    assert TestClient(app).post('/api/chat',data={'message':'sample','rag':'library','doc_id':'bad'}).status_code==422

def test_metrics():
    m=evaluate.metrics([1,2,3],[2,3],3)
    assert m['precision_at_k']==2/3 and m['recall_at_k']==1 and m['reciprocal_rank']==.5 and 0<m['ndcg_at_k']<1

def test_optional_neural_disabled(monkeypatch):
    monkeypatch.delenv('MEDIVISION_RERANKER_PATH',raising=False)
    assert ranking.optional_neural('q',[{'note':'x'}])==([{'note':'x'}],False)

def test_imaging_optional(tmp_path):
    torch=pytest.importorskip('torch')
    from PIL import Image
    from app import imaging
    p=tmp_path/'sample.pt'; torch.save(imaging.build_model(2).state_dict(),p)
    img=tmp_path/'sample.png';Image.new('RGB',(32,32)).save(img)
    out=imaging.infer(p,img)
    assert len(out['class_scores'])==2 and sum(out['class_scores'])==pytest.approx(1)
