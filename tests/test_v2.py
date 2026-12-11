from io import BytesIO
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app
from app import router, llm, semantic

client=TestClient(app)

def test_catalog_no_key(monkeypatch):
    monkeypatch.setenv('MOONSHOT_API_KEY','your_api_key_here')
    result=client.get('/api/models').json()
    assert len(result)==len(router.MODELS) and not next(x for x in result if x['id']=='kimi')['configured']
    assert 'your_api_key_here' not in str(result)

def test_unknown_model():
    assert client.post('/api/chat',data={'message':'hello','model':'unknown'}).status_code==422

def test_cloud_consent(monkeypatch):
    monkeypatch.setenv('MOONSHOT_API_KEY','test-secret')
    assert client.post('/api/chat',data={'message':'hello','model':'kimi'}).status_code==403
    assert client.post('/api/chat',data={'message':'hello','model':'kimi','cloud_consent':'true'},files={'pdf':('a.pdf',b'%PDF-','application/pdf')}).status_code==422

def test_cloud_missing_key(monkeypatch):
    monkeypatch.delenv('MOONSHOT_API_KEY',raising=False)
    assert client.post('/api/chat',data={'message':'hello','model':'kimi','cloud_consent':'true'}).status_code==503

def test_local_route(monkeypatch):
    def mock(q,h,n,i,*,model):
        assert model=='qwen2.5vl:3b'
        return 'mock result'
    monkeypatch.setattr(llm,'generate',mock)
    r=client.post('/api/chat',data={'message':'hello','model':'qwen-vl'})
    assert r.status_code==200 and r.json()['model']=='qwen-vl'

def test_text_model_rejects_image():
    raw=BytesIO(); Image.new('RGB',(20,20),'white').save(raw,'PNG')
    assert client.post('/api/chat',data={'message':'hello','model':'llama'},files={'image':('sample.png',raw.getvalue(),'image/png')}).status_code==422

def test_semantic_rank(monkeypatch):
    notes=[{'id':'1','title':'First','note':'x'},{'id':'2','title':'Second','note':'y'}]
    monkeypatch.setattr(semantic,'embed',lambda texts:np.array([[1,0],[0,1],[1,0]],dtype=np.float32))
    result,method=semantic.retrieve_semantic('question',notes,1)
    assert result[0]['id']=='2' and method in {'FAISS cosine','numpy cosine'}

def test_invalid_pdf():
    assert client.post('/api/chat',data={'message':'hello'},files={'pdf':('a.pdf',b'not a pdf','application/pdf')}).status_code==422

def test_empty_pdf():
    from pypdf import PdfWriter
    writer=PdfWriter();writer.add_blank_page(width=100,height=100);raw=BytesIO();writer.write(raw)
    assert client.post('/api/chat',data={'message':'hello'},files={'pdf':('a.pdf',raw.getvalue(),'application/pdf')}).status_code==422

def test_pdf_sources(monkeypatch):
    note={'id':'pdf-2-0','title':'Uploaded PDF, page 2','url':None,'note':'Sample reference'}
    monkeypatch.setattr(semantic,'pdf_notes',lambda raw:[note])
    monkeypatch.setattr(semantic,'retrieve_semantic',lambda q,uploaded: (uploaded,'numpy cosine'))
    monkeypatch.setattr(llm,'generate',lambda q,h,n,i:'mock answer')
    r=client.post('/api/chat',data={'message':'explain'},files={'pdf':('a.pdf',b'%PDF-','application/pdf')})
    assert r.status_code==200 and r.json()['sources']==[{'title':'Uploaded PDF, page 2','url':None}]

def test_kimi_payload(monkeypatch):
    monkeypatch.setenv('MOONSHOT_API_KEY','test-secret')
    def post(self,url,**kw):
        import httpx
        assert url=='https://api.moonshot.ai/v1/chat/completions'
        assert kw['headers']['Authorization']=='Bearer test-secret'
        assert kw['json']['messages'][-1]['content'][-1]['image_url']['url'].startswith('data:image/jpeg;base64,')
        return httpx.Response(200,json={'choices':[{'message':{'content':'mock cloud answer'}}]},request=httpx.Request('POST',url))
    monkeypatch.setattr(router.httpx.Client,'post',post)
    assert router.generate('kimi','sample question',[],[],b'fake jpeg')=='mock cloud answer'

def test_cloud_emergency_bypass(monkeypatch):
    def fail(*args): raise AssertionError('must not invoke model')
    monkeypatch.setattr(router,'generate',fail)
    r=client.post('/api/chat',data={'message':'I cannot breathe','model':'kimi'})
    assert r.status_code==200 and r.json()['emergency']
