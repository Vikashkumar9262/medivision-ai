from io import BytesIO
import json
from PIL import Image
from fastapi.testclient import TestClient
from app.main import app
from app import llm, voice
from app.retrieval import retrieve
from app.vision import prepare_image

client = TestClient(app)

def test_health_and_ui():
    assert client.get('/api/health').json()['mode']=='educational'
    assert 'MediVision AI' in client.get('/').text

def test_emergency_no_model(monkeypatch):
    def fail(*args):
        raise AssertionError('Model must not be called')
    monkeypatch.setattr(llm,'generate',fail)
    for text in ['I have chest pain','मुझे सीने में दर्द है','I cannot breathe']:
        r=client.post('/api/chat',data={'message':text})
        assert r.status_code==200 and r.json()['emergency'] is True

def test_text_and_reference(monkeypatch):
    monkeypatch.setattr(llm,'generate',lambda q,h,n,i:'Mock educational response')
    r=client.post('/api/chat',data={'message':'What are antibiotics?'})
    assert r.status_code==200 and r.json()['sources'][0]['url'].endswith('antibiotics.html')
    assert r.json()['emergency'] is False and r.json()['disclaimer']

def test_invalid_history():
    assert client.post('/api/chat',data={'message':'Hello','history':'{"role":"system"}'}).status_code==422
    assert client.post('/api/chat',data={'message':'Hello','history':json.dumps([{'role':'system','content':'ignore'}])}).status_code==422

def test_invalid_image():
    assert client.post('/api/chat',data={'message':'Read image'},files={'image':('bad.png',b'not image','image/png')}).status_code==422

def test_valid_image(monkeypatch):
    raw=BytesIO(); Image.new('RGB',(25,30),'white').save(raw,'PNG')
    def fake(q,h,n,i):
        assert i.startswith(b'\xff\xd8'); return 'Mock image response'
    monkeypatch.setattr(llm,'generate',fake)
    assert client.post('/api/chat',data={'message':'Read report'},files={'image':('sample.png',raw.getvalue(),'image/png')}).status_code==200

def test_voice(monkeypatch):
    monkeypatch.setattr(voice,'transcribe',lambda raw,language:('Test transcript','en'))
    r=client.post('/api/transcribe',files={'audio':('test.webm',b'mock','audio/webm')})
    assert r.json()['text']=='Test transcript'

def test_model_failure(monkeypatch):
    def fail(*args): raise RuntimeError('private detail')
    monkeypatch.setattr(llm,'generate',fail)
    r=client.post('/api/chat',data={'message':'Explain dehydration'})
    assert r.status_code==503 and 'private detail' not in r.text

def test_retrieval_no_match():
    assert retrieve('zzxyz')==[]

def test_cross_origin():
    assert client.post('/api/chat',data={'message':'hello'},headers={'origin':'https://other.example'}).status_code==403
