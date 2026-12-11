import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from . import llm, voice, router, semantic, library
from .retrieval import retrieve
from .safety import emergency_flag, EMERGENCY, DISCLAIMER
from .vision import prepare_image, MAX_IMAGE

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title='MediVision AI', version='0.4.0', docs_url='/docs')

@app.middleware('http')
async def local_only(request: Request, call_next):
    host = request.url.hostname
    origin = request.headers.get('origin')
    if host not in {'127.0.0.1','localhost','testserver','::1'} or (origin and origin.rstrip('/') != str(request.base_url).rstrip('/')):
        return JSONResponse({'detail':'Local same-origin access only.'}, status_code=403)
    length = request.headers.get('content-length')
    if length and (not length.isdigit() or int(length)> 22*1024*1024):
        return JSONResponse({'detail':'Request exceeds size limit.'}, status_code=413)
    response = await call_next(request)
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response

class Turn(BaseModel):
    role: Literal['user','assistant']
    content: str = Field(min_length=1,max_length=6000)

@app.get('/api/health')
def health():
    return {'status':'ok','model':llm.MODEL,'mode':'educational','storage':'chat session only; opt-in local PDF library','version':'0.4.0','cloud_configured':router.cloud_ready()}

def sources(notes):
    return [{'title':n['title'],'url':n['url'], **({'id':n['id'],'page':n['page'],'excerpt':n['note']} if 'page' in n and 'doc_id' in n else {})} for n in notes]

@app.get('/api/models')
def models():
    return router.catalog()

@app.get('/api/library')
def library_catalog():
    return library.list_docs()

@app.post('/api/chat')
async def chat(message: str = Form(...), history: str = Form('[]'), image: UploadFile | None = File(None), pdf: UploadFile | None = File(None), model: str = Form('gemma'), rag: Literal['keyword','semantic','library'] = Form('keyword'), cloud_consent: bool = Form(False), doc_id: str = Form('')):
    message = message.strip()
    if not message or len(message)>4000 or len(history)>50000:
        raise HTTPException(422,'Enter a question of 1–4000 characters.')
    try:
        raw = json.loads(history)
        if not isinstance(raw,list) or len(raw)>8:
            raise ValueError()
        turns = [Turn(**t).model_dump() for t in raw]
    except (ValueError,TypeError,ValidationError):
        raise HTTPException(422,'Invalid conversation history.')
    if emergency_flag(message):
        return {'answer':EMERGENCY,'emergency':True,'sources':sources(retrieve('emergency')),'disclaimer':DISCLAIMER}
    if model not in router.MODELS:
        raise HTTPException(422,'Unknown model.')
    if model == 'kimi':
        if not cloud_consent:
            raise HTTPException(403,'Explicit cloud consent is required.')
        if pdf is not None or rag=='library':
            raise HTTPException(422,'PDF retrieval is local-only. Select a local model.')
        if not router.cloud_ready():
            raise HTTPException(503,'Configure MOONSHOT_API_KEY in .env first.')
    if rag=='library' and pdf is not None:
        raise HTTPException(422,'Choose either the persistent library or an attached PDF.')
    if image is not None and not router.MODELS[model][2]:
        raise HTTPException(422,'Select a vision-capable model.')
    data = None
    if image is not None:
        try:
            data = await run_in_threadpool(prepare_image, await image.read(MAX_IMAGE+1))
        except ValueError as exc:
            raise HTTPException(422,str(exc))
        finally:
            await image.close()
    query = message + ' ' + ' '.join(t['content'] for t in turns[-2:] if t['role']=='user')
    uploaded=[]
    if pdf is not None:
        try:
            uploaded=await run_in_threadpool(semantic.pdf_notes,await pdf.read(semantic.MAX_PDF+1))
        except ValueError as exc:
            raise HTTPException(422,str(exc))
        finally:
            await pdf.close()
    if doc_id and (rag!='library' or len(doc_id)!=64 or any(c not in '0123456789abcdef' for c in doc_id)):
        raise HTTPException(422,'Select a valid library document.')
    method='keyword'
    if rag=='library':
        try:
            notes,method=await run_in_threadpool(library.search,message,doc_id=doc_id) if doc_id else await run_in_threadpool(library.search,message)
        except Exception:
            raise HTTPException(503,'Local library search failed. Check Ollama and the library.')
        if not notes:
            raise HTTPException(422,'Library has no indexed text. Ingest a public or synthetic PDF first.')
    elif rag=='semantic' or uploaded:
        try:
            notes,method=await run_in_threadpool(semantic.retrieve_semantic,query,uploaded)
        except Exception:
            raise HTTPException(503,'Semantic retrieval failed. Start Ollama and check nomic-embed-text.')
    else:
        notes=retrieve(query)
    try:
        prompt = message
        if rag=='library':
            prompt += '\nFor this research question use only supplied library evidence. If it does not explicitly support the answer, say evidence is insufficient. Cite supplied note IDs; do not infer missing medical facts or values.'
        answer=await run_in_threadpool(router.generate,model,prompt,turns,notes,data)
    except Exception:
        raise HTTPException(503,'Selected model unavailable or failed. Check its local installation or cloud configuration.')
    return {'answer':answer,'emergency':False,'sources':sources(notes),'disclaimer':DISCLAIMER,'model':model,'retrieval':method}

@app.post('/api/transcribe')
async def transcription(audio: UploadFile = File(...), language: Literal['auto','en','hi'] = Form('auto')):
    try:
        raw = await audio.read(20*1024*1024+1)
        if not raw or len(raw)>20*1024*1024:
            raise HTTPException(422,'Audio must be non-empty and under 20 MB.')
        text, detected = await run_in_threadpool(voice.transcribe,raw,None if language=='auto' else language)
        if not text:
            raise HTTPException(422,'No speech detected. Try again.')
        return {'text':text,'language':detected}
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(422,str(exc))
    except Exception:
        raise HTTPException(503,'Transcription failed. Check the Whisper installation/model download and audio format.')
    finally:
        await audio.close()

app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='frontend')
