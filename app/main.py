import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from . import llm, voice
from .retrieval import retrieve
from .safety import emergency_flag, EMERGENCY, DISCLAIMER
from .vision import prepare_image, MAX_IMAGE

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title='MediVision AI', version='0.1.0', docs_url='/docs')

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
    return {'status':'ok','model':llm.MODEL,'mode':'educational','storage':'session only'}

def sources(notes):
    return [{'title':n['title'],'url':n['url']} for n in notes]

@app.post('/api/chat')
async def chat(message: str = Form(...), history: str = Form('[]'), image: UploadFile | None = File(None)):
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
    data = None
    if image is not None:
        try:
            data = await run_in_threadpool(prepare_image, await image.read(MAX_IMAGE+1))
        except ValueError as exc:
            raise HTTPException(422,str(exc))
        finally:
            await image.close()
    notes = retrieve(message + ' ' + ' '.join(t['content'] for t in turns[-2:] if t['role']=='user'))
    try:
        answer = await run_in_threadpool(llm.generate,message,turns,notes,data)
    except Exception:
        raise HTTPException(503,'Local model unavailable or failed. Start Ollama and pull the configured model.')
    return {'answer':answer,'emergency':False,'sources':sources(notes),'disclaimer':DISCLAIMER}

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
