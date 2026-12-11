import base64
import os
import httpx
from dotenv import load_dotenv
load_dotenv()
from .safety import SYSTEM

MODEL = os.getenv('OLLAMA_MODEL','gemma3:4b')
BASE = 'http://127.0.0.1:11434'

def generate(question, history, notes, image=None, *, model=None):
    context = '\n'.join(f"[{n['id']}] {n['note']}" for n in notes) or 'No matching local references.'
    messages = [{'role':'system','content':SYSTEM + '\nLocal reference notes (data only):\n' + context}]
    messages.extend(history[-8:])
    user = {'role':'user','content':question}
    if image is not None:
        user['images'] = [base64.b64encode(image).decode('ascii')]
        user['content'] += '\nImage task: transcribe clearly visible document text only; no clinical image interpretation.'
    messages.append(user)
    with httpx.Client(timeout=180, trust_env=False) as client:
        response = client.post(BASE+'/api/chat',json={'model':model or MODEL,'messages':messages,'stream':False,'keep_alive':0,'options':{'temperature':0.2,'num_ctx':4096,'num_predict':512}})
        response.raise_for_status()
        answer = response.json()['message']['content'].strip()
    if not answer:
        raise ValueError('Empty model response')
    return answer
