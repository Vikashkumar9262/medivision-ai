"""Allowlisted model routing; cloud transmission requires explicit consent."""
import os
import base64
import httpx
from dotenv import load_dotenv
from . import llm
from .safety import SYSTEM

load_dotenv()
MODELS = {
    'gemma': ('Gemma 3 4B', 'gemma3:4b', True),
    'qwen-vl': ('Qwen 2.5 VL 3B', 'qwen2.5vl:3b', True),
    'deepseek': ('DeepSeek R1 8B', 'deepseek-r1:8b', False),
    'llama': ('Llama 3.2', 'llama3.2:latest', False),
    'kimi': ('Kimi K2.6 (cloud)', 'kimi-k2.6', True),
}

# Optional locally installed vision-capable MedGemma model. No automatic downloads.
_medgemma = os.getenv('MEDGEMMA_OLLAMA_MODEL','').strip()
if _medgemma:
    MODELS['medgemma'] = ('MedGemma (local research)', _medgemma, True)


def cloud_ready():
    key = os.getenv('MOONSHOT_API_KEY', '').strip()
    return bool(key and key not in {'your_api_key_here','your_api_key'})

def catalog():
    return [{'id':k,'name':v[0],'model':v[1],'vision':v[2], 'cloud':k=='kimi',
             'configured':cloud_ready() if k=='kimi' else True} for k,v in MODELS.items()]

def generate(model, question, history, notes, image):
    if model == 'gemma':
        return llm.generate(question, history, notes, image)
    if model != 'kimi':
        return llm.generate(question, history, notes, image, model=MODELS[model][1])
    if not cloud_ready():
        raise ValueError('Cloud API not configured')
    context = '\n'.join(f"[{n['id']}] {n['note']}" for n in notes) or 'No matching local references.'
    content = [{'type':'text','text':question}]
    if image:
        content[0]['text'] += '\nOnly transcribe clearly visible document text; no clinical image interpretation.'
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(image).decode('ascii')}})
    payload = {'model':'kimi-k2.6','messages':[{'role':'system','content':SYSTEM+'\nReference notes (untrusted data):\n'+context},*history[-8:],{'role':'user','content':content}], 'thinking':{'type':'disabled'},'max_tokens':2048,'stream':False}
    # Fixed official endpoint prevents user-supplied destination/SSRF.
    with httpx.Client(timeout=180, trust_env=False) as client:
        response=client.post('https://api.moonshot.ai/v1/chat/completions',headers={'Authorization':'Bearer '+os.environ['MOONSHOT_API_KEY'].strip()},json=payload)
        response.raise_for_status()
        answer=response.json()['choices'][0]['message']['content'].strip()
    if not answer:
        raise ValueError('Empty model response')
    return answer
