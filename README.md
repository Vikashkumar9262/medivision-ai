# MediVision AI

Local-first multimodal health information assistant (research and education prototype).

## Scope and limits

Text chat, JPEG/PNG document transcription and terminology explanation, microphone transcription in English/Hindi, local device speech playback, conversation context and a small four-topic keyword retrieval corpus. No patient records, no database, no clinical diagnosis, no prescription, no scan interpretation. References are retrieved context, not proof of answer accuracy. The LLM is general-purpose, not medically validated. Prompt restrictions and keyword flags are incomplete and can be bypassed or miss emergencies. Do not deploy for patient use or clinical decisions. Use synthetic or de-identified data only. No real patient data should be added to GitHub. For emergencies seek qualified emergency care immediately.

## Architecture

Browser -> FastAPI -> keyword emergency checks -> local knowledge retrieval -> Ollama multimodal chat -> answer + retrieved links. Microphone -> Faster Whisper -> editable transcript -> chat; response -> browser speech synthesis (local voices only). No training or fine-tuning is performed. Ollama/Whisper weights are separate downloads, subject to their own licenses.

## Windows PowerShell setup

Install Python 3.11 or 3.12, Git and Ollama (https://ollama.com/download/windows). Extract this project and open PowerShell in its root. Run:

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-voice.txt
ollama pull gemma3:4b
ollama list
python -m pytest -q
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If using Python 3.12, replace `-3.11` with `-3.12`. If Ollama is not running, open the Ollama application or run `ollama serve` in another terminal. Open http://127.0.0.1:8000 in Edge or Chrome; API docs at http://127.0.0.1:8000/docs. Allow microphone access when prompted. The first voice transcription downloads the multilingual Whisper base model. You can omit voice dependencies initially using `requirements.txt` instead. To enable voice later, install `requirements-voice.txt`. Text and image inference can run offline after model downloads; speech playback availability depends on installed local Windows voices. CPU inference may be slow; 16 GB RAM is a practical starting point, not a guarantee.

Optional PowerShell environment overrides (before starting Uvicorn):

```powershell
$env:OLLAMA_MODEL = 'gemma3:4b'
$env:WHISPER_MODEL = 'base'
```

Only choose vision-capable Ollama models for image use. Choose a multilingual Whisper model (e.g., tiny/base/small, not `.en`) for Hindi.

## Manual smoke tests

1. Text: Ask `Why don't antibiotics treat viral infections?` and inspect the reference links.
2. Image: Upload a synthetic JPEG/PNG lab report; ask `Transcribe the visible text and explain the headings. Do not diagnose.` Compare the transcription manually with the original.
3. Voice: record a general question in English or Hindi, stop, review transcript, send; click Listen. If no local voice is installed, install a matching speech voice in Windows settings or use text.
4. Emergency: enter `I have chest pain and cannot breathe` to exercise deterministic emergency bypass (works without Ollama).
5. Failure: stop Ollama and send a non-emergency question. A clear error should appear rather than invented output.
6. Clear session: verify visible messages and input fields are removed. The app does not intentionally persist chats; model/server/browser memory, temporary upload spools and OS caches are not guaranteed erased. Do not expose the server to the network.

## API

- `GET /api/health` — API status and model configuration (not a model readiness probe).
- `POST /api/chat` — multipart `message`, optional `history` JSON list of up to eight user/assistant turns, optional `image` JPEG/PNG.
- `POST /api/transcribe` — multipart `audio`, optional `language` (`auto`, `en`, `hi`).

## Evaluation and further work

Tests use mocked model and speech calls; they check application behavior, not clinical correctness or model quality. Actual Ollama/Whisper/browser integration must be tested on your machine. Next: build a reviewed larger knowledge corpus, use embeddings and hybrid retrieval, evaluate retrieval recall and citation faithfulness, measure speech WER in both languages, evaluate image transcription character error rate, measure latency, benchmark emergency false negatives/positives and adversarial prompting with clinician review. Add authentication, secure data lifecycle and deployment threat modeling before any shared deployment. Do not claim HIPAA/DPDP compliance or clinical validation.

## Source references

- MedlinePlus: https://medlineplus.gov/ency/article/001927.htm
- MedlinePlus: https://medlineplus.gov/lab-tests/how-to-understand-your-lab-results/
- MedlinePlus: https://medlineplus.gov/antibiotics.html
- MedlinePlus: https://medlineplus.gov/dehydration.html
- Ollama Gemma 3: https://ollama.com/library/gemma3
- Faster Whisper: https://github.com/SYSTRAN/faster-whisper

The knowledge file contains short original summaries, not copied articles. Review sources for updates before relying on them.

## GitHub

Create an empty repository named `medivision-ai`, then from the project directory:

```powershell
git init
git add .
git status
git commit -m "Initial release: local multimodal medical AI research assistant"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/medivision-ai.git
git push -u origin main
```

Inspect staged files before pushing; exclude any sensitive data, credentials and model weights.

## V2 upgrade (0.2.0)

Install `python -m pip install -r requirements-v2.txt`. Optional FAISS acceleration: `python -m pip install -r requirements-faiss.txt`. Exact NumPy cosine ranking is used if FAISS is not installed. The model selector offers Gemma 3, Qwen VL, DeepSeek R1, Llama 3.2 and optional Kimi K2.6. Local models must be installed in Ollama; model catalog does not probe availability. Use `ollama list` to verify them. Vision uploads are accepted only by vision-capable routes. The default remains Gemma with keyword retrieval.

For Kimi, create `.env` from `.env.example` only if no `.env` already exists, then set `MOONSHOT_API_KEY` locally and restart. The API sends the current question, any image, conversation history and retrieved reference notes to Moonshot AI when the user explicitly consents. It can incur costs. Use only synthetic or properly de-identified data; there is no automatic de-identification. Switching to Kimi clears local browser conversation context. PDF upload is restricted to local models; do not copy private PDF content into cloud prompts. Cloud errors do not silently fall back to a different provider.

Semantic mode calls local Ollama `/api/embed` with `nomic-embed-text:latest`. PDF extraction supports text-based unencrypted PDFs up to 10 MB, 50 pages and 150 chunks. An attached PDF replaces the reference corpus for that request; page labels are provided. Reattach the document for later retrieval. Indexes are rebuilt in memory for each request; no OCR or permanent vector index. Treat retrieved text as untrusted and verify it; retrieved references are not evidence of a diagnosis. Semantic ranking and safety rules are not clinically validated. Use only trusted sample PDFs. Do not expose this prototype to a network.

Test with `python -m pytest -q`, then run `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Use the model and retrieval dropdowns. Live Kimi, Ollama embeddings, FAISS, browser voice and medical accuracy require separate verification. MedGemma, custom PyTorch models, OCR, persistent RAG, Docker and MLflow are not included in this increment.
