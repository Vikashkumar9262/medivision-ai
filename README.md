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

## V3: persistent local library (0.3.0)

Install `python -m pip install -r requirements-v3.txt` and optionally `requirements-faiss.txt`.
Tesseract must be available on PATH or set `TESSERACT_CMD` in `.env`. Only public or synthetic PDFs should be used. The local library stores unencrypted extracted text, names, page numbers and embeddings under `data/library/` (excluded from Git). No raw PDF is copied into the library. Delete removes database records, not forensic traces or backups; this is not a secure patient record system.

With Ollama running, stop the chat server or leave it idle while indexing. Run:

```powershell
python -m app.library ingest "D:\Books\sample.pdf"
python -m app.library list
python -m app.library search "What is tuberculosis?"
```

Re-run `ingest` with the identical file and the same OCR options after interruption. Completed pages are committed atomically; completed PDFs are deduplicated by SHA-256. `empty_pages` reports pages with no usable text. The PDF limit is 250 MiB and 2,000 pages; the global library limit is 100,000 chunks. These are enforced input caps, not benchmarked performance guarantees. OCR runs only on pages with fewer than 30 extracted characters, not on embedded images in text-heavy pages. For mostly scanned documents use OCR and check actual page quality. `--no-ocr` disables OCR; do not change options when resuming unless deleting and re-indexing. Avoid editing the file while ingestion is running. This parser is intended for trusted local PDFs only.

Use `python -m app.library delete DOCUMENT_ID` to remove a document's records. Then launch Uvicorn as in V2 and select **Persistent library (local only)** in the knowledge selector. Do not also attach a temporary PDF. Kimi cannot directly use this library; avoid copying any sensitive text into cloud prompts. The library persists vectors in SQLite and searches 512-vector blocks using FAISS when installed, otherwise NumPy. FTS5 BM25 and cosine ranks are fused. No persistent FAISS binary index, clinical evaluation, relevance threshold, chapter summaries or neural reranker is included. Retrieved passages are not verified clinical evidence. Chat history remains session-only.

Optional MedGemma: if a compatible vision-capable MedGemma model has already been installed and tested in Ollama, set `MEDGEMMA_OLLAMA_MODEL` to its exact `ollama list` name and restart the server. This exposes it in the selector; the alias does not download a model or guarantee hardware compatibility. The normal medical safety restrictions still apply. Model keep-alive is reduced to limit memory use; use one inference/indexing workload at a time. Windows GPU memory and real 2,000-page ingestion have not been benchmarked here.

Test with `python -m pytest -q`. The V3 tests include mocked embeddings/LLM, SQLite resume/deletion, and actual OCR on a synthetic scanned page when Tesseract is available. FAISS is optional; the test environment used NumPy fallback. Existing V2 integration tests remain.

## V4: retrieval quality and research adapters (0.4.0)

Install `python -m pip install -r requirements-v4.txt`. Keep the existing `data/library/` directory and `.env`; this upgrade does not modify their contents. The previous SQLite schema is reused. Back up the library while indexing and server processes are stopped. Existing vectors are not re-embedded. New ingestion prefers sentence/word boundaries with 150-character overlap, and normalizes common ligatures without changing hard hyphens or superscript units. Older stored chunks get limited display/ranking normalization, not a full re-extraction.

Select **Persistent library (local only)** to see a read-only library panel and a completed-book filter. Ingestion/deletion remain CLI operations. The new ranking pipeline retrieves up to 24 semantic and 24 lexical candidates, fuses ranks, boosts lexical overlap, optionally reranks using a locally installed neural model, then deduplicates by document/page and includes up to 1,800 characters of nearby same-page evidence. This is a heuristic, not a guarantee of improved relevance. Excerpts are visible in the response for comparison with the source. PDF page numbers are file-page numbers, not printed book page labels. Library chat adds an evidence-only instruction, not an independently verified hallucination guard. Use only public/synthetic material; never rely on it for drug dosing, diagnosis or treatment.

```powershell
python -m app.library search "Mechanism of action of propofol" --doc-id DOCUMENT_ID --limit 4
python -m pytest -q -rs
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Optional neural reranker

On a machine with sufficient free memory, install `requirements-reranker.txt` and set `MEDIVISION_RERANKER_PATH` in `.env` to an existing trusted local Sentence Transformers cross-encoder directory (not a remote repository ID). No model is downloaded automatically. The reranker runs on CPU, batch size 2, and is disabled by default. It has not been live-tested with a neural checkpoint in this release. Remove the setting and restart if memory is tight. MedGemma uses the existing V3 optional `MEDGEMMA_OLLAMA_MODEL` configuration; no model weights are included.

### Retrieval evaluation

Create a local JSON file with a list of objects, each having `query`, `doc_id` and `relevant_pages` (list of human-verified one-based PDF file pages). Run `python -m app.evaluate path/to/labels.json --k 4` for Precision@K, Recall@K, reciprocal rank and NDCG. Use multiple independently labeled questions to compare V3 and V4; metrics do not establish clinical accuracy. No real textbook labels are bundled.

### Optional PyTorch research adapter

`python -m pip install -r requirements-imaging.txt` installs the optional PyTorch dependency. `app/imaging.py` supplies a small example CNN architecture and CLI for loading your own trusted, compatible `state_dict` checkpoint with `weights_only=True` on CPU. Train it separately on public research data using RGB 224x224 pixels scaled to [0,1]. Do not use random weights as a diagnostic tool. Run `python -m app.imaging models/my_checkpoint.pt path/to/public_sample.png --classes 2`. The result contains numeric class scores only, not calibrated probabilities of disease. No trained TB or MRI model, clinical imaging UI, or segmentation implementation is bundled. Stop Ollama workloads when training or evaluating on a low-memory laptop. The optional PyTorch test skips if torch is not installed.

### Verification and limitations

The V4 suite uses mocked embeddings and LLM responses, synthetic SQLite data, an optional real Tesseract OCR test and a synthetic PyTorch checkpoint smoke test. The local build passed 38 tests with PyTorch and Tesseract available; FAISS was not installed in the build environment, so NumPy fallback was exercised. Live Windows FAISS, neural reranking, MedGemma, and clinical evaluation remain unverified. Chapter summarization and full browser ingestion/deletion are future work. Do not publish copyrighted book text, databases, model weights, `.env` or patient information to GitHub.
