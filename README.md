# Code Flow Visualiser (local)

Needs Python 3.9+ and a browser.

## Setup (Linux)
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    cp .env.example .env      # only if you don't already have a .env
    python3 server.py

Open http://localhost:8000. Stop with Ctrl+C.

## Model settings (.env)
Your existing GROQ_API_KEY / GROQ_MODEL / GROQ_TPM or OLLAMA_MODEL settings still work.
For another provider set LLM_PROVIDER, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_TPM (see .env.example).
Values in .env override ones typed on the command line (for example PORT).

## When the model is called
- Upload: short descriptions of the folder and files (large folders take several calls).
- First click on a file: its function docs, flow and line explanations (large files take several calls).
- "Ask" and "Trace this input again": only when you click them.
- Opening a saved file, Explain, Why needed: no call.

## data/
Saved answers are in data/ beside server.py, one folder per uploaded file with overview.md and one
.md per function. Your questions are kept under "Notes / Q&A" with the time.
Don't hand-edit these files: the app rewrites them and edits can be lost.

## Tests
    python3 -m unittest discover -s tests

## Known limits
- Loose files: adding a second file to a single one moves the set to data/files/, so the first is analysed again.
- Two functions with the same name that swap places can swap their saved Q&A.
- Very large folders (about 150 or more files on Groq's free plan) are refused before any call.
