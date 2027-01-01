# Code Flow Visualiser (local)

You need Python 3.8+ and a browser. No packages to install.
Keep `server.py` and `index.html` in the same folder.

## Option A: Free API
Create a key in the Groq.

### Linux: 
    python -m venv .venv
    source .venv/bin/activate
    python3 server.py

you might need to install dotenv in your virtual environment so add this after step 2 : \
        ``` pip install python-dotenv```


## Option B: Ollama (free, code stays on your machine)
Install Ollama, then:

    ollama pull qwen2.5-coder:7b
    OLLAMA_MODEL=qwen2.5-coder:7b python3 server.py

A small local model is less accurate than Claude, especially for the full walkthrough.

Then open http://localhost:8000. Stop the server with Ctrl+C.
If port 8000 is busy: `PORT=8001 python3 server.py`.
