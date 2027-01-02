# Code Flow Visualiser

## Brief Description
Code Flow Visualiser helps you understand code you did not write, or wrote long ago. It shows what
a file does, how control moves between its functions, and where its data changes. It works with any
programming language, because a language model does the reading instead of a language-specific parser.

It runs as a small Python server on your own computer. The model can be hosted (Groq by default,
Anthropic, or another OpenAI-compatible service) or local (Ollama, LM Studio, llama.cpp).
With a hosted model, your code is sent to that provider.

> **Current status:** the server and the web page are not connected yet. The page was built to run
> inside Claude, so when you open it from the local server, **Show example** works but
> **Analyse with Claude** stays disabled. Analysing your own code locally currently means calling
> the server's API directly.

### How it works
The server accepts three requests, each a `POST` with a JSON body:

| Request | What you send | What you get back |
| --- | --- | --- |
| `/api/upload` | one file or a folder of files | a short overview of the project and of each file |
| `/api/open` | one file, and optionally an input to trace | function notes, a step-by-step run, data changes and line explanations |
| `/api/ask` | a question about a range of lines | an answer from the model, saved for later |

- **Large files are split.** If a file does not fit the model's token limit, it is cut into parts at
  natural boundaries, analysed part by part and merged.
- **Answers are saved.** Results are written as Markdown files in `data/`. An unchanged file that was
  already analysed is read from disk without calling the model again.
- **Changes are detected.** Each file is stored with a hash of its content, so edited files are
  analysed again.

The walkthrough is the model's reading of the code, not a real run, so check important details.

Known limits:
- With loose files (not a folder), adding a second file to a single one means the first is analysed again.
- Two functions with the same name that swap places can swap their saved questions and answers.
- Very large folders (about 150 or more files on Groq's free plan) are refused before any model call.

## File System
    code-flow-visualiser/
    ├── server.py           # Local web server and the three API requests
    ├── llm.py              # Talks to the model: prompts, splitting large files, checking replies
    ├── store.py            # Saves and reads results in data/
    ├── index.html          # The web page (interface and built-in example)
    ├── requirements.txt    # Python dependency (python-dotenv)
    ├── tests/
    │   ├── test_llm.py             # Tests for the model layer
    │   └── test_store_server.py    # Tests for storage and the server
    ├── .env                # Your settings and API key (you create it, ignored by git)
    └── data/               # Saved results (created on first use, ignored by git)

`data/` holds one folder per analysed file, with `overview.md` and one `.md` file per function.
The app rewrites these files, so do not edit them by hand.

## How to run this locally
You need Python 3.9 or newer, a browser, and either an API key or a local model.

**1. Get the code**

    git clone https://github.com/praveendwievedi/Code_visualiser_v1.git
    cd Code_visualiser_v1

**2. Install the dependency**

    python3 -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

**3. Create a file named `.env`** in the project folder, using one of these options.

Groq (default):

    GROQ_API_KEY=your-key

Ollama (local, no key):

    OLLAMA_MODEL=name-of-a-model-you-have-pulled

Anthropic:

    LLM_PROVIDER=anthropic
    LLM_MODEL=model-id
    LLM_API_KEY=your-key

Another OpenAI-compatible service:

    LLM_BASE_URL=https://your-provider/v1
    LLM_MODEL=model-name
    LLM_API_KEY=your-key

Optional settings: `LLM_TPM` (token limit per request) and `PORT` (default 8000).
Values in `.env` override ones set in the terminal.

**4. Start the server**

    python3 server.py

Open http://localhost:8000. Stop with Ctrl+C.

**Run the tests** (no API key needed):

    python3 -m unittest discover -s tests

## Why I created it
Reading unfamiliar code usually means jumping between files and keeping track of variables in your
head. I created Code Flow Visualiser to make that easier: to see the flow of a program and how its
data changes, one step at a time, in any language.
