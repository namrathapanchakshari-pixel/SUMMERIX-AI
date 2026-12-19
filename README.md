# SUMMARIX AI

SUMMARIX AI is a Flask study workspace for document summaries, key points,
paraphrasing, study questions, document Q&A, and a learning copilot. It accepts
PDF, DOCX, PPTX, XLSX, XLSM, XLS, TXT, CSV, Markdown, and JSON documents.

## Run locally on Windows

1. Install Python 3.10 or newer.
2. Open PowerShell in this folder and create a virtual environment:

   ```powershell
   py -3 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env`, then set `GEMINI_API_KEY` and a private,
   random `FLASK_SECRET_KEY`. Keep `.env` private. The Google OAuth and YouTube
   keys are optional.
4. Start the app:

   ```powershell
   python app.py
   ```

5. Open <http://127.0.0.1:5000>.

The app creates `runtime_state`, `uploads`, and `saved_results` automatically.
Keep those folders and your `.env` when replacing application code if you want
to retain your local database, documents, saved results, and credentials.

## Deploy a phone-friendly demo on Render

1. Push this repository to GitHub, then create a new **Web Service** in Render
   from that GitHub repository.
2. Render reads `render.yaml` for the build command, web server, and health
   check. When prompted, provide your `GEMINI_API_KEY` in Render's environment
   settings. Never put API keys in GitHub.
3. Wait for the deployment to finish and open the `https://...onrender.com`
   address Render provides. Send that address to your phone or tablet, or share
   it with your guide.

The free demo uses temporary local storage, so uploaded files and database
changes may be cleared when the service restarts. Keep private documents and
real user data out of a public demonstration.

## Configuration

- `GEMINI_API_KEY`: required Google AI Studio key.
- `GEMINI_DOCUMENT_MODEL`: model identifier available to your key.
- `GEMINI_FALLBACK_MODEL`: second model to try if the primary is busy, default
  `gemini-3.6-flash`.
- `GEMINI_TIMEOUT_SECONDS`: per-model timeout, default 20 seconds.
- `GEMINI_MAX_RETRIES`: retries per model after transient errors, default 0.
- `MAX_DOCUMENT_CHARS`: maximum extracted document text retained, default
  100,000 characters.
- `PROMPT_DOCUMENT_CHARS`: maximum text sent for document generation, default
  30,000 characters.
- `FLASK_SECRET_KEY`: required for secure persistent sessions.
- `FLASK_DEBUG`: defaults to `false`; enable only during local development.

Uploaded document extraction is local. Relevant passages are selected before
the AI request; the selected text is sent to the configured Gemini API.
PowerPoint, Excel, and legacy XLS support uses packages listed in
`requirements.txt`; install them with `pip install -r requirements.txt`.
Scanned PDFs are not OCR processed, and legacy `.doc` / `.ppt` files should be
saved as `.docx` / `.pptx` first.
