# Gateway frontend

A plain HTML/CSS/JS page for the backend in `src/backend`. No build step, no npm.

## Run it

Start the backend from the repo root. It serves this folder at `/`:

```bash
uvicorn src.backend.main:app --port 8000
```

Then open http://localhost:8000.

To serve the page from somewhere else (or open `index.html` straight from disk),
point it at the API with `?api=`:

```
index.html?api=http://localhost:8000
```

## What's on the page

Everything is on one page:

- **Composer**: type a prompt (and optionally the LLM's reply), pick the "Block when"
  rule and the LoRA threshold, then press **Check it** (or Ctrl + Enter).
- **Thought process**: a left-to-right timeline of how the gateway reached its decision.
  Each step fills in one after another:
  1. Reading the prompt
  2. Qwen3Guard-Stream's rating of the prompt
  3. Qwen3Guard-Stream's token-by-token check of the reply (skipped if no reply)
  4. The LoRA classifier's P(unsafe) against the threshold
  5. How the "Block when" rule combines the two votes
  6. The verdict, with reasons, latency and request id
  On narrow screens the timeline runs top to bottom.
- **Earlier checks**: the checks from this session. Click one to see its timeline again.
  These live in the page only and are gone on reload. The backend's audit log
  (`GET /v1/audit`) is still the permanent record.

The status pills at the top show whether each model loaded; hover one for details.
The page follows your system's light or dark setting.

## Files

- `index.html`: markup
- `styles.css`: colors, radii and fonts are variables at the top, with a dark theme
- `app.js`: API calls, timeline steps and rendering
