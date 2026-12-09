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

- **Composer**: type a prompt, set the safety threshold, then press **Check it** (or Ctrl + Enter).
- **Cached moderation decision**: the first prompt is classified and its allow/block
  result is stored. Exact and sufficiently similar prompts can reuse that result
  without another classifier call.
- **Results**: all checks from this session in an expandable list. Click one to restore that prompt and result.
  These live in the page only and are gone on reload. The backend's audit log
  (`GET /v1/audit`) is still the permanent record.

The page follows your system's light or dark setting.

## Files

- `index.html`: markup
- `styles.css`: colors, radii and fonts are variables at the top, with a dark theme
- `app.js`: API calls, result status and recent checks
