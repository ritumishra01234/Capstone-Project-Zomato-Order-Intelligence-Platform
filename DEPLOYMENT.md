# Deployment

## Low-memory hosted deployment

This repository includes a Render Blueprint and a slim Docker runtime. The prediction pipelines and TF-IDF retrieval remain part of the app; the support assistant uses a hosted inference API so the web process does not need to load the local Qwen weights into RAM.

### Deploy with Render

1. Push/merge this branch to the repository's default branch, or select this branch when creating a new Render Blueprint.
2. In Render, choose **New + → Blueprint** and connect this GitHub repository.
3. Render will read `render.yaml`. Select the free instance plan if it is offered for your account/region.
4. Create an API key in the Groq console: https://console.groq.com/keys
5. In the Render service's Environment settings, set `GROQ_API_KEY` to that secret value. Do not commit the key to Git.
6. Wait for the deploy to finish, then check `/health`, `/info`, and `/ui`.

The default hosted model is `openai/gpt-oss-20b`. Change `GROQ_MODEL` to another model available to your Groq account if needed. Provider quotas, model availability, and free-tier limits can change.

### Local Qwen mode

The original local model is retained for full development installs. Install `requirements/full.txt`, then set `AI_PROVIDER=local`. In hosted low-memory environments, use `AI_PROVIDER=groq` instead. The local model is now lazy-loaded and is no longer downloaded or loaded during API startup.

### Required repository artifacts

The app still expects these files to be present in the repository/container:

- `models/eta_pipeline.joblib`
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`
- `chroma_store/tfidf_index.joblib` (optional for prediction endpoints; required for policy-grounded support answers)

The free web service may sleep when idle and has limited CPU/RAM. This configuration reduces the app's baseline memory use, but the host's free-tier limits and the size of the saved prediction pipelines still determine whether the full API can fit. If the model artifacts alone exceed the memory limit, a larger instance or a VM with more RAM will be needed.
