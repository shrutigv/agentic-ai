## Shopping assistant API

The shopping assistant provides product search, ratings, order checkout, image
descriptions, and conversational chat through FastAPI.

1. Set `GROQ_API_KEY` in your environment or a local `.env` file.
2. uv sync to synch the package
3. On a fresh checkout, create the local product database:

   ```powershell
   uv run python -m src.shopping.setup_db
   ```

4. Start the API from the repository root:

   ```powershell
   uv run --active main.py
   ```

5. Send `POST /chat` with a JSON body such as:

   ```json
   {"message": "Find organic honey under $20 with a 4.5+ rating"}
   ```

   The response includes a `conversation_id`. Send it with later messages to
   continue that conversation and confirm an order:

   ```json
   {
     "message": "Yes, order the first one",
     "conversation_id": "the-id-from-the-previous-response"
   }
   ```

Conversation state is held in memory and is lost when the API process restarts.
For a deployed multi-worker service, replace the in-memory checkpoint with a
persistent checkpointer. `SHOPPING_CORS_ORIGINS` can be set to a comma-separated
list of allowed browser origins; it defaults to `http://localhost:3000`.

### Return-policy retrieval

The chat agent can answer return, refund, and exchange questions using
`src/shopping/return-policy.pdf`. To build or refresh its persistent local Chroma
index, run:

```powershell
uv run python -m src.shopping.rag
```

The index is created automatically on the first return-policy question and
stored in `src/shopping/return_policy_chroma/`. Chroma uses its built-in local
ONNX embedding model; its first run may download the model files. The supplied PDF still contains
bracketed template placeholders; replace them with finalized store details
before relying on those fields in customer-facing answers.
