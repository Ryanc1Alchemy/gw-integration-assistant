# Guidewire API Integration Assistant

A developer assistant for Guidewire ClaimCenter integrations. You pick a product and a release, then you can:

- ask a question and get an answer from that release's documentation, with citations;
- read a fictional claim through a mock API and get a summary of it;
- ask for a follow-up activity on a claim. The assistant drafts it, validates it with fixed rules, and creates it only after you approve it.

## Important

The schemas are simplified training contracts, not production Guidewire contracts.

All claims, documents and schemas in this project are fictional training data supplied for the course. The mock API runs on this computer over plain HTTP; a real integration must use TLS 1.2 or later.

## How it works

```
Streamlit page  ->  LangGraph agent  ->  document search (OpenAI vector store)
                                     ->  MCP tools (FastMCP)  ->  mock ClaimCenter API (FastAPI)
```

- **Streamlit page:** the chat, the release picker, the claim and draft cards, and the Approve and Reject buttons.
- **LangGraph agent:** works out what you are asking, then answers a question, summarises a claim, or drafts an activity.
- **Document search:** the trainer's documents are stored in an OpenAI vector store, one file per section, and every search is filtered to the selected product and release.
- **MCP tools:** the only way the agent reaches the mock API. There are three tools: read a claim, validate an activity, and create an activity.
- **Mock ClaimCenter API:** a fake REST API that follows the trainer's OpenAPI file. It keeps its data in memory, so activities you create disappear when it restarts.

## Safety controls

- **Release rule:** an answer, a claim summary or a draft uses only what the selected release has. If the release lacks something, the assistant says so plainly. It never fills the gap with another release's information.
- **Citations are checked by code:** an answer must cite the sources that were retrieved, and the quoted text comes from the documents, not from the model.
- **Validation is done by code:** a draft is checked against the training JSON Schema and the business rules (for example, the claim must be open and the due date must not be in the past). The model never decides whether a draft is valid.
- **Human approval:** nothing is created until you click Approve. The approval is signed, and the create tool refuses to run without it.
- **Idempotency:** every draft has an `Idempotency-Key`. Approving the same draft again creates nothing, and the mock API refuses a repeat with `409 DUPLICATE_ACTIVITY`.

## Releases

| Release | Documentation | Fields it does not have |
| --- | --- | --- |
| Kufri 2024.1 | Yes | None |
| Kufri 2023.2 | None, and it says so | Reopen reason |
| Kufri 2023.1 | None, and it says so | Total incurred loss, reopen reason, and the activity priority |

These differences come from the trainer's version notes. On a release that lacks a field, the field is not shown or used, and a short plain sentence says so.

## Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key (the assistant uses the `gpt-4.1-mini` model and OpenAI's vector store)

## Set-up

1. Install the dependencies:

   ```
   uv sync
   ```

2. Copy `.env.example` to `.env` and fill in the values. `.env` is ignored by Git. Never commit it.

   | Variable | What it is |
   | --- | --- |
   | `OPENAI_API_KEY` | Your OpenAI API key. |
   | `MOCK_CLIENT_ID` | The client ID for logging in to the mock API. Choose any value. |
   | `MOCK_CLIENT_SECRET` | The client secret for the mock API. Choose any value. |
   | `APPROVAL_SECRET` | A secret used to sign approvals. At least 16 characters. |
   | `OPENAI_VECTOR_STORE_ID` | Optional. Normally leave it empty: the next step saves the store's ID for you. |
   | `LANGSMITH_TRACING` | Optional. Set it to `true` to show the agent's steps in LangSmith. Leave the line commented out to keep tracing off. |
   | `LANGSMITH_API_KEY` | Optional. Your LangSmith key, only if you turn tracing on. |
   | `LANGSMITH_PROJECT` | Optional. The LangSmith project the traces go to, for example `gw-integration-assistant`. |
   | `LANGSMITH_ENDPOINT` | Optional. For a LangSmith account on the EU site use `https://eu.api.smith.langchain.com`. Leave it out for the US site. |

   Tracing is off by default. If you turn it on, the prompts, claims and documents are sent to LangSmith, so only use it with the course's fictional data.

3. Create the document store in OpenAI. Run this once:

   ```
   uv run python -m assistant.openai_store sync
   ```

   It uploads the trainer's documents and saves the store's ID in a private file that Git ignores. Run it again if the store expires (OpenAI deletes a store after 30 days without use). The app tells you plainly when that happens.

   ```
   uv run python -m assistant.openai_store status    # show the store's name, files and size
   uv run python -m assistant.openai_store delete    # remove the store (you type its ID to confirm)
   ```

   This only ever touches the project's own store.

## Run the demo

```
uv run python -m ui.launch
```

This starts the mock API, opens the page in your browser, and stops the API when you press Ctrl+C. The app is only reachable from this computer.

## Tests

```
uv run pytest                                  # all tests; none of them call OpenAI
uv run ruff check .                            # lint
uv run python -m evaluation.run --no-ai        # golden set, only the cases that need no model (free)
uv run python -m evaluation.run                # the whole golden set with the real model (uses your key; costs a little)
```

The golden set has 22 cases. Each one runs against a fresh copy of the real app and prints PASS or FAIL against the requirements: documentation answers scoped to the release (R1), claims from the mock data (R2), deterministic validation (R3), and approval with idempotency (R4).

## Project layout

| Folder | What is in it |
| --- | --- |
| `assistant/` | The agent, the document search, cited answers, claim summaries, activity drafts, and the vector store set-up. |
| `contracts/` | The training schema, the validation rules, and the release rules. |
| `data/` | The trainer's fictional claims, activity example, glossary and documentation. Used exactly as supplied. |
| `data_pack/` | Loaders for the files in `data/`. |
| `evaluation/` | The golden-set runner. |
| `mcp_server/` | The MCP server, the only doorway to the mock API. |
| `mock_api/` | The fake ClaimCenter REST API. |
| `tests/` | The automatic tests and the golden cases. |
| `ui/` | The Streamlit page and the command that starts the demo. |
