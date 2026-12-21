<img width="1774" height="887" alt="In-Context RAG banner" src="https://github.com/user-attachments/assets/9f26939c-847f-4445-b819-7af71192ec3f" />

# In-Context RAG Backend

**A FastAPI service that answers questions about training feedback by fetching only the relevant database rows and giving them to Gemini in one call.**

Text-to-SQL needs one model call to write the query and another to explain the result, and the query can be wrong. This service picks the rows with plain Python and SQL, so the model only has to read and answer.

## Features

- **Entity matching.** Finds trainer names and departments in the question and loads only their feedback, up to 150 rows.
- **Ambiguity check.** If "Arjun" matches two trainers, the prompt tells the model to ask which one, or to compare both.
- **Skips data it does not need.** Questions such as "how many trainers are there?" use counts only, with no feedback rows.
- **Follow-up questions.** Pronouns such as "her" are resolved to the last trainer named in the chat history.
- **Model fallback.** If Gemini returns a quota error, the request retries and then moves to the next model in the list.
- **Two caches.** Answers are kept for 3 minutes and reference lists for 30 seconds. If the database fails, the last known lists are used.

## How it works

```mermaid
graph TD
    Q[Question] --> G{Greeting?}
    G -->|Yes| A[Fixed reply]
    G -->|No| P[Resolve pronouns from history]
    P --> C{Answer cached?}
    C -->|Yes| A2[Cached answer]
    C -->|No| E[Match trainers and departments]
    E --> D[(SQL database)]
    D --> R[Relevant rows, up to 150]
    R --> L[Gemini, one call]
    L -->|Quota error| F[Next model in the list]
    F --> L
    L --> A3[Answer]
```

This is the context built for "how is Arjun doing?" on the sample database (shortened):

```text
Total Trainers in Database: 3
Total Student Feedback Records in Database: 5

STUDENT FEEDBACK RECORDS (dynamic context slice):
Date: 2026-12-01 | Trainer: Dr. Arjun Rao | Dept: IT | Rating: 3.0 | ... | Comment: Moves too quickly through labs
Date: 2026-11-18 | Trainer: Arjun D | Dept: Cloud | Rating: 5.0 | ... | Comment: Very engaging sessions

[SYSTEM ALERT: The query matched multiple trainers: 'Arjun D' (ID: 3), 'Dr. Arjun Rao' (ID: 2). Please ask the user to clarify ...]
```

## Results

Response times I noted during development, against the earlier version that used text-to-SQL. There is no benchmark script in this repo, so treat them as rough.

| Request | Earlier version | This version |
|---|---|---|
| New question | about 8.7 s | about 2.7 s |
| Repeated question or greeting | about 8.7 s | about 0.6 s |

The 0.6 seconds is deliberate. Instant replies felt artificial in the chat window, so the server waits until at least 600 ms have passed.

## Tech stack

Python, FastAPI, SQLAlchemy, MySQL or SQLite, Google Gemini through LlamaIndex

## How to run

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Shy4n7/In-Context-RAG.git
cd In-Context-RAG
pip install -r requirements.txt
cp .env.example .env
```

Add your key to `.env`. To try it without MySQL, delete the `DATABASE_URL` line and create a sample SQLite database:

```bash
python create_sample_db.py
```

Start the server:

```bash
python fastapi_rag.py
```

Ask a question:

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What do students say about Priya Sharma?"}'
```

Interactive API docs are at `http://localhost:8000/docs`.

To use your own MySQL database, set `DATABASE_URL` and create the tables shown in [`create_sample_db.py`](create_sample_db.py).

## Limitations

- **No access control.** `role` and `trainer_id` only separate cached answers. They do not limit what the model can see, and the API has no login. My [SQL-RAG](https://github.com/Shy4n7/SQL-RAG) project covers database-level access rules.
- Averages are worked out by the model from the rows it was given, so they can be wrong, especially when more than 150 rows match.
- Any message that starts with a greeting, such as "hi, how is Priya doing?", gets the fixed greeting reply.
- The caches live in memory, so they are lost on restart and not shared between workers.

## What I learned

- Retrieval does not always need embeddings. When the data is structured and the entities are known, name matching and a SQL filter are simpler and easier to check.
- Cutting a model call improved response time more than any other change.
- Word boundaries matter: without them, the department "IT" matches inside "criticize".
- Fallback lists go stale. Three of my four models had been shut down, and a missing model is not a quota error, so the chain would have failed exactly when it was needed.

## License

[MIT](LICENSE)
