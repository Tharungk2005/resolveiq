# ResolveIQ

An assistant for a bank's complaints team. It sorts each complaint, estimates the chance that it ends with money back, finds the right bank policy and drafts a reply. **A person approves every reply.**

![The app](reports/app.png)

## What it does

| Step | Method | Result on unseen 2026 data |
|---|---|---|
| Sort into 8 categories | TF-IDF + logistic regression | 83.5% accuracy, 0.82 macro F1 (always guessing the largest category: 28.8%) |
| Predict money back (only 8% of cases) | XGBoost, explained with SHAP | ROC-AUC 0.81. Flagging 23% of complaints finds 63% of the money-back cases |
| Forecast next month's volume | SARIMA | 5.8% average error over 12 months (repeating last month's value: 6.9%) |
| Find the right policy | BGE embeddings + Chroma | the right section is in the top 4 for 94% of 34 test questions |
| Draft the reply | LLM with the policies as context (RAG) | the key fact is in 91% of test replies (Qwen3-4B). Reading them shows that about 1 in 4 still has a mistake |
| Answer staff questions | Agent with 3 read-only tools | 9 of 10 test tasks right (Qwen3-4B) |

## Data

Real complaints from the [archive of the US Consumer Financial Protection Bureau](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/). Names and numbers were removed by the regulator.

- 738,197 complaints with text since 2023, 617,914 after removing copied letters
- a random sample of 50,000: 41,655 before 2026 for training, 8,345 from 2026 for testing
- monthly volumes of all complaints since 2011 for the forecast

The bank policies in `policies/` are **samples written for this project**.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac or Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py              # web app on http://localhost:8501
fastapi dev api.py                # API on http://localhost:8000/docs
```

The app works without any key and then uses a simple reply template. For LLM replies, copy `.env.example` to `.env` and add a key.
With Docker (API, web app and MySQL together): create `.env`, then `docker compose up --build`.

## Repeat the training

```bash
pip install -r requirements-train.txt
python src/get_data.py            # downloads 1.4 GB, once
python src/explore.py
python src/train_classifier.py
python src/train_bert.py          # slow without a GPU
python src/train_relief.py
python src/forecast.py
python src/evaluate.py search     # then: replies, agent (these need an LLM)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Decisions

- **Split by time.** Training uses the past, testing uses 2026, as in real use.
- **No leakage.** The bank's response is known only later, so it is never an input.
- **Copied letters removed.** One in six texts was a copy. The same text in training and test would inflate the scores.
- **TF-IDF or DistilBERT?** On the same 8,000 rows, TF-IDF reached 81.6% and a fine-tuned DistilBERT (first 128 tokens, 2 epochs) 79.4%, while being over 100 times slower. The simple model stays.
- **The agent can only read.** Approving is not a tool, so it cannot send anything.

## Limits

- US data and sample policies. A real bank needs its own.
- The money-back model finds likely cases. It does not decide who deserves a refund.
- The reply test set is small (38 cases). Its key-fact check looks for one phrase per answer, so it is kinder than a human reader. That is why a person approves every reply.
- Complaint text comes only from people who agreed to publish it.

## Structure

```text
app.py            web app (Streamlit)        src/features.py    inputs of the relief model
api.py            REST API (FastAPI)         src/rag.py         policy search
src/assistant.py  the full pipeline          src/agent.py       staff assistant
src/db.py         MySQL or SQLite            src/evaluate.py    all measurements
src/get_data.py, explore.py, train_*.py, forecast.py            data and models
tests/            automatic tests            .github/workflows  CI
```

## Author

A Tharun Guru Karthic
