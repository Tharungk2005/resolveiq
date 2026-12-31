"""Step 7. Measure search, replies and the assistant.

python src/evaluate.py search      no LLM needed
python src/evaluate.py replies     needs the LLM settings
python src/evaluate.py agent       needs the LLM settings
"""
import json
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import REPORTS
from golden import AGENT_TASKS, NOT_COVERED, POLICY_QUESTIONS


def save(name, result):
    (REPORTS / f"eval_{name}.json").write_text(json.dumps(result, indent=2))


def share(values):
    return round(float(np.mean(list(values))), 2)


def search_scores():
    import rag
    from data import load, time_split
    sections = rag.load_sections()
    ids = [s["id"] for s in sections]
    words = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    bm25 = BM25Okapi([words(s["text"]) for s in sections])

    old = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    old_vectors = old.encode([s["text"] for s in sections], normalize_embeddings=True)
    by_old_model = lambda q: [ids[i] for i in np.argsort(-(old_vectors @ old.encode(q, normalize_embeddings=True)))]
    by_meaning = lambda q: [h["id"] for h in rag.search(q, len(ids))]
    by_words = lambda q: [ids[i] for i in np.argsort(-bm25.get_scores(words(q)), kind="stable")]

    def hybrid(q):                          # reciprocal rank fusion of both lists
        points = dict.fromkeys(ids, 0)
        for order in (by_meaning(q), by_words(q)):
            for rank, i in enumerate(order, 1):
                points[i] += 1 / (60 + rank)
        return sorted(points, key=points.get, reverse=True)

    result = {"questions": len(POLICY_QUESTIONS)}
    for name, method in {"keywords (BM25)": by_words, "MiniLM": by_old_model, "BGE small": by_meaning, "BGE + BM25": hybrid}.items():
        ranks = [method(q).index(want) + 1 for q, want, _ in POLICY_QUESTIONS]
        result[name] = {"hit_at_1": share(r == 1 for r in ranks), "hit_at_4": share(r <= 4 for r in ranks),
                        "mrr": share(1 / r for r in ranks)}
        print(f"{name:18s}", result[name])
    save("search", result)

    # The relief model was trained with the true category. In the app it gets the predicted one.
    import assistant
    from sklearn.metrics import roc_auc_score
    from features import make_features
    _, test = time_split(load())
    test = test[test["response"].str.startswith("Closed")]
    y = test["response"].eq("Closed with monetary relief")
    category, relief, threshold, _ = assistant.models()
    p = relief.predict_proba(make_features(test.assign(category=category.predict(test["text"]))))[:, 1]
    full = {"roc_auc": round(roc_auc_score(y, p), 3), "flagged": round(float((p >= threshold).mean()), 3),
            "recall": round(float((p >= threshold)[y].mean()), 3), "precision": round(float(y[p >= threshold].mean()), 3)}
    print("relief with predicted category", full)
    save("relief_in_app", full)


def reply_scores():
    import assistant
    import rag
    rows = []
    for text, want, fact in POLICY_QUESTIONS + [(t, None, "specialist") for t in NOT_COVERED]:
        category, _ = assistant.sort_complaint(text)
        hits = rag.search(text)
        reply = assistant.write_reply(text, category, hits)
        problems = assistant.check_reply(reply, len(hits), assistant.source_text(text, hits))
        if want is None:                    # no policy to name here
            problems = [p for p in problems if p != "names no policy"]
        rows.append({"complaint": text, "covered": want is not None,
                     "policy_found": want is None or want in [h["id"] for h in hits],
                     "has_fact": fact.lower() in reply.lower(), "problems": ", ".join(problems), "reply": reply})
        print(len(rows), rows[-1]["policy_found"], rows[-1]["has_fact"], rows[-1]["problems"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "eval_replies.csv", index=False)
    known = df[df["covered"]]
    result = {"llm": os.environ["LLM_MODEL"], "replies": len(df),
              "right_policy_found": round(known["policy_found"].mean(), 2),
              "contains_the_key_fact": round(known["has_fact"].mean(), 2),
              "key_fact_when_policy_found": round(known.loc[known["policy_found"], "has_fact"].mean(), 2),
              "passes_all_checks": round((df["problems"] == "").mean(), 2),
              "not_covered_sent_to_specialist": round(df.loc[~df["covered"], "has_fact"].mean(), 2)}
    print(json.dumps(result, indent=2))
    save("replies", result)


def agent_scores():
    os.environ["SQLITE_FILE"] = os.path.join(tempfile.mkdtemp(), "eval.db")
    import agent
    import assistant
    import db
    db.setup()
    assistant.process("I was charged a $35 overdraft fee and the bank refuses to refund the fee.")
    debt = next(s["complaints"] for s in db.category_stats() if s["category"] == "Debt collection")
    top = max(db.category_stats(), key=lambda s: s["percent_money_back"])["category"]
    special = {"TOP_CATEGORY": top, "DEBT_COUNT": str(debt), "PRIORITY": db.get_case(1)["priority"]}
    rows = []
    for question, tool, text in AGENT_TASKS:
        reply, steps = agent.answer(question)
        used = [s.split("(")[0] for s in steps]
        rows.append({"question": question, "right_tool": tool in used if tool else True,
                     "right_answer": special.get(text, text).lower() in (reply or "").lower().replace(",", ""),
                     "tools": " > ".join(steps), "answer": reply})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "eval_agent.csv", index=False)
    result = {"llm": os.environ["LLM_MODEL"], "tasks": len(df), "right_tool": round(df["right_tool"].mean(), 2),
              "right_answer": round(df["right_answer"].mean(), 2), "still_waiting": db.get_case(1)["status"] == "waiting"}
    print(json.dumps(result, indent=2))
    save("agent", result)


if __name__ == "__main__":
    {"search": search_scores, "replies": reply_scores, "agent": agent_scores}[sys.argv[1]]()
