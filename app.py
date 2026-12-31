"""Web app for the complaints team. Start with:  streamlit run app.py"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
st.set_page_config(page_title="ResolveIQ", layout="wide")

# On Streamlit Cloud the settings are in the app's Secrets box. Locally they are in the .env file.
try:
    for key, value in st.secrets.items():
        os.environ.setdefault(key, str(value))
except FileNotFoundError:
    pass

import agent
import assistant
import db
import llm
import rag
from config import REPORTS


@st.cache_resource
def start():
    db.setup()
    assistant.models()
    return True


start()

EXAMPLES = {
    "Write my own": "",
    "Overdraft fee": "I was charged a $35 overdraft fee on my checking account because my salary came one day late. "
                     "This never happened to me before. I called the bank and they refused to refund the fee.",
    "Card charge I did not make": "There are three charges of $212.40 on my credit card from a store I have never visited. "
                                  "I reported it two weeks ago, my card still works and nobody has answered me.",
    "Scam by transfer": "A man called and said he was from the bank's fraud team. He told me to send $900 with Zelle to "
                        "protect my money. It was a scam and the bank says it cannot help because I sent it myself.",
    "Debt that is not mine": "A collector calls me nine times a day about a debt of $1,130 that I already paid last year. "
                             "I have the receipt. They will not send me any proof of the debt.",
}

st.title("ResolveIQ")
st.caption("Helps a bank's complaints team sort, prioritise and answer complaints. A person approves every reply. "
           "The policies are samples written for this project.")
if not llm.ready():
    st.info("No LLM key is set, so replies use a simple template and the assistant tab is off.")

new_tab, cases_tab, ask_tab, insights_tab = st.tabs(["New complaint", "Cases", "Ask the assistant", "Insights"])

with new_tab:
    choice = st.selectbox("Start from an example", list(EXAMPLES))
    with st.form("complaint"):
        text = st.text_area("Complaint", EXAMPLES[choice], height=150)
        go = st.form_submit_button("Process complaint", type="primary")
    if go and len(text.strip()) < 20:
        st.warning("Please write at least 20 characters.")
    elif go:
        try:
            with st.spinner("Sorting, predicting, finding policies, writing ..."):
                r = assistant.process(text)
        except Exception as e:
            st.error(f"The reply could not be written: {type(e).__name__}. Check the LLM settings or try again.")
        else:
            a, b, c = st.columns(3)
            a.metric("Category", r["category"], f"{r['confidence']:.0%} sure", delta_color="off", delta_arrow="off")
            b.metric("Chance of money back", f"{r['relief_chance']:.0%}", "average is 8%", delta_color="off", delta_arrow="off")
            c.metric("Priority", r["priority"])
            st.write("**Main reasons for the chance:** " + "; ".join(r["reasons"]))
            left, right = st.columns(2)
            left.subheader("Draft reply")
            left.write(r["draft"].replace("$", "\\$"))
            if r["problems"]:
                left.error("Check before sending: " + ", ".join(r["problems"]))
            else:
                left.success("Passed the automatic checks")
            right.subheader("Policies used")
            for n, h in enumerate(r["policies"], 1):
                with right.expander(f"[{n}] {h['id'].split('#')[1]}  (match {h['score']})"):
                    st.write(h["text"].replace("$", "\\$"))
            st.info(f"Saved as case {r['case_id']}. Approve it in the Cases tab.")

with cases_tab:
    waiting = db.list_cases("waiting")
    st.subheader(f"Waiting for a decision: {len(waiting)}")
    for case in waiting:
        n = case["case_id"]
        with st.expander(f"Case {n}: {case['category']}, {case['priority']} priority"):
            st.write(case["text"].replace("$", "\\$"))
            reply = st.text_area("Reply (you can change it)", case["draft"], height=220, key=f"reply{n}")
            problems = assistant.check_reply(reply, source=case["text"] + " " + rag.by_ids(case["policies"].split("\n")))
            if problems:
                st.warning("Automatic checks: " + ", ".join(problems))
            staff = st.text_input("Your name", key=f"staff{n}")
            yes, no = st.columns(2)
            ok, stop = yes.button("Approve", key=f"yes{n}", type="primary"), no.button("Reject", key=f"no{n}")
            if (ok or stop) and len(staff.strip()) < 2:
                st.error("Enter your name first.")
            elif ok or stop:
                db.decide(n, "approved" if ok else "rejected", reply, staff.strip())
                st.rerun()
    done = db.list_cases("approved") + db.list_cases("rejected")
    if done:
        st.subheader("Decided")
        st.dataframe(pd.DataFrame(done)[["case_id", "category", "status", "staff", "decided_at", "final_reply"]], hide_index=True)

with ask_tab:
    st.write("Ask about policies, a saved case, or the complaint numbers. The assistant can only read, never send.")
    question = st.text_input("Question", placeholder="Which category gets money back most often?", disabled=not llm.ready())
    if st.button("Ask", disabled=not llm.ready()) and question:
        try:
            with st.spinner("Thinking ..."):
                reply, steps = agent.answer(question)
        except Exception as e:
            st.error(f"No answer: {type(e).__name__}. Check the LLM settings or try again.")
        else:
            st.write((reply or "").replace("$", "\\$"))
            st.caption("Tools used: " + (" → ".join(steps) if steps else "none"))

with insights_tab:
    f = json.loads((REPORTS / "forecast.json").read_text())
    a, b, c = st.columns(3)
    a.metric("Forecast for August 2026", f"{f['forecast']:,}", f"{f['low']:,} to {f['high']:,}", delta_color="off", delta_arrow="off")
    b.metric("Average forecast error", f"{f['scores'][f['best']]['mape']}%")
    c.metric("Error of last month's value", f"{f['scores']['naive']['mape']}%")
    st.subheader("All complaints per month")
    st.line_chart(pd.read_csv(REPORTS / "forecast.csv", parse_dates=["month"]).set_index("month"))
    st.subheader("Complaints by category (demo data)")
    st.dataframe(pd.DataFrame(db.category_stats()), hide_index=True)
    st.subheader("What pushes a complaint towards money back?")
    st.image(str(REPORTS / "relief_shap.png"), width=800)
