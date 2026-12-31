"""Step 3b. Fine-tune DistilBERT on the same task, to see whether it is worth the cost."""
import json
import time

import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

from config import CATEGORIES, MODELS, REPORTS, SEED
from data import load, time_split
from tracking import log_run
from train_classifier import BERT_ROWS, scores

NAME = "distilbert/distilbert-base-uncased"


def main():
    train, test = time_split(load())
    part = train.sample(BERT_ROWS, random_state=SEED)                       # same rows as tfidf_8k
    fit, val = train_test_split(part, test_size=0.1, random_state=SEED, stratify=part["category"])

    tok = AutoTokenizer.from_pretrained(NAME)

    def prepare(df):
        d = Dataset.from_dict({"text": df["text"].tolist(), "label": [CATEGORIES.index(c) for c in df["category"]]})
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True, remove_columns="text")

    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=len(CATEGORIES))
    args = TrainingArguments(
        output_dir=str(MODELS / "bert_runs"), num_train_epochs=2, learning_rate=3e-5, weight_decay=0.01,
        per_device_train_batch_size=16, per_device_eval_batch_size=64,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="f1_macro",
        save_total_limit=1, logging_steps=50, report_to="none", seed=SEED)
    trainer = Trainer(model=model, args=args, train_dataset=prepare(fit), eval_dataset=prepare(val),
                      processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                      compute_metrics=lambda p: scores(p.label_ids, np.argmax(p.predictions, axis=1)))
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60

    start = time.time()
    pred = np.argmax(trainer.predict(prepare(test)).predictions, axis=1)
    ms = (time.time() - start) / len(test) * 1000
    result = scores(test["category"], [CATEGORIES[i] for i in pred])
    result |= {"train_minutes": round(minutes, 1), "ms_per_complaint": round(ms, 1)}
    print(result)
    log_run("category", "distilbert_8k", {"model": NAME, "rows": BERT_ROWS}, result)
    (REPORTS / "category_bert.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
