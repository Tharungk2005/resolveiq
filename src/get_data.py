"""Step 1. Download the official complaint archive and make our working files.

Creates data/complaints.csv (50,000 random complaints with text, 2023 to 2026)
and     data/volume.csv     (monthly number of ALL complaints per category).
Run:    python src/get_data.py          (about 1.4 GB of downloads, once)
"""
import urllib.request
import zipfile

import pandas as pd

from config import CATEGORY, DATA, RAW, SEED, TEST_START

BASE = "https://files.consumerfinance.gov/f/documents/CCDB_Export_"
FILES = """21_August_2026 20_July_2026 19_June_2026 18_May_2026 17_April_2026 16_March_2026
15_January_2026_through_February_2026 14_November_2025_through_December_2025
13_September_2025_through_October_2025 12_July_2025_through_August_2025
11_May_2025_through_June_2025 10_March_2025_through_April_2025
9_January_2025_through_February_2025 8_November_2024_through_December_2024
7_August_2024_through_October_2024 6_April_2024_through_July_2024
5_September_2023_through_March_2024 4_November_2022_through_August_2023
3_May_2021_through_October_2022 2_May_2018_through_April_2021
1_December_2011_through_April_2018""".split()

COLUMNS = {
    "Complaint ID": "complaint_id", "Date received": "date_received", "Product": "product",
    "Sub-product": "sub_product", "Issue": "issue", "Consumer complaint narrative": "text",
    "Company": "company", "State": "state", "Tags": "tags",
    "Company response to consumer": "response", "Timely response?": "timely",
}
SAMPLE_SIZE = 50_000


def download(name):
    path = RAW / f"CCDB_Export_{name}.zip"
    if not path.exists():
        print("downloading", name)
        urllib.request.urlretrieve(f"{BASE}{name}.zip", path)
    return path


def main():
    volume, with_text, seen, total = [], [], set(), 0
    for name in FILES:
        with zipfile.ZipFile(download(name)) as z, z.open(z.namelist()[0]) as f:
            for part in pd.read_csv(f, usecols=list(COLUMNS), dtype=str, chunksize=200_000):
                part = part.rename(columns=COLUMNS)
                part["category"] = part["product"].map(CATEGORY)
                part = part.dropna(subset=["category"])
                month = part["date_received"].str[:7].rename("month")
                volume.append(part.groupby([month, "category"]).size())
                part = part[(part["date_received"] >= "2023-01-01") & (part["text"].str.len() >= 60)]
                # Many people send the same template letter. Keep one copy, so that the
                # same text can never be in both training and test data.
                key = part["text"].str.lower().str.replace(r"[^a-z]", "", regex=True).str[:300]
                part = part[~key.isin(seen) & ~key.duplicated()]
                total += len(key)
                seen.update(key)
                with_text.append(part)
        print("read", name)

    monthly = pd.concat(volume).groupby(level=[0, 1]).sum().rename("complaints")
    monthly.reset_index().to_csv(DATA / "volume.csv", index=False)

    df = pd.concat(with_text, ignore_index=True)
    print("complaints with text since 2023:", total)
    print("after removing copied texts:     ", len(df))
    df = df.sample(SAMPLE_SIZE, random_state=SEED).sort_values("date_received")
    df.drop(columns="product").to_csv(DATA / "complaints.csv", index=False)
    print("saved", len(df), "rows to data/complaints.csv")
    # a smaller file for the demo, only from the test period
    demo = df[(df["date_received"] >= TEST_START) & df["response"].str.startswith("Closed")].sample(5000, random_state=SEED)
    demo = demo[["complaint_id", "date_received", "category", "issue", "text", "response"]]
    demo.sort_values("date_received").to_csv(DATA / "demo_complaints.csv", index=False)


if __name__ == "__main__":
    main()
