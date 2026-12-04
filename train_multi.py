
import glob
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from utils import normalize

SEED = 42
MAX_PER_SOURCE = 6000          # stops one big dataset (e.g. email) from swamping the others
EXTRA_WEIGHT = 3.0             # small hand-made "extra_*" files count this many times more
DATA = "data"


# ---------------------------------------------------------------- loading
def load_sources():
    sources = {}

    p = f"{DATA}/spam.csv"
    if os.path.exists(p):
        d = pd.read_csv(p, encoding="latin1")[["v1", "v2"]]
        d.columns = ["label", "text"]
        sources["sms"] = d

    p = f"{DATA}/enron_spam_data.csv"
    if os.path.exists(p):
        d = pd.read_csv(p)
        d["text"] = (d["Subject"].fillna("") + " . " + d["Message"].fillna("")).str.slice(0, 3000)
        d["label"] = d["Spam/Ham"]
        sources["email_enron"] = d[["text", "label"]]

    for p in sorted(glob.glob(f"{DATA}/extra_*.csv")):
        name = os.path.splitext(os.path.basename(p))[0]
        sources[name] = pd.read_csv(p)[["text", "label"]]

    clean = {}
    for name, d in sources.items():
        d = d.dropna(subset=["text", "label"]).copy()
        d["text"] = d["text"].astype(str)
        d = d[d["text"].str.strip().str.len() > 5]
        d["target"] = d["label"].astype(str).str.lower().isin(["spam", "1", "true"]).astype(int)
        d = d.drop_duplicates("text")
        if len(d) > MAX_PER_SOURCE:
            d = d.sample(MAX_PER_SOURCE, random_state=SEED)
        d["source"] = name
        d["weight"] = EXTRA_WEIGHT if name.startswith("extra_") else 1.0
        clean[name] = d[["text", "target", "source", "weight"]].reset_index(drop=True)
        print(f"  {name:16s} rows={len(d):5d}  spam={d.target.mean():.1%}")
    return clean


# ---------------------------------------------------------------- model
def make_model():
    features = FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2),
                                 min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5),
                                 min_df=3, sublinear_tf=True, max_features=150_000)),
    ])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=10)
    return Pipeline([("features", features), ("clf", clf)])


def fit(model, d):
    return model.fit(d["text"], d["target"], clf__sample_weight=d["weight"].values)


def metrics(model, d):
    p = model.predict(d["text"])
    return dict(precision=precision_score(d.target, p), recall=recall_score(d.target, p),
                f1=f1_score(d.target, p), n=len(d), spam=int(d.target.sum()))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    print("Loading data:")
    sources = load_sources()
    if not sources:
        raise SystemExit("No data found in ./data  (see the docstring at the top of this file)")

    both = {n: d for n, d in sources.items() if d.target.nunique() == 2}   # have spam AND ham

    # 1) Split every source, train on all training parts together
    train_parts, test_parts = [], {}
    for name, d in sources.items():
        strat = d.target if d.target.nunique() == 2 and d.target.value_counts().min() >= 2 else None
        tr, te = train_test_split(d, test_size=0.2, random_state=SEED, stratify=strat)
        train_parts.append(tr)
        if name in both:
            test_parts[name] = te
    train = pd.concat(train_parts, ignore_index=True)
    model = fit(make_model(), train)

    rows = []
    print("\n=== Combined model, tested on each kind of message (held-out data) ===")
    for name, te in test_parts.items():
        m = metrics(model, te); rows.append({"test": name, "setting": "combined", **m})
        print(f"  {name:16s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}  (n={m['n']}, spam={m['spam']})")

    # 2) The real test of "works on any kind": train WITHOUT a source, test on it
    if len(both) >= 2:
        print("\n=== Leave-one-source-out: model has NEVER seen this kind of message ===")
        for name in both:
            tr = pd.concat([p for p in train_parts if p.source.iloc[0] != name], ignore_index=True)
            m = metrics(fit(make_model(), tr), test_parts[name])
            rows.append({"test": name, "setting": "never_seen", **m})
            print(f"  {name:16s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")

    pd.DataFrame(rows).to_csv("report.csv", index=False)
    joblib.dump(model, "model.pkl")
    print("\nSaved model.pkl and report.csv")

    # # 3) Quick sanity probes (examples written by hand, NOT from the datasets)
    # probes = {
    #     "SMS prize spam": "WINNER!! You have won a £1000 prize, call 09061701461 now",
    #     "SMS normal": "are we still meeting at 6?",
    #     "Phishing email": "URGENT: Your account has been suspended. Verify your identity within 24 hours or it will be closed. Click here to confirm your password: http://secure-login-verify.example.net/confirm",
    #     "Prize spam email": "Congratulations! You are our lucky winner. Claim your free $1,000,000 prize now, limited time offer, click the link below and enter your bank details.",
    #     "Legit HR email": "Hi team, the weekly sync has moved to Thursday 3pm. Please review the attached agenda and let me know if you have any questions. Thanks, Priya",
    #     "Gibberish": "jugv skhvkuzs kushhvioasovpazv",
    # }
    # print("\nSpam probability for hand-written examples:")
    # for k, v in probes.items():
    #     print(f"  {model.predict_proba([v])[0][1]:.2f}  {k}")