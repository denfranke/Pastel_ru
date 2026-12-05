import argparse
import os
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv("api.env")

from data_io import load_triplets, normalize
from extractors import extract_aspects, extract_opinion_pairs
from judge import build_candidates, judge

ROOT = "ASTE-Data-V2-EMNLP2020"


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}


def evaluate_ate(records, max_samples=None):
    tp = fp = fn = 0
    for i, r in enumerate(tqdm(records, desc="ATE", leave=False)):
        if max_samples and i >= max_samples:
            break
        gold = {normalize(a) for a in r["aspects"]}
        pred = {normalize(a) for a in extract_aspects(r["sentence"])}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
    return _prf(tp, fp, fn)


def evaluate_ote(records, max_samples=None):
    tp = fp = fn = 0
    for i, r in enumerate(tqdm(records, desc="OTE", leave=False)):
        if max_samples and i >= max_samples:
            break
        gold = {(normalize(o), p) for (a, o, p) in r["triplets"]}
        pred = {(normalize(o), p) for (o, p) in extract_opinion_pairs(r["sentence"])}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
    return _prf(tp, fp, fn)


def evaluate_aste(records, max_samples=None, use_judge=True):
    tp = fp = fn = 0
    for i, r in enumerate(tqdm(records, desc="ASTE", leave=False)):
        if max_samples and i >= max_samples:
            break
        gold = {(normalize(a), normalize(o), p) for (a, o, p) in r["triplets"]}
        cands = build_candidates(
            extract_aspects(r["sentence"]),
            extract_opinion_pairs(r["sentence"]),
        )
        if use_judge:
            cands = [c for c in cands if judge(r["sentence"], c)]
        pred = {(normalize(a), normalize(o), p) for (a, o, p) in cands}
        tp += len(gold & pred); fp += len(pred - gold); fn += len(gold - pred)
    return _prf(tp, fp, fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True,
                    choices=["14lap", "14res", "15res", "16res"])
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--task", choices=["ate", "ote", "aste", "all"], default="all")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()

    test_path = os.path.join(args.root, args.dataset, "test_triplets.txt")
    recs = load_triplets(test_path)
    print(f"[{args.dataset}] Test set: {len(recs)} предложений")

    if args.task in ("ate", "all"):
        print("\nATE:", evaluate_ate(recs, args.max_samples))
    if args.task in ("ote", "all"):
        print("\nOTE:", evaluate_ote(recs, args.max_samples))
    if args.task in ("aste", "all"):
        print("\nASTE:", evaluate_aste(recs, args.max_samples, not args.no_judge))