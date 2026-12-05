import json, random, argparse, os
from data_io import load_triplets

_rng = random.Random(42)   # детерминированный down-sample

ATE_PROMPT = """Definition: Given a sentence, you must extract the explicit aspects \
which have an associated opinion. In cases where there are no aspects, \
the output should be none.
Positive Examples:
1. Input: I charge it at night and skip taking the cord with me because of the good battery life.
Output: battery life
2. Input: I even got my teenage son one, because of the features that it offers, like, iChat, Photobooth, garage band and more!.
Output: features, iChat, Photobooth, garage band
Negative Examples:
1. Input: Speaking of the browser, it too has problems.
Output: browser
2. Input: The keyboard is too slick.
Output: keyboard
Neutral Examples:
1. Input: I took it back for an Asus and same thing- blue screen which required me to remove the battery to reset.
Output: battery
2. Input: Nightly my computer defrags itself and runs a virus scan.
Output: virus scan
Now complete the following example:
Input: {sentence}
Output: """

PAOTE_TEMPLATE = """Task: Extract all opinion phrases contributing to a {polarity} sentiment \
from the given sentence.
Instructions:
1. Identify all the phrases responsible for the {polarity} sentiment in the sentence.
2. Do not explain the output.
3. Provide only the extracted phrases in the output.
Input: {sentence}
Output: """

POLARITIES = ["positive", "negative", "neutral"]
POL_MAP = {"pos": "positive", "neg": "negative", "neu": "neutral"}

def ate_example(rec):
    aspects = sorted({a for a, _, _ in rec["triplets"]})
    return {"task": "ATE",
            "prompt": ATE_PROMPT.format(sentence=rec["sentence"]),
            "completion": ", ".join(aspects) if aspects else "none"}

def paote_examples(rec):
    by_pol = {p: [] for p in POLARITIES}
    for _, o, pol in rec["triplets"]:
        key = POL_MAP.get(pol.lower())
        if key is None: continue
        by_pol[key].append(o)

    out = []
    for p in POLARITIES:
        if by_pol[p]:
            out.append({"task": "PAOTE",
                        "prompt": PAOTE_TEMPLATE.format(polarity=p, sentence=rec["sentence"]),
                        "completion": ", ".join(sorted(set(by_pol[p])))})
        else:
            # 50% шанс включить «none» — против доминирования негативных примеров
            if _rng.random() < 0.5:
                out.append({"task": "PAOTE",
                            "prompt": PAOTE_TEMPLATE.format(polarity=p, sentence=rec["sentence"]),
                            "completion": "none"})
    return out

def write_jsonl(examples, path):
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["14res", "14lap", "15res", "16res"],
                    choices=["14lap", "14res", "15res", "16res"])
    ap.add_argument("--root", default="ASTE-Data-V2-EMNLP2020")
    ap.add_argument("--out", default="sft_data")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ate, paote = [], []
    for ds in args.datasets:
        for split in ("train", "dev"):
            recs = load_triplets(os.path.join(args.root, ds, f"{split}_triplets.txt"))
            ate += [ate_example(r) for r in recs]
            paote += [ex for r in recs for ex in paote_examples(r)]
        print(f"[{ds}] загружен")
    print(f"ATE: {len(ate)} записей, PAOTE: {len(paote)} записей")
    random.Random(42).shuffle(ate); random.Random(42).shuffle(paote)
    n_train_ate = int(0.9 * len(ate)); n_train_pa = int(0.9 * len(paote))
    write_jsonl(ate[:n_train_ate],  f"{args.out}/ate_train.jsonl")
    write_jsonl(ate[n_train_ate:],  f"{args.out}/ate_valid.jsonl")
    write_jsonl(paote[:n_train_pa], f"{args.out}/paote_train.jsonl")
    write_jsonl(paote[n_train_pa:], f"{args.out}/paote_valid.jsonl")
    print(f"Файлы в {args.out}/: ate_*.jsonl, paote_*.jsonl")