import ast, string

def _span(tokens, idx_list):
    return " ".join(tokens[i] for i in idx_list)

def parse_triplet_line(line: str):
    line = line.strip()
    if not line or "####" not in line:
        return None
    sentence, triplets_str = line.split("####", 1)
    tokens = sentence.split()
    try:
        raw = ast.literal_eval(triplets_str)
    except (SyntaxError, ValueError):
        return None

    triplets, aspects, opinions = [], [], []
    for asp_idx, op_idx, pol in raw:
        a, o = _span(tokens, asp_idx), _span(tokens, op_idx)
        if not a or not o:
            continue
        triplets.append((a, o, pol.lower()))
        if a not in aspects: aspects.append(a)
        if o not in opinions: opinions.append(o)
    return {"sentence": " ".join(tokens), "triplets": triplets,
            "aspects": aspects, "opinions": opinions}

def load_triplets(path: str):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = parse_triplet_line(line)
            if rec: out.append(rec)
    return out

def normalize(s: str) -> str:
    s = " ".join(s.lower().split()).strip()
    return s.strip(string.punctuation + " ")