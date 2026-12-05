"""extractors.py — PASTEL-архитектура: InstructABSA (ATE) + дообученная PAOTE (OTE)."""
import os
import re
import sys
from dotenv import load_dotenv
load_dotenv("api.env")

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM
from peft import PeftModel
import torch

# ======================= ATE: InstructABSA (без изменений) =======================
ATE_MODEL_NAME = os.getenv(
    "ATE_MODEL",
    "kevinscaria/ate_tk-instruct-base-def-pos-neg-neut-combined",
)
_ate_tokenizer = None
_ate_model = None

ATE_PROMPT = """Definition: The output will be the aspects (both implicit and explicit) which have an associated opinion that are extracted from the input text. In cases where there are no aspects the output should be noaspectterm.
Positive example 1-
input: I charge it at night and skip taking the cord with me because of the good battery life.
output: battery life
Positive example 2-
input: I even got my teenage son one, because of the features that it offers, like, iChat, Photobooth, garage band and more!.
output: features, iChat, Photobooth, garage band
Negative example 1-
input: Speaking of the browser, it too has problems.
output: browser
Negative example 2-
input: The keyboard is too slick.
output: keyboard
Neutral example 1-
input: I took it back for an Asus and same thing- blue screen which required me to remove the battery to reset.
output: battery
Neutral example 2-
input: Nightly my computer defrags itself and runs a virus scan.
output: virus scan
Now complete the following example-
input: {sentence}
output:"""


def _load_ate():
    global _ate_tokenizer, _ate_model
    if _ate_model is None:
        print(f"[ATE] loading {ATE_MODEL_NAME} ...", file=sys.stderr)
        _ate_tokenizer = AutoTokenizer.from_pretrained(ATE_MODEL_NAME)
        _ate_model = AutoModelForSeq2SeqLM.from_pretrained(
            ATE_MODEL_NAME,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        _ate_model.eval()
        print("[ATE] ready", file=sys.stderr)
    return _ate_tokenizer, _ate_model


def _clean_terms(text: str):
    t = text.strip()
    t = re.sub(r"```.*?```", "", t, flags=re.S)
    t = re.sub(r"^(output|answer|aspects?)\s*[:\-]\s*", "", t, flags=re.I)
    t = t.strip().strip('"').strip("'").lower()
    if not t or t in ("noaspectterm", "none", "null", ""):
        return []
    out = []
    for x in re.split(r"[,;\n]", t):
        x = x.strip().strip('"').strip("'").strip(".").strip()
        if x and x not in ("noaspectterm", "none", "null"):
            out.append(x)
    return out


def extract_aspects(sentence: str):
    tokenizer, model = _load_ate()
    prompt = ATE_PROMPT.format(sentence=sentence)
    inputs = tokenizer([prompt], return_tensors="pt", truncation=True,
                       max_length=512).to(model.device)
    with torch.no_grad():
        outputs = model.generate(inputs.input_ids, max_new_tokens=96,
                                 do_sample=False)
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return _dedup(_clean_terms(decoded))


# ======================= PAOTE: дообученная Llama (LoRA) =======================
PAOTE_BASE_MODEL = os.getenv("PAOTE_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
PAOTE_ADAPTER = os.getenv("PAOTE_ADAPTER", "/content/drive/MyDrive/paote_model")#"./paote_model")

_paote_tokenizer = None
_paote_model = None

# Промпт должен совпадать с тем, на котором обучали (prepare_paote_data.py)
PAOTE_PROMPT_TEMPLATE = """Task: Extract all opinion phrases contributing to a {polarity} sentiment from the given sentence.
Instructions:
1. Identify all the phrases responsible for the {polarity} sentiment in the sentence.
2. Do not explain the output.
3. Provide only the extracted phrases in the output.
Input: {sentence}
Output: """

_POLARITIES = ["positive", "negative", "neutral"]
_POL_MAP = {"positive": "pos", "negative": "neg", "neutral": "neu"}

def _load_paote():
    import os
    os.makedirs("./offload_dir", exist_ok=True)

    global _paote_tokenizer, _paote_model
    if _paote_model is None:
        print(f"[PAOTE] loading {PAOTE_BASE_MODEL} + adapter {PAOTE_ADAPTER} ...",
              file=sys.stderr)
        _paote_tokenizer = AutoTokenizer.from_pretrained(PAOTE_BASE_MODEL)
        if _paote_tokenizer.pad_token is None:
            _paote_tokenizer.pad_token = _paote_tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            PAOTE_BASE_MODEL,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
            device_map="auto" if torch.cuda.is_available() else None,
            offload_folder="./offload_dir",   # ключевой параметр
        )

        _paote_model = PeftModel.from_pretrained(base, PAOTE_ADAPTER, offload_folder="./offload_dir")
        _paote_model.eval()
        print("[PAOTE] ready", file=sys.stderr)
    return _paote_tokenizer, _paote_model


def _parse_paote_output(decoded: str):
    """Парсит вывод модели: 'op1, op2' -> список мнений. 'none' -> []."""
    t = decoded.strip()
    # обрезаем возможные хвосты после eos / переноса строки
    t = t.split("\n")[0].strip()
    t = t.strip().strip('"').strip("'").strip()
    if not t or t.lower() in ("none", "no", "null", ""):
        return []
    out = []
    for x in re.split(r"[,;]", t):
        x = x.strip().strip('"').strip("'").strip(".").strip()
        if x and x.lower() not in ("none", "null"):
            out.append(x)
    return out


def extract_opinion_pairs(sentence: str):
    """PAOTE-ветка: возвращает список (opinion, polarity).
    Делает три запроса — по одному на каждую полярность (pos/neg/neu)."""
    tokenizer, model = _load_paote()
    pairs = []
    for pol in _POLARITIES:
        prompt = PAOTE_PROMPT_TEMPLATE.format(polarity=pol, sentence=sentence)
        messages = [{"role": "user", "content": prompt}]
        formatted_prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(formatted_prompt, return_tensors="pt", truncation=True, max_length=512)
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        # берём только новые токены (без промпта)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        for op in _parse_paote_output(decoded):
            pairs.append((op, _POL_MAP[pol]))
    return _dedup(pairs)


# ======================= утилита =======================
def _dedup(seq):
    seen, out = set(), []
    for x in seq:
        k = x if isinstance(x, str) else tuple(x)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out