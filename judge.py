# judge.py (смягчённая версия)
import os, re, sys, time
from dotenv import load_dotenv
load_dotenv("api.env")
from openai import OpenAI

_client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")
MODEL = os.getenv("JUDGE_MODEL", "deepseek-chat")
STRICT = os.getenv("STRICT_JUDGE", "0") == "1"
_fallbacks = 0

# Few-shot примеры: добавили пограничный кейс, где мнение не является прямым прилагательным, но ответ должен быть yes
FEW_SHOT = """
Input Sentence: "The Alfredo sauce was decent, the salad was okay, and the dessert options were quite limited."
Query: Verify if the sentence expresses a "positive" sentiment toward "Alfredo sauce" solely based on the use of the opinion "decent".
Reasoning: The aspect Alfredo sauce is described by decent, which conveys a positive sentiment. The opinion correctly modifies the aspect with the right polarity. Output: yes

Query: Verify if the sentence expresses a "positive" sentiment toward "salad" solely based on the use of the opinion term "decent".
Reasoning: The salad is described as okay, not decent. The mismatch in opinion makes this query invalid. Output: no

Query: Verify if the sentence expresses a "negative" sentiment toward "dessert options" solely based on the use of the opinion term "limited".
Reasoning: The aspect dessert options is described by limited, which suggests negative sentiment. The opinion correctly aligns. Output: yes

Query: Verify if the sentence expresses a "negative" sentiment toward "Alfredo sauce" solely based on the use of the opinion term "limited".
Reasoning: The opinion limited is incorrectly assigned to Alfredo sauce, which was described as decent. Output: no

Input Sentence: "The battery life is impressive, but the screen is awful."
Query: Verify if the sentence expresses a "negative" sentiment toward "screen" solely based on the use of the opinion term "awful".
Reasoning: The screen is described by awful, which is a clear negative sentiment, even though the sentence also contains a positive clause. The opinion correctly modifies the aspect. Output: yes

Input Sentence: "I love the pizza, though the service was a bit slow."
Query: Verify if the sentence expresses a "positive" sentiment toward "pizza" solely based on the use of the opinion term "love".
Reasoning: The pizza is the object of the verb love, which conveys strong positive sentiment. The opinion is not an adjective, but it still expresses the sentiment toward the aspect. Output: yes
"""

def build_candidates(aspects, opinion_pairs):
    return [(a, o, p) for a in aspects for (o, p) in opinion_pairs]

def _call(prompt, retries=3):
    last = None
    for attempt in range(retries):
        try:
            return _client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
        except Exception as e:
            last = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"API error: {last}")

def judge(sentence, triplet):
    global _fallbacks
    a, o, p = triplet
    # Смягчённый промпт: просим не отсекать кандидатов из-за грамматики или соседних клауз
    prompt = f"""You are an expert in aspect-based sentiment analysis.
Task: Determine if the candidate triplet is valid for the given sentence. Be slightly lenient: if the opinion clearly expresses the given polarity toward the given aspect, answer "yes" even if the opinion is not a perfect grammatical modifier (e.g., it is a verb, noun, or in a different clause). Only answer "no" if the opinion does not refer to the aspect at all, or if its polarity contradicts the candidate.

{FEW_SHOT}

Now evaluate:
Input Sentence: "{sentence}"
Query: Verify if the sentence expresses a "{p}" sentiment toward "{a}" solely based on the use of the opinion term "{o}".
Reasoning: First, identify the actual sentiment expressed by "{o}" toward "{a}" in the sentence. If the opinion is clearly linked to the aspect (even loosely) and the polarity matches, answer yes. If the opinion does not refer to the aspect, or the polarity is wrong, answer no.
Answer strictly "yes" or "no" as the first word, followed by one short sentence.
"""
    try:
        r = _call(prompt)
    except RuntimeError as e:
        if STRICT:
            raise
        _fallbacks += 1
        print(f"[judge fallback -> True] {e}", file=sys.stderr)
        return True  # fail-open

    ans = (r.choices[0].message.content or "").strip().lower()
    m = re.match(r"\W*(yes|no)\b", ans)
    if m:
        return m.group(1) == "yes"
    return "yes" in ans

def judge_stats():
    return {"fallbacks": _fallbacks}