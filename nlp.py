"""Module xử lý văn bản cho MyTravelHelper (model chạy local, CPU)."""
import re
import streamlit as st
from transformers import pipeline
import logging
logging.getLogger("streamlit.runtime.scriptrunner_utils.script_run_context").setLevel(logging.ERROR)

SENT = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"
NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
NER = "dslim/bert-base-NER"


@st.cache_resource(show_spinner="Đang tải model (lần đầu có thể mất vài phút)...")
def load(task, model):
    """Mỗi model chỉ được tải một lần cho cả phiên chạy."""
    return pipeline(task, model=model)


def sentiment(text):
    r = load("text-classification", SENT)(text, truncation=True)[0]
    return r["label"], float(r["score"])


def zero_shot(text, labels, multi=False, template=None):
    kw = {"hypothesis_template": template} if template else {}
    z = load("zero-shot-classification", NLI)(text, labels, multi_label=multi, **kw)
    return [(l, float(s)) for l, s in zip(z["labels"], z["scores"])]


def clause_sentiment(text):
    """Chấm cảm xúc từng mệnh đề bằng zero-shot (dùng lại model mDeBERTa đã nạp)."""
    return zero_shot(text, ["positive", "negative", "neutral"],
                     template="The sentiment of this sentence is {}.")[0]


ASPECT_LABELS = {
    "price": "price, cost or value for money",
    "service": "staff or service",
    "rooms": "room, bed or cleanliness",
    "food": "food or drinks",
}


def aspect_sentiment(text, aspects, thr=0.8):
    """Tách câu và mệnh đề (but/however), gán mỗi mệnh đề cho khía cạnh phù hợp nhất, rồi chấm cảm xúc."""
    labels = [ASPECT_LABELS.get(a, a) for a in aspects]
    back = {ASPECT_LABELS.get(a, a): a for a in aspects}
    clauses = re.split(r"(?<=[.!?])\s+|,?\s+\b(?:but|however|although)\b\s+|;", text.strip())
    out = {}
    for c in clauses:
        c = c.strip()
        if not c:
            continue
        top, score = zero_shot(c, labels)[0]      # chỉ lấy khía cạnh cao nhất
        if score >= thr:
            label, conf = clause_sentiment(c)
            out.setdefault(back[top], []).append(
                {"câu": c, "cảm xúc": label, "độ tin cậy": round(conf, 3)})
    return out

def intent(text, labels):
    return zero_shot(text, labels)[0]


def entities(text):
    res = load("token-classification", NER)(text, aggregation_strategy="simple")
    return [{"loại": e["entity_group"], "văn bản": e["word"], "score": round(float(e["score"]), 3)} for e in res]


def topics(text, labels, thr=0.5):
    return [(l, round(s, 3)) for l, s in zero_shot(text, labels, multi=True) if s >= thr]
