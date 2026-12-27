import os, re, json, io, html
import numpy as np
import pandas as pd
import streamlit as st

# ================= KONFIGURASI =================
def get_setting(key, default=None):
    """Membaca pengaturan dari Secrets Streamlit atau variabel lingkungan (Hugging Face Spaces)."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)

HF_REPO  = get_setting("HF_REPO", "USERNAME/skripsi-roberta-t5-cnn1d")   # repo model hasil notebook persiapan
HF_TOKEN = get_setting("HF_TOKEN")                                     # hanya perlu jika repo model private

NER_ENTITIES   = ["JOB_TITLE", "SKILL", "WORK_DURATION"]
ENTITY_TYPES   = ["JOB_TITLE", "COMPANY", "WORK_DURATION", "DEGREE",
                  "FIELD_OF_STUDY", "UNIVERSITY", "SKILL", "CERTIFICATION"]
ENTITY_CAP     = {"JOB_TITLE": 4, "SKILL": 15, "WORK_DURATION": 4}
TOP_K_TURNS    = 3
MAX_TURN_WORDS = 70
JD_MAX_WORDS   = 120
EMB_NAME       = "sentence-transformers/all-MiniLM-L6-v2"
MAX_IN, MAX_OUT, NUM_BEAMS = 640, 64, 4
MAX_SEQUENCE   = 200
MAX_BATCH      = 100                                                   # batas baris per upload CSV
KOLOM_WAJIB    = ["Role", "Resume", "Transcript", "Job_Description"]
DAFTAR_POSISI  = ["AI Researcher", "AR/VR Developer", "Blockchain Developer", "Business Analyst", "Cloud Architect",
                  "Cloud Engineer", "Content Writer", "Cybersecurity Analyst", "Data Analyst", "Data Engineer",
                  "Data Scientist", "Database Administrator", "DevOps Engineer", "Digital Marketing Specialist",
                  "E-commerce Specialist", "Full Stack Developer", "Game Developer", "Human Resources Specialist",
                  "Machine Learning Engineer", "Mobile App Developer", "Product Manager", "QA Engineer",
                  "Robotics Engineer", "Software Engineer", "UI Engineer", "UX Designer"]
POSISI_LAIN    = "Lainnya (ketik sendiri)"

st.set_page_config(page_title="CV Screening", page_icon="📄", layout="wide", initial_sidebar_state="expanded")


# ================= MEMUAT MODEL =================
@st.cache_resource(show_spinner="Mengunduh dan memuat model (hanya sekali, sekitar 1–3 menit) ...")
def load_models():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoModelForSeq2SeqLM
    from sentence_transformers import SentenceTransformer

    torch.set_grad_enabled(False)
    root = snapshot_download(repo_id=HF_REPO, token=HF_TOKEN)
    ner_dir, t5_dir, cnn_dir = (os.path.join(root, d) for d in ("roberta", "t5", "cnn"))

    ner_tok = AutoTokenizer.from_pretrained(ner_dir, add_prefix_space=True)
    ner_model = AutoModelForTokenClassification.from_pretrained(ner_dir).eval()
    t5_tok = AutoTokenizer.from_pretrained(t5_dir)
    t5_model = AutoModelForSeq2SeqLM.from_pretrained(t5_dir).eval()
    emb = SentenceTransformer(EMB_NAME, device="cpu")

    w = np.load(os.path.join(cnn_dir, "cnn_weights.npz"))
    with open(os.path.join(cnn_dir, "tokenizer.json")) as f:
        tok_cfg = json.loads(f.read())["config"]
    tok_cfg["word_index"] = json.loads(tok_cfg["word_index"])
    with open(os.path.join(cnn_dir, "config.json")) as f:
        cnn_cfg = json.load(f)

    return {"torch": torch, "ner_tok": ner_tok, "ner_model": ner_model,
            "id2label": {int(k): v for k, v in ner_model.config.id2label.items()},
            "t5_tok": t5_tok, "t5_model": t5_model, "emb": emb,
            "cnn": {k: w[k] for k in w.files}, "kernels": [int(k) for k in w["kernels"]],
            "tok_cfg": tok_cfg, "threshold": float(cnn_cfg["threshold"])}


# ================= TAHAP 1: NER RoBERTa =================
def word_spans(text):
    m = list(re.finditer(r"\w+|[^\w\s]", text))
    return [x.group() for x in m], [(x.start(), x.end()) for x in m]


def chunks(n, size=250, overlap=50):
    out, i = [], 0
    while True:
        out.append((i, min(i + size, n)))
        if i + size >= n:
            return out
        i += size - overlap


def ner_tags(words, M):
    tags = ["O"] * len(words)
    for a, b in chunks(len(words)):
        enc = M["ner_tok"](words[a:b], is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
        pred = M["ner_model"](**enc).logits.argmax(-1)[0].tolist()
        prev = None
        for t, w in enumerate(enc.word_ids()):
            if w is not None and w != prev:
                tags[a + w] = M["id2label"][pred[t]]
            prev = w
    return tags


def extract_entities(text, M):
    words, spans = word_spans(text)
    tags = ner_tags(words, M) if words else []
    ents, cur = {e: [] for e in ENTITY_TYPES}, None
    for (s, e), tg in zip(spans + [(0, 0)], tags + ["O"]):
        if cur and (tg == "O" or tg.startswith("B-") or tg[2:] != cur[0]):
            val = re.sub(r"\s+", " ", text[cur[1]:cur[2]]).strip(" ,;:|-")
            if cur[0] in ents and val and val.lower() not in [x.lower() for x in ents[cur[0]]]:
                ents[cur[0]].append(val)
            cur = None
        if tg.startswith("B-") or (tg.startswith("I-") and cur is None):
            cur = [tg[2:], s, e]
        elif tg.startswith("I-") and cur:
            cur[2] = e
    return ents


# ================= TAHAP 2: KONTEKS DAN T5 =================
def cut_words(s, n):
    w = re.sub(r"\s+", " ", str(s)).split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


def candidate_turns(transcript):
    out = []
    for t in re.split(r"\n\s*\n", str(transcript)):
        m = re.match(r"^([^:]{1,40}):\s*(.*)$", re.sub(r"\s+", " ", t).strip())
        if m and not m.group(1).lower().startswith("interviewer") and len(m.group(2).split()) >= 6:
            out.append("Candidate: " + m.group(2))
    return out


def top_turns(transcript, query, M):
    turns = candidate_turns(transcript)
    if not turns:
        return []
    e = M["emb"].encode([query] + turns, normalize_embeddings=True)
    best = sorted(np.argsort(-(e[1:] @ e[0]))[:TOP_K_TURNS])
    return [cut_words(turns[i], MAX_TURN_WORDS) for i in best]


def generate_reason(input_text, M):
    enc = M["t5_tok"]([input_text], max_length=MAX_IN, truncation=True, return_tensors="pt")
    ids = M["t5_model"].generate(**enc, max_new_tokens=MAX_OUT, num_beams=NUM_BEAMS, early_stopping=True)
    return M["t5_tok"].batch_decode(ids, skip_special_tokens=True)[0].strip()


# ================= TAHAP 3: CNN 1D =================
def keras_sequence(text, cfg):
    """Sama dengan Tokenizer Keras pada Tahap 3 (filter, huruf kecil, OOV, padding post)."""
    if cfg.get("lower", True):
        text = text.lower()
    split = cfg.get("split", " ")
    text = text.translate(str.maketrans({c: split for c in cfg.get("filters", "")}))
    wi, num_words = cfg["word_index"], cfg.get("num_words")
    oov = wi.get(cfg.get("oov_token")) if cfg.get("oov_token") else None
    seq = []
    for w in (x for x in text.split(split) if x):
        i = wi.get(w)
        if i is not None and not (num_words and i >= num_words):
            seq.append(i)
        elif oov is not None:
            seq.append(oov)
    seq = seq[:MAX_SEQUENCE]
    return np.array(seq + [0] * (MAX_SEQUENCE - len(seq)), dtype="int64")


def cnn_score(seq, M):
    """Inferensi CNN 1D dengan bobot hasil Tahap 3: Embedding, Conv1D 3/4/5, GlobalMaxPooling, Dense 64, Dense 1."""
    W = M["cnn"]
    x = W["embedding"][seq]                                   # (200, 128)
    pooled = []
    for k in M["kernels"]:
        ker, b = W[f"conv{k}_kernel"], W[f"conv{k}_bias"]     # (k, 128, 128), (128,)
        out = sum(x[i:len(x) - k + 1 + i] @ ker[i] for i in range(k)) + b
        pooled.append(np.maximum(out, 0).max(axis=0))
    h = np.maximum(np.concatenate(pooled) @ W["dense1_kernel"] + W["dense1_bias"], 0)
    z = float(h @ W["dense2_kernel"][:, 0] + W["dense2_bias"][0])
    return 1.0 / (1.0 + np.exp(-z))


# ================= MEMBACA FILE CV =================
def read_cv(uploaded):
    """Mengambil teks dari CV berformat PDF, DOCX, atau TXT."""
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def guess_name(cv_text):
    """Nama diambil dari baris pertama CV (nama bukan salah satu entitas NER)."""
    for line in cv_text.splitlines():
        line = re.sub(r"[#*_|]", "", line).strip()
        if line:
            return line[:60]
    return "-"


# ================= PIPELINE PER TAHAP =================
def tahap1(resume, M):
    """Tahap 1: ekstraksi delapan entitas dengan RoBERTa."""
    return extract_entities(str(resume).replace("**", ""), M)


def batasi(ents):
    """Mengambil entitas yang dipakai Tahap 2 dan 3, dengan batas jumlah yang sama seperti eksperimen."""
    return {k: list(ents.get(k, []))[:ENTITY_CAP[k]] for k in NER_ENTITIES}


def tahap2(role, ents, transcript, jd, M):
    """Tahap 2: menyusun konteks (entitas + Job Description + transkrip) lalu membangkitkan alasan dengan T5."""
    ents = batasi(ents)
    ner_text = " | ".join(f"{k}: {'; '.join(v)}" for k, v in ents.items() if v) or "(no entities found)"
    turns = top_turns(transcript, f"{role}. {cut_words(jd, 60)} {ner_text}", M)
    parts = [f"position: {role}", f"candidate: {ner_text}",
             f"job description: {cut_words(jd, JD_MAX_WORDS)}", "interview: " + " ".join(turns)]
    input_text = "explain hiring decision: " + " | ".join(parts)
    return {"turns": turns, "input_text": input_text, "reason": generate_reason(input_text, M)}


def tahap3(ents, reason, M):
    """Tahap 3: klasifikasi select/reject dengan CNN 1D dari SKILL, WORK_DURATION, dan alasan T5."""
    ents = batasi(ents)
    cnn_text = (f"skill: {'; '.join(ents['SKILL'])} | work_duration: {'; '.join(ents['WORK_DURATION'])}"
                f" {reason}").lower()
    score = cnn_score(keras_sequence(cnn_text, M["tok_cfg"]), M)
    return {"cnn_text": cnn_text, "score": score, "decision": "select" if score >= M["threshold"] else "reject"}


def run_pipeline(role, resume, transcript, jd, M):
    """Ketiga tahap sekaligus, dipakai untuk upload CSV."""
    all_ents = tahap1(resume, M)
    h2 = tahap2(role, all_ents, transcript, jd, M)
    h3 = tahap3(all_ents, h2["reason"], M)
    return {"all_ents": all_ents, **h2, **h3}


# ================= GAYA TAMPILAN =================
AKSEN = "#1f3fd1"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select { font-family: "Inter", sans-serif !important; }
.stApp { background: #f5f6f8; color: #1f2430; color-scheme: light; }
/* tetap terang walaupun browser memakai mode gelap */
.stTextInput input, .stTextArea textarea, .stSelectbox input, .stSelectbox [role="group"] * {
  color: #1f2430 !important; -webkit-text-fill-color: #1f2430; }
input::placeholder, textarea::placeholder { color: #9aa1ad !important; -webkit-text-fill-color: #9aa1ad; opacity: 1; }
.stSelectbox svg, [data-testid="stExpander"] svg { color: #6b7280 !important; fill: currentColor; }
[role="listbox"], [role="listbox"] [role="option"] { background: #fff !important; color: #1f2430 !important; }
[role="listbox"] [role="option"]:hover, [role="listbox"] [role="option"][data-focused] { background: #eef1ff !important; color: #1f3fd1 !important; }
[data-testid="stFileUploaderDropzone"] button { background: #fff !important; color: #374151 !important; border: 1px solid #e1e4ea !important; }
[data-testid="stFileUploaderDropzone"] button * { color: #374151 !important; }
[data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFile"] * { color: #374151 !important; }
[data-testid="stExpander"] details, [data-testid="stExpander"] summary { background: transparent !important; }
[data-testid="stExpanderDetails"], [data-testid="stExpanderDetails"] p, [data-testid="stExpanderDetails"] li { color: #374151 !important; }
.stCode pre, .stCode code { background: #f7f8fa !important; color: #374151 !important; }
[data-testid="stAlert"] p, [data-testid="stSpinner"] * { color: #1f2430 !important; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none; }
.block-container, [data-testid="stMainBlockContainer"] { padding: 1.6rem 2.6rem 2.4rem !important; max-width: 1400px; }

/* sidebar ikon */
section[data-testid="stSidebar"] { width: 84px !important; min-width: 84px !important; max-width: 84px !important;
  background: #fff; border-right: 1px solid #eceef2; }
section[data-testid="stSidebar"] > div { width: 84px !important; }
[data-testid="stSidebarContent"] { padding: 0 !important; }
[data-testid="stSidebarHeader"], [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarResizeHandle"] { display: none !important; }
[data-testid="stSidebarUserContent"] { padding: 22px 0 0 !important; display: flex; flex-direction: column; align-items: center; }
section[data-testid="stSidebar"] .stButton button { width: 46px; height: 46px; min-height: 46px; padding: 0; border-radius: 12px;
  border: none; background: transparent; color: #9aa1ad; margin: 0 auto 4px; display: flex; }
section[data-testid="stSidebar"] .stButton button:hover { background: #f3f4f7; color: #1f2430; }
section[data-testid="stSidebar"] .stButton button span[data-testid="stIconMaterial"] { font-size: 22px; }
section[data-testid="stSidebar"] [data-testid="stElementContainer"] { width: 100%; display: flex; justify-content: center; }
.sb-logo { width: 40px; height: 40px; border-radius: 11px; background: #1f3fd1; color: #fff; font-weight: 800; font-size: 14px;
  display: flex; align-items: center; justify-content: center; margin: 0 auto 22px; }
.sb-av { position: fixed; bottom: 22px; left: 25px; width: 34px; height: 34px; border-radius: 50%; background: #e8ebf2;
  color: #4b5563; font-weight: 700; font-size: 12px; display: flex; align-items: center; justify-content: center; }

/* kartu */
div[class*="st-key-kartu"] { background: #fff; border: 1px solid #eceef2 !important; border-radius: 16px !important;
  padding: 22px 26px !important; box-shadow: 0 1px 2px rgba(16,24,40,.04); margin-bottom: 6px; }
.ch { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; }
.ch-l { display: flex; align-items: center; gap: 10px; }
.ch-n { width: 24px; height: 24px; border-radius: 7px; background: #eef1ff; color: #1f3fd1; font-size: 12px; font-weight: 700;
  display: flex; align-items: center; justify-content: center; }
.ch-n.off { background: #f3f4f7; color: #9aa1ad; }
.ch-t { font-size: 15px; font-weight: 700; color: #1f2430; }
.ch-t.off { color: #9aa1ad; }
.tag { font-size: 11px; font-weight: 600; color: #6b7280; background: #f3f4f7; border-radius: 6px; padding: 3px 8px; }
.stt { font-size: 12px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
.stt:before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.stt.done { color: #16a34a; } .stt.wait { color: #b0b5bf; }

/* header dan stepper */
.judul { font-size: 24px; font-weight: 700; letter-spacing: -.01em; color: #1f2430; margin: 0; padding-top: 4px; }
.sub { color: #6b7280; font-size: 13px; margin-top: 2px; }
.steps { display: flex; align-items: center; justify-content: center; gap: 10px; padding-top: 8px; }
.sp { display: flex; align-items: center; gap: 8px; font-weight: 600; font-size: 13px; color: #9aa1ad; }
.sp i { width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-style: normal;
  font-size: 12px; background: #eceef2; color: #9aa1ad; }
.sp.done, .sp.on { color: #1f2430; } .sp.done i { background: #1f3fd1; color: #fff; }
.sp.on i { background: #fff; color: #1f3fd1; box-shadow: inset 0 0 0 2px #1f3fd1; }
.sep { width: 36px; height: 2px; background: #e1e4ea; border-radius: 2px; } .sep.done { background: #1f3fd1; }

/* widget */
[data-testid="stWidgetLabel"] p { font-size: 12px !important; font-weight: 600 !important; color: #6b7280 !important; }
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"], .stSelectbox [role="group"],
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  border-radius: 10px !important; border-color: #e1e4ea !important; background-color: #fff !important; }
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within,
.stSelectbox [role="group"]:focus-within, [data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within {
  border-color: #1f3fd1 !important; }
.stTextInput input, .stSelectbox input { font-size: 14px !important; }
textarea { font-size: 13px !important; line-height: 1.55 !important; color: #374151 !important; }
[data-testid="stFileUploaderDropzone"] { background: #fafbfc; border: 1px dashed #d5d9e0; border-radius: 10px; padding: 12px 14px; }
[data-testid="stFileUploaderDropzoneInstructions"], [data-testid="stFileUploaderDropzoneInstructions"] * { font-size: 12px !important; color: #9aa1ad; }
[data-testid="stFileUploaderDropzone"] button { min-height: 36px; border-radius: 9px; }
.stButton button, .stDownloadButton button { border-radius: 10px; font-weight: 600; min-height: 44px; }
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] { background: #eef1ff; color: #1f3fd1; border: none; }
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover { background: #1f3fd1; color: #fff; }
.stButton button[kind="secondary"], .stDownloadButton button[kind="secondary"] { background: #fff; border: 1px solid #e1e4ea; color: #374151; }
.stButton button[kind="secondary"]:hover { border-color: #1f3fd1; color: #1f3fd1; }
[data-testid="stExpander"] details { border: none; }
[data-testid="stExpander"] summary { padding: 4px 0; font-size: 12px; color: #9aa1ad; }
[data-testid="stExpander"] summary:hover { color: #1f3fd1; }
hr { margin: 6px 0 14px !important; border-color: #f1f2f5 !important; }

/* entitas */
.nmrow { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
.nmav { width: 36px; height: 36px; border-radius: 50%; background: #eef1ff; color: #1f3fd1; font-weight: 700;
  display: flex; align-items: center; justify-content: center; }
.nm { font-weight: 700; font-size: 15px; color: #1f2430; }
.eg { display: grid; grid-template-columns: 1fr 1fr; border: 1px solid #eceef2; border-radius: 12px; overflow: hidden; }
.ec { padding: 12px 16px; border-bottom: 1px solid #f1f2f5; display: grid; grid-template-columns: 118px 1fr; gap: 10px; align-items: start; }
.ec:nth-child(odd) { border-right: 1px solid #f1f2f5; }
.ec:nth-last-child(-n+2) { border-bottom: none; }
.ek { font-size: 11.5px; color: #9aa1ad; font-weight: 600; letter-spacing: .02em; padding-top: 3px; }
.ek.u { color: #1f3fd1; }
.chips { display: flex; flex-wrap: wrap; gap: 5px; }
.c { font-size: 12px; padding: 3px 9px; border-radius: 999px; background: #f3f4f7; color: #374151; font-weight: 500; }
.c.b { background: #eef1ff; color: #1f3fd1; }
.c.x { background: transparent; color: #9aa1ad; padding-left: 2px; }
.kosong { color: #c4c8cf; font-size: 12px; padding-top: 2px; }
.empty { border: 1px dashed #dfe2e8; border-radius: 12px; min-height: 270px; display: flex; flex-direction: column; align-items: center;
  justify-content: center; color: #b0b5bf; font-size: 13px; gap: 8px; background: #fcfcfd; }
.empty b { font-size: 26px; font-weight: 400; color: #d0d4db; }

/* alasan dan keputusan */
.reason { border-left: 3px solid #1f3fd1; background: #f7f8ff; border-radius: 8px; padding: 12px 16px; font-size: 15px;
  font-weight: 600; line-height: 1.45; color: #1f2430; }
.reason.off { border-left-color: #e1e4ea; background: #fafbfc; color: #b0b5bf; font-weight: 500; font-size: 13.5px; }
.verdict { display: flex; align-items: center; gap: 16px; }
.vi { width: 52px; height: 52px; border-radius: 14px; display: flex; align-items: center; justify-content: center; font-size: 26px; font-weight: 800; }
.vt { font-size: 30px; font-weight: 800; line-height: 1; letter-spacing: .01em; }
.vt.off { font-size: 15px; font-weight: 500; color: #b0b5bf; }
.score .sr { display: flex; justify-content: space-between; align-items: baseline; font-size: 12px; color: #6b7280; margin-bottom: 10px; }
.score .sr b { color: #1f2430; font-size: 20px; font-weight: 700; }
.bar { height: 8px; border-radius: 8px; background: #f0f1f4; position: relative; }
.fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 8px; }
.thr { position: absolute; top: -5px; bottom: -5px; width: 2px; background: #1f2430; border-radius: 2px; }
.ax { display: flex; justify-content: space-between; font-size: 11px; color: #b0b5bf; margin-top: 8px; position: relative; }
.thl { position: absolute; transform: translateX(-50%); color: #6b7280; font-weight: 600; }

/* ringkasan dan tentang */
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
.tile { background: #fff; border: 1px solid #eceef2; border-radius: 14px; padding: 16px 18px; }
.tile span { font-size: 12px; color: #6b7280; font-weight: 600; } .tile b { display: block; font-size: 24px; font-weight: 700; margin-top: 6px; color: #1f2430; }
.flow { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
.fl { border: 1px solid #eceef2; border-radius: 12px; padding: 16px 18px; }
.fl .tag { display: inline-block; margin-bottom: 10px; } .fl b { display: block; font-size: 14px; margin-bottom: 6px; color: #1f2430; }
.fl p { font-size: 12.5px; color: #6b7280; line-height: 1.55; margin: 0; }
.cols { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
.note { font-size: 12px; color: #9aa1ad; margin-top: 12px; }
</style>
""", unsafe_allow_html=True)


# ================= KOMPONEN =================
def esc(x):
    return html.escape(str(x))


def koma(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


def ke_list(teks):
    return [x.strip() for x in re.split(r"[;\n]", teks) if x.strip()]


def reset_kandidat():
    for k in ["t1", "t2", "t3", "nama", "role", "transcript", "ent_JOB_TITLE", "ent_SKILL", "ent_WORK_DURATION"]:
        st.session_state.pop(k, None)
    st.session_state["cv_key"] = st.session_state.get("cv_key", 0) + 1


def kepala(no, judul, model, status):
    off = " off" if status == "wait" else ""
    kanan = {"done": '<span class="stt done">Selesai</span>', "wait": '<span class="stt wait">Menunggu</span>'}.get(status, "")
    st.markdown(f'<div class="ch"><div class="ch-l"><span class="ch-n{off}">{no}</span><span class="ch-t{off}">{judul}</span>'
                f'<span class="tag">{model}</span></div>{kanan}</div>', unsafe_allow_html=True)


def stepper(S):
    selesai = ["t1" in S, "t2" in S, "t3" in S]
    isi = []
    for i, nama in enumerate(["Entitas", "Alasan", "Keputusan"]):
        aktif = not selesai[i] and (i == 0 or selesai[i - 1])
        kls = "done" if selesai[i] else ("on" if aktif else "")
        if i:
            isi.append(f'<span class="sep {"done" if selesai[i - 1] else ""}"></span>')
        isi.append(f'<span class="sp {kls}"><i>{"✓" if selesai[i] else i + 1}</i>{nama}</span>')
    return f'<div class="steps">{"".join(isi)}</div>'


def chips(vals, biru, maks):
    if not vals:
        return '<span class="kosong">—</span>'
    kls = "c b" if biru else "c"
    isi = "".join(f'<span class="{kls}">{esc(v)}</span>' for v in vals[:maks])
    if len(vals) > maks:
        isi += f'<span class="c x">+{len(vals) - maks}</span>'
    return f'<div class="chips">{isi}</div>'


def grid_entitas(nama, ents):
    dipakai = batasi(ents)
    urutan = [("JOB_TITLE", "COMPANY"), ("WORK_DURATION", "DEGREE"), ("SKILL", "FIELD_OF_STUDY"), ("CERTIFICATION", "UNIVERSITY")]
    sel = ""
    for pasangan in urutan:
        for k in pasangan:
            biru = k in NER_ENTITIES
            vals = dipakai[k] if biru else list(ents.get(k, []))
            sel += (f'<div class="ec"><div class="ek{" u" if biru else ""}">{k.replace("_", " ")}</div>'
                    f'{chips(vals, biru, 15 if biru else 8)}</div>')
    inisial = esc((nama or "?").strip()[:1].upper())
    st.markdown(f'<div class="nmrow"><div class="nmav">{inisial}</div><div class="nm">{esc(nama or "Kandidat")}</div></div>'
                f'<div class="eg">{sel}</div>', unsafe_allow_html=True)


def kotak_skor(score, thr, warna):
    p, t = max(0.0, min(1.0, score)) * 100, thr * 100
    return (f'<div class="score"><div class="sr"><span>Skor</span><b>{koma(score)}</b></div>'
            f'<div class="bar"><div class="fill" style="width:{p:.1f}%;background:{warna}"></div>'
            f'<div class="thr" style="left:{t:.1f}%"></div></div>'
            f'<div class="ax"><span>0</span><span class="thl" style="left:{t:.1f}%">Ambang {koma(thr)}</span><span>1</span></div></div>')


def ganti_hal(h):
    st.session_state["hal"] = h


# ================= SIDEBAR =================
S = st.session_state
S.setdefault("hal", "screening")
MENU = [("screening", ":material/description:", "Screening kandidat"),
        ("batch", ":material/table_chart:", "Banyak kandidat (CSV)"),
        ("tentang", ":material/info:", "Tentang model")]
st.markdown(f"<style>.st-key-nav_{S['hal']} button {{ background:#eef1ff !important; color:{AKSEN} !important; }}</style>",
            unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="sb-logo">CS</div>', unsafe_allow_html=True)
    for kode, ikon, nama in MENU:
        st.button("", icon=ikon, key=f"nav_{kode}", help=nama, on_click=ganti_hal, args=(kode,), type="tertiary")
    st.markdown('<div class="sb-av">HR</div>', unsafe_allow_html=True)

if HF_REPO.startswith("USERNAME/"):
    st.error("HF_REPO belum diatur. Isi nama repo model Hugging Face di Secrets atau variabel lingkungan.")
    st.stop()

M = load_models()

# ================= HALAMAN SCREENING =================
if S["hal"] == "screening":
    h1, h2, h3 = st.columns([1.3, 2, 1], vertical_alignment="center")
    h1.markdown('<div class="judul">Screening Kandidat</div>', unsafe_allow_html=True)
    h2.markdown(stepper(S), unsafe_allow_html=True)
    with h3:
        _, b = st.columns([1, 1.6])
        b.button("Kandidat baru", icon=":material/add:", on_click=reset_kandidat, width="stretch")

    # ---------- LANGKAH 1 ----------
    with st.container(key="kartu1"):
        kepala(1, "Screening CV", "RoBERTa", "done" if "t1" in S else "on")
        kiri, kanan = st.columns([1, 2.25], gap="large")
        with kiri:
            pilihan = st.selectbox("Posisi", DAFTAR_POSISI + [POSISI_LAIN], index=None, placeholder="Pilih posisi")
            role = st.text_input("Nama posisi", placeholder="Ketik posisi") if pilihan == POSISI_LAIN else pilihan
            cv_file = st.file_uploader("CV", type=["pdf", "docx", "txt"], key=f"cv_{S.get('cv_key', 0)}")
            if st.button("Ekstraksi Entitas", type="primary", width="stretch"):
                if cv_file is None or not role:
                    st.warning("Pilih posisi dan unggah CV.")
                else:
                    cv_text = read_cv(cv_file)
                    if len(cv_text.split()) < 20:
                        st.error("Teks CV tidak terbaca. Unggah PDF yang berisi teks, bukan hasil scan.")
                    else:
                        with st.spinner("Mengekstraksi entitas ..."):
                            ents = tahap1(cv_text, M)
                        for k in ["t2", "t3"]:
                            S.pop(k, None)
                        S.update(t1=ents, nama=guess_name(cv_text), role=role)
                        for k, v in batasi(ents).items():
                            S[f"ent_{k}"] = "; ".join(v)
        with kanan:
            if "t1" in S:
                grid_entitas(S["nama"], S["t1"])
            else:
                st.markdown('<div class="empty"><b>◇</b>Entitas CV tampil di sini</div>', unsafe_allow_html=True)

    # ---------- LANGKAH 2 ----------
    with st.container(key="kartu2"):
        kepala(2, "Alasan Keputusan", "T5", "done" if "t2" in S else ("on" if "t1" in S else "wait"))
        if "t1" in S:
            e1, e2, e3 = st.columns(3)
            e1.text_input("Job Title", key="ent_JOB_TITLE")
            e2.text_input("Skill", key="ent_SKILL")
            e3.text_input("Work Duration", key="ent_WORK_DURATION")
            j1, j2 = st.columns([1, 1.4])
            jd = j1.text_area("Job Description", height=150, max_chars=6000, key="jd",
                              placeholder="Deskripsi pekerjaan untuk posisi ini")
            transcript = j2.text_area("Transkrip Wawancara", height=150, max_chars=8000, key="transcript",
                                      placeholder="Interviewer: ...\n\nCandidate: ...")
            st.divider()
            b, r = st.columns([1, 4.2], vertical_alignment="center")
            if b.button("Bangkitkan Alasan", type="primary", width="stretch"):
                if not transcript.strip():
                    st.warning("Isi transkrip wawancara.")
                else:
                    ents = {k: ke_list(S[f"ent_{k}"]) for k in NER_ENTITIES}
                    with st.spinner("Membangkitkan alasan ..."):
                        S["t2"] = {**tahap2(S["role"], ents, transcript, jd, M), "ents": ents}
                    S.pop("t3", None)
            if "t2" in S:
                r.markdown(f'<div class="reason">{esc(S["t2"]["reason"])}</div>', unsafe_allow_html=True)
                with st.expander("Konteks masukan T5"):
                    for t in S["t2"]["turns"] or ["(tidak ada jawaban kandidat yang terdeteksi)"]:
                        st.markdown(f"- {t}")
                    st.code(S["t2"]["input_text"], language=None, wrap_lines=True)
            else:
                r.markdown('<div class="reason off">Reason for decision tampil di sini</div>', unsafe_allow_html=True)

    # ---------- LANGKAH 3 ----------
    with st.container(key="kartu3"):
        kepala(3, "Keputusan", "CNN 1D", "done" if "t3" in S else ("on" if "t2" in S else "wait"))
        if "t2" in S:
            b, v, sk = st.columns([1, 2.4, 2.2], vertical_alignment="center", gap="large")
            if b.button("Klasifikasi", type="primary", width="stretch"):
                S["t3"] = tahap3(S["t2"]["ents"], S["t2"]["reason"], M)
            if "t3" in S:
                h = S["t3"]
                pilih = h["decision"] == "select"
                warna, latar, ikon = ("#16a34a", "#e9f8ef", "✓") if pilih else ("#dc2626", "#fdecec", "✕")
                v.markdown(f'<div class="verdict"><div class="vi" style="background:{latar};color:{warna}">{ikon}</div>'
                           f'<div class="vt" style="color:{"#15803d" if pilih else "#b91c1c"}">{h["decision"].upper()}</div></div>',
                           unsafe_allow_html=True)
                sk.markdown(kotak_skor(h["score"], M["threshold"], warna), unsafe_allow_html=True)
                with st.expander("Teks masukan CNN 1D"):
                    st.code(h["cnn_text"], language=None, wrap_lines=True)
            else:
                v.markdown('<div class="vt off">Hasil select atau reject tampil di sini</div>', unsafe_allow_html=True)

# ================= HALAMAN BANYAK KANDIDAT =================
elif S["hal"] == "batch":
    st.markdown('<div class="judul">Banyak Kandidat</div>', unsafe_allow_html=True)
    st.write("")
    with st.container(key="kartu_csv"):
        kepala("↑", "Unggah CSV", f"maks. {MAX_BATCH} baris", "")
        u, t = st.columns([2.2, 1], gap="large")
        up = u.file_uploader("File CSV", type=["csv"])
        with t:
            kolom = "".join(f'<span class="c b">{k}</span>' for k in KOLOM_WAJIB)
            st.markdown(f'<div class="ek" style="margin-bottom:6px">KOLOM WAJIB</div><div class="cols">{kolom}</div>',
                        unsafe_allow_html=True)
            st.write("")
            template = pd.DataFrame(columns=["ID", "Name"] + KOLOM_WAJIB)
            st.download_button("Unduh template", template.to_csv(index=False).encode("utf-8"), "template_kandidat.csv",
                               "text/csv", icon=":material/download:", width="stretch")
        if up is not None:
            df = pd.read_csv(up)
            kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
            if kurang:
                st.error(f"Kolom belum ada: {', '.join(kurang)}")
            elif len(df) > MAX_BATCH:
                st.error(f"File berisi {len(df)} baris. Batas maksimal {MAX_BATCH} baris.")
            else:
                df = df.fillna("")
                st.divider()
                a, b = st.columns([4, 1.2], vertical_alignment="center")
                a.markdown(f'<span class="nm">{len(df)} kandidat</span>', unsafe_allow_html=True)
                if b.button("Proses semua", type="primary", width="stretch"):
                    bar, rows = st.progress(0.0, text="Memproses ..."), []
                    for i, r in df.iterrows():
                        h = run_pipeline(r["Role"], r["Resume"], r["Transcript"], r["Job_Description"], M)
                        rows.append({"ID": r.get("ID", i + 1), "Name": r.get("Name", ""), "Role": r["Role"],
                                     "Prediksi": h["decision"], "Skor": round(h["score"], 4),
                                     "Alasan (T5)": h["reason"],
                                     "JOB_TITLE": "; ".join(h["all_ents"]["JOB_TITLE"]),
                                     "SKILL": "; ".join(h["all_ents"]["SKILL"]),
                                     "WORK_DURATION": "; ".join(h["all_ents"]["WORK_DURATION"])})
                        bar.progress(len(rows) / len(df), text=f"{len(rows)} dari {len(df)} kandidat")
                    bar.empty()
                    S["hasil_csv"] = pd.DataFrame(rows)
                st.dataframe(df[[c for c in ["ID", "Name", "Role"] if c in df.columns]].head(5),
                             hide_index=True, width="stretch")

    if S.get("hasil_csv") is not None:
        hasil = S["hasil_csv"]
        n_sel = int((hasil["Prediksi"] == "select").sum())
        st.markdown(f'<div class="tiles"><div class="tile"><span>Kandidat</span><b>{len(hasil)}</b></div>'
                    f'<div class="tile"><span>Select</span><b style="color:#15803d">{n_sel}</b></div>'
                    f'<div class="tile"><span>Reject</span><b style="color:#b91c1c">{len(hasil) - n_sel}</b></div>'
                    f'<div class="tile"><span>Ambang</span><b>{koma(M["threshold"])}</b></div></div>',
                    unsafe_allow_html=True)
        st.write("")
        with st.container(key="kartu_hasil"):
            a, b = st.columns([4, 1.2], vertical_alignment="center")
            a.markdown('<span class="ch-t">Hasil Prediksi</span>', unsafe_allow_html=True)
            b.download_button("Unduh CSV", hasil.to_csv(index=False).encode("utf-8"), "hasil_prediksi.csv", "text/csv",
                              type="primary", icon=":material/download:", width="stretch")
            st.dataframe(hasil, hide_index=True, width="stretch",
                         column_config={"Skor": st.column_config.ProgressColumn("Skor", min_value=0.0, max_value=1.0,
                                                                                 format="%.2f"),
                                        "Alasan (T5)": st.column_config.TextColumn(width="large")})

# ================= HALAMAN TENTANG =================
else:
    st.markdown('<div class="judul">Tentang Model</div>', unsafe_allow_html=True)
    st.write("")
    with st.container(key="kartu_alur"):
        st.markdown('<div class="ch-t" style="margin-bottom:14px">Alur Hybrid</div>'
                    '<div class="flow">'
                    '<div class="fl"><span class="tag">Tahap 1 · RoBERTa</span><b>Ekstraksi Entitas</b>'
                    '<p>Delapan entitas dari CV. Job Title, Skill, dan Work Duration diteruskan ke tahap berikutnya.</p></div>'
                    '<div class="fl"><span class="tag">Tahap 2 · T5</span><b>Alasan Keputusan</b>'
                    '<p>Entitas, Job Description, dan tiga jawaban kandidat paling relevan dari transkrip wawancara.</p></div>'
                    '<div class="fl"><span class="tag">Tahap 3 · CNN 1D</span><b>Select / Reject</b>'
                    '<p>Skill, Work Duration, dan alasan T5 diklasifikasikan dengan ambang median skor data training.</p></div>'
                    '</div>', unsafe_allow_html=True)
    st.write("")
    st.markdown(f'<div class="tiles"><div class="tile"><span>F1-Score macro</span><b>0,578</b></div>'
                f'<div class="tile"><span>Accuracy</span><b>0,579</b></div>'
                f'<div class="tile"><span>AUC</span><b>0,622</b></div>'
                f'<div class="tile"><span>Ambang</span><b>{koma(M["threshold"], 4)}</b></div></div>'
                f'<div class="note">Kinerja pada 924 kandidat data testing. Hasil sistem bersifat pendukung, '
                f'keputusan akhir tetap pada pewawancara.</div>', unsafe_allow_html=True)
