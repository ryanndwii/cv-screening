import os, re, json, io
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

st.set_page_config(page_title="CV Screening System", page_icon="📄", layout="wide")
st.markdown("""
<style>
.badge {display:inline-block; padding:2px 10px; border-radius:10px; font-size:0.78rem;
        background:#e8f5e9; color:#2e7d32; border:1px solid #c8e6c9; float:right;}
.kartu-label {font-size:0.8rem; color:#6b7280; margin-bottom:2px;}
.kartu-nilai {font-size:0.95rem; font-weight:600;}
.hasil-besar {font-size:2.2rem; font-weight:800; letter-spacing:1px;}
.header-user {text-align:right; padding-top:18px; color:#374151;}
</style>""", unsafe_allow_html=True)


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


# ================= PIPELINE =================
def run_pipeline(role, resume, transcript, jd, M):
    resume = str(resume).replace("**", "")
    all_ents = extract_entities(resume, M)
    ents = {k: all_ents[k][:ENTITY_CAP[k]] for k in NER_ENTITIES}
    ner_text = " | ".join(f"{k}: {'; '.join(v)}" for k, v in ents.items() if v) or "(no entities found)"

    turns = top_turns(transcript, f"{role}. {cut_words(jd, 60)} {ner_text}", M)
    parts = [f"position: {role}", f"candidate: {ner_text}",
             f"job description: {cut_words(jd, JD_MAX_WORDS)}", "interview: " + " ".join(turns)]
    input_text = "explain hiring decision: " + " | ".join(parts)
    reason = generate_reason(input_text, M)

    cnn_text = (f"skill: {'; '.join(ents['SKILL'])} | work_duration: {'; '.join(ents['WORK_DURATION'])}"
                f" {reason}").lower()
    score = cnn_score(keras_sequence(cnn_text, M["tok_cfg"]), M)
    return {"all_ents": all_ents, "turns": turns, "input_text": input_text, "reason": reason,
            "cnn_text": cnn_text, "score": score, "decision": "select" if score >= M["threshold"] else "reject"}


def badge():
    return '<span class="badge">Selesai</span>'


def kartu(col, ikon, label, nilai):
    with col.container(border=True):
        st.markdown(f'<div class="kartu-label">{ikon} {label}</div><div class="kartu-nilai">{nilai or "-"}</div>',
                    unsafe_allow_html=True)


def show_result(h, nama, M):
    st.markdown("### 📊 Hasil Screening")
    with st.container(border=True):
        st.markdown(f"**👤 RoBERTa – Ekstraksi Entitas** {badge()}", unsafe_allow_html=True)
        e = h["all_ents"]
        c1, c2, c3, c4 = st.columns(4)
        kartu(c1, "👤", "Name", nama)
        kartu(c2, "💼", "Job Title", ", ".join(e["JOB_TITLE"][:4]))
        kartu(c3, "🛠️", "Skill", ", ".join(e["SKILL"][:15]))
        kartu(c4, "📅", "Work Duration", ", ".join(e["WORK_DURATION"][:4]))
        with st.expander("Lihat semua entitas (8 jenis)"):
            st.dataframe(pd.DataFrame([{"Entitas": k, "Jumlah": len(v), "Nilai": "; ".join(v)} for k, v in e.items()]),
                         hide_index=True, width="stretch")
        st.caption("Name diambil dari baris pertama CV. Entitas lain diekstraksi oleh RoBERTa.")

    with st.container(border=True):
        st.markdown(f"**📝 T5 – Penjelasan Kandidat** {badge()}", unsafe_allow_html=True)
        st.write(h["reason"])
        with st.expander("Lihat konteks masukan T5"):
            for t in h["turns"] or ["(tidak ada jawaban kandidat yang terdeteksi)"]:
                st.write("- " + t)
            st.code(h["input_text"], language=None)

    with st.container(border=True):
        st.markdown(f"**🎯 CNN 1D – Klasifikasi Kandidat** {badge()}", unsafe_allow_html=True)
        kiri, kanan = st.columns([1, 1])
        with kiri:
            st.markdown('<div class="kartu-label">Hasil Klasifikasi</div>', unsafe_allow_html=True)
            warna, ikon = ("#2e7d32", "✅") if h["decision"] == "select" else ("#c62828", "❌")
            st.markdown(f'<div class="hasil-besar" style="color:{warna}">{ikon} {h["decision"].upper()}</div>',
                        unsafe_allow_html=True)
        with kanan:
            with st.container(border=True):
                st.markdown("**Informasi Tambahan**")
                st.markdown(f"Skor Prediksi&nbsp;: **{h['score']:.2f}**  \n"
                            f"Ambang&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: {M['threshold']:.2f}  \n"
                            f"Kategori&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;: **{h['decision'].capitalize()}**")


# ================= TAMPILAN =================
kiri, kanan = st.columns([4, 1])
kiri.title("📄 CV Screening System")
kanan.markdown('<div class="header-user">👤 HRD</div>', unsafe_allow_html=True)
st.caption("Prototipe pendukung keputusan berbasis model hybrid RoBERTa–T5–CNN1D. F1-Score macro model pada data "
           "testing 0,578, sehingga keputusan akhir tetap berada pada pewawancara.")

if HF_REPO.startswith("USERNAME/"):
    st.error("HF_REPO belum diatur. Isi nama repo model Hugging Face di Secrets atau variabel lingkungan.")
    st.stop()

M = load_models()
tab1, tab2, tab3 = st.tabs(["Screening kandidat", "Banyak kandidat (CSV)", "Tentang model"])

with tab1:
    with st.container(border=True):
        st.markdown("### 📥 Input Data Kandidat")
        p1, p2 = st.columns([1, 1])
        pilihan = p1.selectbox("Posisi yang dilamar", DAFTAR_POSISI + [POSISI_LAIN], index=None,
                               placeholder="Pilih posisi")
        role = p2.text_input("Nama posisi", disabled=pilihan != POSISI_LAIN,
                             placeholder="Diisi jika memilih Lainnya") if pilihan == POSISI_LAIN else pilihan
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**⬆️ Unggah CV**")
            cv_file = st.file_uploader("CV kandidat", type=["pdf", "docx", "txt"], label_visibility="collapsed",
                                       help="Format PDF, DOCX, atau TXT")
        with c2:
            st.markdown("**📄 Job Description**")
            jd = st.text_area("Job Description", height=180, max_chars=6000, label_visibility="collapsed",
                              placeholder="Masukkan deskripsi pekerjaan, kriteria, dan persyaratan yang dibutuhkan ...")
        with c3:
            st.markdown("**🎙️ Transkrip Wawancara**")
            transcript = st.text_area("Transkrip Wawancara", height=180, max_chars=8000, label_visibility="collapsed",
                                      placeholder="Diisi HRD. Pisahkan setiap giliran bicara dengan baris kosong, "
                                                  "misalnya 'Interviewer: ...' lalu 'Candidate: ...'")
        proses = st.button("▷ Proses Screening", type="primary", width="stretch")

    if proses:
        if cv_file is None or not role:
            st.warning("Posisi yang dilamar dan file CV wajib diisi.")
        else:
            cv_text = read_cv(cv_file)
            if len(cv_text.split()) < 20:
                st.error("Teks CV tidak terbaca. Jika CV berupa hasil scan gambar, unggah versi PDF yang berisi teks.")
            else:
                with st.spinner("Menjalankan RoBERTa, T5, dan CNN 1D ..."):
                    st.session_state["hasil_satu"] = (run_pipeline(role, cv_text, transcript, jd, M), guess_name(cv_text))
    if st.session_state.get("hasil_satu"):
        hasil, nama = st.session_state["hasil_satu"]
        show_result(hasil, nama, M)

with tab2:
    st.write(f"Unggah file CSV dengan kolom **{', '.join(KOLOM_WAJIB)}**. Kolom ID dan Name boleh ditambahkan. "
             f"Maksimal {MAX_BATCH} kandidat per file.")
    template = pd.DataFrame(columns=["ID", "Name"] + KOLOM_WAJIB)
    st.download_button("Unduh template CSV", template.to_csv(index=False).encode("utf-8"),
                       "template_kandidat.csv", "text/csv")
    up = st.file_uploader("Pilih file CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up)
        kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
        if kurang:
            st.error(f"Kolom berikut belum ada: {', '.join(kurang)}")
        elif len(df) > MAX_BATCH:
            st.error(f"File berisi {len(df)} baris. Batas maksimal {MAX_BATCH} baris per file.")
        else:
            df = df.fillna("")
            st.write(f"{len(df)} kandidat terbaca.")
            st.dataframe(df.head(), width="stretch")
            if st.button("Prediksi semua kandidat", type="primary"):
                bar, rows = st.progress(0.0, text="Memproses ..."), []
                for i, r in df.iterrows():
                    h = run_pipeline(r["Role"], r["Resume"], r["Transcript"], r["Job_Description"], M)
                    rows.append({"ID": r.get("ID", i + 1), "Name": r.get("Name", ""), "Role": r["Role"],
                                 "Prediksi": h["decision"], "Skor select": round(h["score"], 4),
                                 "Alasan (T5)": h["reason"],
                                 "JOB_TITLE": "; ".join(h["all_ents"]["JOB_TITLE"]),
                                 "SKILL": "; ".join(h["all_ents"]["SKILL"]),
                                 "WORK_DURATION": "; ".join(h["all_ents"]["WORK_DURATION"])})
                    bar.progress((len(rows)) / len(df), text=f"Memproses {len(rows)} dari {len(df)} kandidat")
                st.session_state["hasil_csv"] = pd.DataFrame(rows)
    if st.session_state.get("hasil_csv") is not None:
        hasil = st.session_state["hasil_csv"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah kandidat", len(hasil))
        c2.metric("Prediksi select", int((hasil["Prediksi"] == "select").sum()))
        c3.metric("Prediksi reject", int((hasil["Prediksi"] == "reject").sum()))
        st.dataframe(hasil, hide_index=True, width="stretch")
        st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                           "hasil_prediksi.csv", "text/csv", type="primary")

with tab3:
    st.markdown(f"""
**Alur model**

1. **Tahap 1 – RoBERTa** mengekstraksi delapan entitas dari Resume. JOB_TITLE, SKILL, dan WORK_DURATION dipakai pada tahap berikutnya.
2. **Tahap 2 – T5** membangkitkan alasan keputusan dari entitas, tiga jawaban kandidat yang paling relevan pada Transcript, dan Job Description (variasi konteks gabungan).
3. **Tahap 3 – CNN 1D** mengklasifikasikan gabungan SKILL, WORK_DURATION, dan alasan T5 menjadi select atau reject dengan ambang {M['threshold']:.4f}.

**Kinerja pada data testing (924 kandidat)**: F1-Score macro 0,578, accuracy 0,579, dan AUC 0,622.
""")
