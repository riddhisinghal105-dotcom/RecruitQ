import streamlit as st
import pandas as pd
from parser import extract_text
from embedder import get_embedding, get_embeddings
from matcher import rank_resumes
from scorer import get_llm_analysis

st.set_page_config(page_title="RecruitIQ", page_icon="🎯", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif !important; }

.stApp { background: #e8f7f7; color: #134e4a !important; }
* { color: #134e4a; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.5rem !important; }

.hero {
    background: linear-gradient(135deg, #0d9488, #0891b2, #0e7490);
    border-radius: 20px;
    padding: 3rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: 0 8px 32px rgba(13,148,136,0.3);
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    color: #ccfbf1;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.35rem 1.2rem;
    border-radius: 50px;
    margin-bottom: 1rem;
}
.hero-title {
    font-size: 3rem;
    font-weight: 900;
    color: white;
    margin: 0 0 0.75rem;
    letter-spacing: -0.02em;
}
.hero-sub {
    color: rgba(255,255,255,0.75);
    font-size: 1rem;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.7;
}

.card {
    background: white;
    border-radius: 16px;
    padding: 1.6rem;
    box-shadow: 0 2px 12px rgba(13,148,136,0.08);
    border: 1px solid rgba(13,148,136,0.1);
    margin-bottom: 1rem;
}

.sec-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #0d9488;
    margin-bottom: 0.4rem;
}
.sec-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #134e4a;
    margin-bottom: 1rem;
}

.stats-grid { display:flex; gap:1rem; margin:1.5rem 0; }
.stat-card {
    flex:1; background:white; border-radius:14px;
    padding:1.2rem; text-align:center;
    box-shadow: 0 2px 12px rgba(13,148,136,0.08);
    border: 1px solid rgba(13,148,136,0.1);
    border-top: 3px solid;
}
.stat-card.t  { border-top-color:#0d9488; }
.stat-card.g  { border-top-color:#10b981; }
.stat-card.y  { border-top-color:#f59e0b; }
.stat-card.r  { border-top-color:#ef4444; }
.stat-num { font-size:2.2rem; font-weight:900; margin-bottom:0.2rem; }
.stat-num.t  { color:#0d9488; }
.stat-num.g  { color:#10b981; }
.stat-num.y  { color:#f59e0b; }
.stat-num.r  { color:#ef4444; }
.stat-lbl { font-size:0.75rem; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.08em; }

.res-item {
    background: white;
    border-radius: 14px;
    padding: 1rem 1.4rem;
    margin-bottom: 0.6rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: 0 2px 8px rgba(13,148,136,0.07);
    border: 1px solid rgba(13,148,136,0.08);
    transition: box-shadow 0.2s;
}
.res-item:hover { box-shadow: 0 4px 20px rgba(13,148,136,0.15); }

.rank-box {
    width:38px; height:38px; border-radius:10px;
    display:flex; align-items:center; justify-content:center;
    font-size:1.1rem; flex-shrink:0;
}
.r1 { background:#fef3c7; }
.r2 { background:#f1f5f9; }
.r3 { background:#fdf4e3; }
.rn { background:#f0fdfa; color:#0d9488; font-size:0.8rem; font-weight:800; }

.res-name { flex:1; font-size:0.9rem; font-weight:600; color:#134e4a; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.bar-bg { flex:2; background:#e2e8f0; border-radius:50px; height:8px; overflow:hidden; }
.bar-fill { height:100%; border-radius:50px; }
.bf-s { background: linear-gradient(90deg,#0d9488,#10b981); }
.bf-g { background: linear-gradient(90deg,#f59e0b,#fcd34d); }
.bf-w { background: linear-gradient(90deg,#ef4444,#f87171); }

.res-pct { font-size:1.1rem; font-weight:800; min-width:50px; text-align:right; }
.pct-s { color:#0d9488; }
.pct-g { color:#f59e0b; }
.pct-w { color:#ef4444; }

.badge { font-size:0.68rem; font-weight:700; padding:0.25rem 0.7rem; border-radius:50px; white-space:nowrap; }
.bs { background:#ccfbf1; color:#0f766e; }
.bg { background:#fef3c7; color:#b45309; }
.bw { background:#fee2e2; color:#b91c1c; }

section[data-testid="stSidebar"] { background: #f0fdfb !important; border-right:1px solid rgba(13,148,136,0.15) !important; }

.stTextArea textarea {
    background: white !important;
    border: 1.5px solid #99f6e4 !important;
    border-radius: 12px !important;
    color: #134e4a !important;
    font-size: 0.9rem !important;
}
.stTextArea textarea:focus {
    border-color: #0d9488 !important;
    box-shadow: 0 0 0 3px rgba(13,148,136,0.1) !important;
}

div[data-testid="stButton"] button {
    background: linear-gradient(135deg,#0d9488,#0891b2) !important;
    border: none !important;
    color: white !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.75rem 2rem !important;
    border-radius: 12px !important;
    width: 100% !important;
    box-shadow: 0 4px 16px rgba(13,148,136,0.35) !important;
}
div[data-testid="stButton"] button:disabled {
    background: #e2e8f0 !important;
    color: #94a3b8 !important;
    box-shadow: none !important;
}

details {
    background: white !important;
    border: 1px solid rgba(13,148,136,0.15) !important;
    border-radius: 12px !important;
    margin-bottom: 0.6rem !important;
}
summary { color: #0d9488 !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">✦ Gemini AI · Semantic Matching</div>
    <div class="hero-title">🎯 RecruitIQ</div>
    <div class="hero-sub">Drop a job description and your candidates' resumes.<br>
    Get instant AI-powered rankings with explainable scores.</div>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎛️ Controls")
    st.markdown("---")
    top_n   = st.slider("AI deep-dive on top N", 1, 10, 3)
    use_llm = st.toggle("Enable AI explanations", value=True)
    st.markdown("---")
    st.markdown("### 📖 How it works")
    st.markdown("""
- **Step 1** — Paste a job description
- **Step 2** — Upload candidate PDFs
- **Step 3** — AI ranks by match score
- **Step 4** — Gemini explains each one
    """)
    st.markdown("---")
    st.caption("RecruitIQ · Built with Streamlit & Gemini")

# ── INPUTS ────────────────────────────────────────────────────────────────────
c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown('<div class="sec-label">Step 1</div><div class="sec-title">📋 Job Description</div>', unsafe_allow_html=True)
    jd_input = st.text_area(
        label="jd", label_visibility="collapsed", height=260,
        placeholder="Paste the full job description here…\n\nE.g. We're looking for a Python developer with experience in Django, REST APIs and PostgreSQL…"
    )

with c2:
    st.markdown('<div class="sec-label">Step 2</div><div class="sec-title">📁 Candidate Resumes</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload resumes", accept_multiple_files=True,
        type=["pdf","docx","txt"], label_visibility="collapsed"
    )
    if uploaded_files:
        for f in uploaded_files:
            st.markdown(f"<span style='color:#0d9488'>✓</span> <span style='color:#134e4a;font-size:0.85rem'>{f.name}</span>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
can_run = bool(jd_input and uploaded_files)

if st.button("🎯  Screen Candidates Now", disabled=not can_run):

    resumes = {}
    with st.spinner("📖 Reading resumes…"):
        for f in uploaded_files:
            text = extract_text(f)
            if text and len(text) > 50:
                resumes[f.name] = text
            else:
                st.warning(f"⚠️ Skipped {f.name}")

    if not resumes:
        st.error("No readable resumes found.")
        st.stop()

    with st.spinner("🧠 Running semantic analysis…"):
        jd_emb = get_embedding(jd_input)
        names  = list(resumes.keys())
        embs   = get_embeddings(list(resumes.values()))
        ranked = rank_resumes(jd_emb, embs, names)

    strong = sum(1 for _,s in ranked if s >= 75)
    good   = sum(1 for _,s in ranked if 55 <= s < 75)
    weak   = sum(1 for _,s in ranked if s < 55)

    st.markdown(f"""
    <div class="stats-grid">
        <div class="stat-card t"><div class="stat-num t">{len(ranked)}</div><div class="stat-lbl">Screened</div></div>
        <div class="stat-card g"><div class="stat-num g">{strong}</div><div class="stat-lbl">Strong</div></div>
        <div class="stat-card y"><div class="stat-num y">{good}</div><div class="stat-lbl">Good</div></div>
        <div class="stat-card r"><div class="stat-num r">{weak}</div><div class="stat-lbl">Weak</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sec-label">Results</div><div class="sec-title">🏆 Candidate Rankings</div>', unsafe_allow_html=True)

    for i, (name, score) in enumerate(ranked):
        if score >= 75:   bar,pct,bdg,lbl = "bf-s","pct-s","bs","Strong"
        elif score >= 55: bar,pct,bdg,lbl = "bf-g","pct-g","bg","Good"
        else:             bar,pct,bdg,lbl = "bf-w","pct-w","bw","Weak"

        icon     = ["🥇","🥈","🥉"][i] if i < 3 else f"#{i+1}"
        rank_cls = ["r1","r2","r3"][i] if i < 3 else "rn"

        st.markdown(f"""
        <div class="res-item">
            <div class="rank-box {rank_cls}">{icon}</div>
            <div class="res-name">{name}</div>
            <div class="bar-bg"><div class="bar-fill {bar}" style="width:{score}%"></div></div>
            <div class="res-pct {pct}">{score}%</div>
            <span class="badge {bdg}">{lbl}</span>
        </div>
        """, unsafe_allow_html=True)

    df = pd.DataFrame(ranked, columns=["Resume","Match Score (%)"])
    df.index += 1
    st.markdown("<br>", unsafe_allow_html=True)
    st.download_button("⬇️ Export Results as CSV", df.to_csv(index=True), "results.csv", "text/csv")

    if use_llm:
        st.markdown("---")
        st.markdown('<div class="sec-label">AI Insights</div><div class="sec-title">🤖 Detailed Analysis</div>', unsafe_allow_html=True)
        for i, (name, score) in enumerate(ranked[:top_n]):
            with st.expander(f"{'🥇' if i==0 else '🥈' if i==1 else '🥉' if i==2 else f'#{i+1}'}  {name}  —  {score}% match", expanded=(i==0)):
                with st.spinner(f"Analyzing {name}…"):
                    analysis = get_llm_analysis(jd_input, resumes[name], name)
                st.markdown(analysis)