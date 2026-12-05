"""Sleek, AI-native Streamlit UI for the Smart Study & Technical Docs RAG Tutor."""

import os
import shutil
import tempfile
import time
from pathlib import Path

import streamlit as st

from rag_chatbot import StudyRAGChatbot

SAMPLE_DIR = Path(__file__).parent / "sample_docs"

# Sync Streamlit Cloud Secrets into env vars if deployed
try:
    for key in ("GROQ_API_KEY", "GROQ_MODEL"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

st.set_page_config(
    page_title="Exam-Prep RAG Tutor",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle AI-native styling (gradient header, pill badges, clean cards)
st.markdown(
    """
    <style>
    .ai-hero {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(99,102,241,0.16), rgba(16,185,129,0.10));
        border: 1px solid rgba(148,163,184,0.22);
        margin-bottom: 1.2rem;
    }
    .ai-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .ai-hero p {
        margin: 0.35rem 0 0.7rem 0;
        opacity: 0.85;
        font-size: 0.95rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
        background: rgba(99,102,241,0.18);
        border: 1px solid rgba(99,102,241,0.35);
    }
    .pill-green {
        background: rgba(16,185,129,0.16);
        border-color: rgba(16,185,129,0.35);
    }
    .pill-amber {
        background: rgba(245,158,11,0.16);
        border-color: rgba(245,158,11,0.35);
    }
    .meta-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.5rem;
        font-size: 0.78rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_session_docs_dir() -> Path:
    """Create a per-session workspace seeded with sample_docs/ so uploads stay private."""
    if "session_dir" not in st.session_state:
        tmp_dir = Path(tempfile.mkdtemp(prefix="rag_docs_"))
        if SAMPLE_DIR.exists():
            for item in SAMPLE_DIR.iterdir():
                if item.is_file() and item.suffix.lower() in {".pdf", ".txt"}:
                    shutil.copy2(item, tmp_dir / item.name)
        st.session_state.session_dir = tmp_dir
    return st.session_state.session_dir


def init_bot(docs_dir: Path) -> StudyRAGChatbot:
    """Create or return the cached StudyRAGChatbot in session_state."""
    if "bot" not in st.session_state:
        st.session_state.bot = StudyRAGChatbot(docs_dir=docs_dir)
    return st.session_state.bot


def save_uploaded_files(files, docs_dir: Path) -> bool:
    """Save newly uploaded PDF/TXT files to the session folder and return True if changed."""
    saved = False
    for file in files:
        dest = docs_dir / file.name
        if not dest.exists() or dest.read_bytes() != file.getvalue():
            dest.write_bytes(file.getvalue())
            saved = True
    return saved


def stream_words(text: str):
    """Yield text in small chunks for a smooth AI typing effect."""
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def render_telemetry(res: dict) -> None:
    """Render compact AI telemetry pills + expandable source citations."""
    cache_badge = "⚡ Cache Hit" if res["cache_hit"] else "🔎 Fresh"
    mode_class = "pill-amber" if "refusal" in res["mode"] or "blocked" in res["mode"] else "pill-green"
    st.markdown(
        f"""
        <div class="meta-bar">
            <span class="pill {mode_class}">{res['mode']}</span>
            <span class="pill">Retrieval: {res['retrieval_ms']} ms</span>
            <span class="pill">LLM: {res['generation_ms']} ms</span>
            <span class="pill">{cache_badge}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if res.get("sources"):
        with st.expander(f"📚 Grounded Sources ({len(res['sources'])})", expanded=False):
            for s in res["sources"]:
                st.markdown(
                    f"- **`{s['source']}`** — Page `{s['page']}` · Similarity `{s['score']}`"
                )


if "messages" not in st.session_state:
    st.session_state.messages = []

docs_dir = get_session_docs_dir()
bot = init_bot(docs_dir)
groq_connected = bool(os.getenv("GROQ_API_KEY"))

# --- Sidebar: Knowledge Base, Model & Controls ---
with st.sidebar:
    st.markdown("### 🧠 Knowledge Base")
    uploaded = st.file_uploader(
        "Upload PDF or TXT study docs",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if uploaded and save_uploaded_files(uploaded, docs_dir):
        with st.spinner("Indexing new documents..."):
            st.session_state.bot = StudyRAGChatbot(docs_dir=docs_dir)
            bot = st.session_state.bot
        st.success("Knowledge base updated!")

    doc_names = sorted(
        p.name for p in docs_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Files", len(doc_names))
    c2.metric("Chunks", len(bot.chunks))
    c3.metric("Index", f"{bot.store.memory_kb()} KB")

    with st.expander("Loaded Documents", expanded=False):
        for name in doc_names:
            st.markdown(f"- `{name}`")

    st.divider()
    st.markdown("### ⚡ Inference Engine")
    if groq_connected:
        st.success("Groq LPU: Connected")
    else:
        st.warning("GROQ_API_KEY missing — Local Extractive Mode")

    selected_model = st.selectbox(
        "Model",
        [
            "openai/gpt-oss-20b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-safeguard-20b",
            "openai/gpt-oss-120b",
        ],
    )

    st.divider()
    if st.button("🗑️ New Conversation", use_container_width=True):
        st.session_state.messages = []
        bot.history = []
        st.rerun()

# --- Hero Header ---
engine_label = f"Groq ({selected_model})" if groq_connected else "Local Extractive"
st.markdown(
    f"""
    <div class="ai-hero">
        <h1>✨ Smart Study RAG Tutor</h1>
        <p>Ask questions across your PDFs &amp; lecture notes with strict source grounding, negative-prompt guardrails, and sub-millisecond TF-IDF retrieval.</p>
        <div class="pill-row">
            <span class="pill pill-green">● {engine_label}</span>
            <span class="pill">TF-IDF Vector Store</span>
            <span class="pill">Guardrails Active</span>
            <span class="pill">Multi-Turn Memory</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Empty-State Suggestion Cards ---
if not st.session_state.messages:
    st.markdown("**Try asking:**")
    col1, col2, col3 = st.columns(3)
    starter_prompts = [
        ("📘 Explain PageRank", "Explain PageRank"),
        ("🧮 Chapter 3 Formula", "Give me the formula from chapter 3"),
        ("🛡️ Test Guardrail", "Who won the 2022 FIFA World Cup?"),
    ]
    for col, (label, q_text) in zip((col1, col2, col3), starter_prompts):
        if col.button(label, use_container_width=True):
            st.session_state.pending_prompt = q_text
            st.rerun()

# --- Chat History ---
for msg in st.session_state.messages:
    avatar = "🧑‍🎓" if msg["role"] == "user" else "✨"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("res"):
            render_telemetry(msg["res"])

prompt = st.chat_input("Ask anything about your uploaded PDFs or lecture notes...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="✨"):
        with st.status(
            f"Searching {len(bot.chunks)} chunks & synthesizing...",
            expanded=False,
        ) as status:
            res = bot.ask(prompt, model_name=selected_model)
            status.update(
                label=f"Done in {round(res['retrieval_ms'] + res['generation_ms'], 1)} ms",
                state="complete",
            )

        st.write_stream(stream_words(res["answer"]))
        render_telemetry(res)

    st.session_state.messages.append(
        {"role": "assistant", "content": res["answer"], "res": res}
    )
