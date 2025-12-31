import re
import tempfile
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from langchain_community.document_loaders import PyPDFLoader, BSHTMLLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# ==================================================
# CONFIG
# ==================================================
load_dotenv()
client = OpenAI()

st.set_page_config(
    page_title="📚 DocAnswer Engine - Learning Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================================================
# HEADER + STYLE
# ==================================================
st.markdown("""
<h1 style="text-align:center;font-weight:600;">
📚 DocAnswer Engine – Learning Assistant
</h1>
<p style="text-align:center;color:#6b7280;margin-bottom:30px;">
Upload textbooks • Select units • Ask questions
</p>

<style>
.stApp { background:#fafafa; }
.block-container {
    max-width:1300px;
    padding-top:2rem !important;
}

[data-testid="stChatMessage"][aria-label="user"] {
    background:#e8f0fe;
    border-radius:16px 16px 4px 16px;
    margin-left:auto;
    max-width:78%;
}
[data-testid="stChatMessage"][aria-label="assistant"] {
    background:white;
    border:1px solid #e5e7eb;
    border-radius:16px 16px 16px 4px;
    margin-right:auto;
    max-width:78%;
}
</style>
""", unsafe_allow_html=True)

# ==================================================
# SESSION STATE
# ==================================================
def init_state():
    defaults = {
        "messages": [],
        "unit_summaries": {},
        "unit_questions": {},
        "selected_unit_key": None,
        "assistant_generated": False,
        "assistant_thinking": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ==================================================
# LAYOUT
# ==================================================
left_col, chat_col, right_col = st.columns([1.2, 3.2, 1.8])

# ==================================================
# LEFT – UPLOAD
# ==================================================
with left_col:
    st.markdown("### 📂 Upload Files")

    uploaded_files = st.file_uploader(
        "Upload PDF / HTML files",
        type=["pdf", "html", "htm"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.success(f"{len(uploaded_files)} file(s) loaded")
        for f in uploaded_files:
            st.caption(f"• {f.name}")

        if st.button("🔄 Reset / Upload New File(s)", use_container_width=True):
            st.session_state.clear()
            st.rerun()
    else:
        st.info("Upload files to begin")

if not uploaded_files:
    st.stop()

# ==================================================
# LOAD DOCUMENTS + VECTOR STORE
# ==================================================
@st.cache_data(show_spinner=False)
def load_docs(files):
    docs = []
    for f in files:
        suffix = f.name.split(".")[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{suffix}") as tmp:
            tmp.write(f.read())
            path = tmp.name
        loader = PyPDFLoader(path) if suffix == "pdf" else BSHTMLLoader(path)
        for d in loader.load():
            d.metadata["source_file"] = f.name
            docs.append(d)
    return docs

@st.cache_resource(show_spinner=False)
def build_store(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    emb = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return FAISS.from_documents(chunks, emb)

with st.spinner("📚 Loading textbooks..."):
    documents = load_docs(uploaded_files)
    vectorstore = build_store(documents)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ==================================================
# UNIT EXTRACTION
# ==================================================
UNIT_REGEX = re.compile(r'\b(unit|chapter|module)\s*[-–:]?\s*(\d+|[ivx]+)\b', re.I)

def extract_units(docs):
    units, seen = [], set()
    by_book = {}
    for d in docs:
        by_book.setdefault(d.metadata["source_file"], []).append(d)

    for book, pages in by_book.items():
        for p in pages:
            page = p.metadata.get("page", 0)
            for line in p.page_content.split("\n"):
                if UNIT_REGEX.search(line):
                    key = (book, line.upper())
                    if key in seen:
                        continue
                    seen.add(key)
                    units.append({
                        "book": book,
                        "unit": line.upper(),
                        "start_page": page
                    })

        book_units = [u for u in units if u["book"] == book]
        for i in range(len(book_units)):
            book_units[i]["end_page"] = (
                book_units[i + 1]["start_page"] - 1
                if i < len(book_units) - 1
                else max(p.metadata.get("page", 0) for p in pages)
            )
    return units

units = extract_units(documents)

def unit_context(unit):
    return "\n\n".join(
        d.page_content for d in documents
        if d.metadata["source_file"] == unit["book"]
        and unit["start_page"] <= d.metadata.get("page", 0) <= unit["end_page"]
    )[:6000]

# ==================================================
# RIGHT – UNIT PANEL
# ==================================================
with right_col:
    st.markdown("### 📘 Units")

    labels = [f"{u['book']} → {u['unit'].title()}" for u in units]

    selected = st.selectbox("Select a unit", labels)

    if selected != st.session_state.selected_unit_key:
        st.session_state.selected_unit_key = selected

# ==================================================
# UNIT SUMMARY + QUESTIONS
# ==================================================
if st.session_state.selected_unit_key:
    unit = units[labels.index(st.session_state.selected_unit_key)]
    unit_key = f"{unit['book']}::{unit['unit']}"

    if unit_key not in st.session_state.unit_summaries:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        st.session_state.unit_summaries[unit_key] = llm.invoke(
            f"Summarise clearly for a student:\n{unit_context(unit)}"
        ).content

    if unit_key not in st.session_state.unit_questions:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        qs = llm.invoke(
            f"Generate 5 useful study questions:\n{unit_context(unit)}"
        ).content
        st.session_state.unit_questions[unit_key] = [
            q.strip("-• ").strip() for q in qs.split("\n") if q.strip()
        ][:5]

    with right_col:
        with st.expander(f"📖 {unit['unit']} Summary", expanded=True):
            st.markdown(st.session_state.unit_summaries[unit_key])

        st.markdown("#### 🧠 Suggested Questions")
        for q in st.session_state.unit_questions[unit_key]:
            if st.button(q, key=f"{unit_key}_{q}"):
                st.session_state.messages.append(
                    {"role": "user", "content": q}
                )
                st.session_state.assistant_generated = False
                st.session_state.assistant_thinking = True
                st.rerun()

# ==================================================
# CHAT UI
# ==================================================
QA_PROMPT = ChatPromptTemplate.from_template("""
Use only the textbook context.

Context:
{context}

Question:
{question}
""")

with chat_col:
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    if st.session_state.assistant_thinking:
        with st.chat_message("assistant"):
            st.markdown("⏳ **Thinking…**")

    user_input = st.chat_input("Ask a question from the textbooks…")

if user_input:
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )
    st.session_state.assistant_generated = False
    st.session_state.assistant_thinking = True
    st.rerun()

# ==================================================
# ASSISTANT RESPONSE
# ==================================================
if (
    st.session_state.messages
    and st.session_state.messages[-1]["role"] == "user"
    and not st.session_state.assistant_generated
):
    question = st.session_state.messages[-1]["content"]

    docs = retriever.invoke(question)

    if not docs:
        answer = "This information is not available in the uploaded textbooks."
    else:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        answer = llm.invoke(
            QA_PROMPT.format(
                context="\n\n".join(d.page_content for d in docs[:2]),
                question=question
            )
        ).content

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    st.session_state.assistant_generated = True
    st.session_state.assistant_thinking = False
    st.rerun()
