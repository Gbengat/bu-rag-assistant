import streamlit as st
import faiss
import numpy as np
import os
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Babcock University Knowledge Base",
    page_icon="🎓",
    layout="centered"
)

# ---------------------------------------------------------
# HEADER WITH LOGO ON THE LEFT
# ---------------------------------------------------------
col_logo, col_title = st.columns([1, 5])
with col_logo:
    if os.path.exists("babcock_logo.png"):
        st.image("babcock_logo.png", width=90)
    else:
        st.markdown("<h1 style='text-align:center; margin-top:10px;'>🎓</h1>", unsafe_allow_html=True)

with col_title:
    st.markdown(
        "<h1 style='margin-bottom:0px; padding-top:6px;'>Babcock University Knowledge Base</h1>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='color:gray; font-size:15px; margin-top:2px;'>"
        "A COSC 947 Project by:  OJO A. | OSUNDINA M. | IDOWU S."
        "</p>",
        unsafe_allow_html=True
    )

st.divider()

# ---------------------------------------------------------
# EXPANDED DEFAULT BABCOCK POLICIES & KNOWLEDGE BASE
# ---------------------------------------------------------
DEFAULT_DOCS = [
    {
        "source": "Babcock Overview & Campus",
        "text": "Babcock University is a private Christian university owned and operated by the Seventh-day Adventist Church, located in Ilishan-Remo, Ogun State, Nigeria. It integrates academic excellence with faith-based values, wholistic education, and moral development."
    },
    {
        "source": "BU-AC-001 Academic Policy (Attendance & FA Grade)",
        "text": "Every student must attend at least 75% of scheduled class sessions in each registered course to sit for examinations. Falling below 75% attendance results in an FA (Failure due to Attendance) grade. Absence from class for more than three consecutive weeks results in an automatic F grade."
    },
    {
        "source": "BU-AC-001 Academic Policy (Credit Load)",
        "text": "Full-time undergraduate credit load is a minimum of 16 credits and a maximum of 24 credits per regular semester. Summer school maximum is 10 credits for non-graduating students and up to 16 credits for graduating students. Course registration must be completed within the designated registration window each semester."
    },
    {
        "source": "BU-AC-001 Academic Policy (Examinations & Malpractice)",
        "text": "Students must present valid University ID cards and examination clearance before entering examination halls. Examination malpractice, impersonation, or bringing unauthorized materials or phones into the exam hall attracts severe disciplinary sanctions, including suspension or expulsion."
    },
    {
        "source": "BU-AC-001 Academic Policy (Course Advising & Grading)",
        "text": "Every student is assigned a Course Advisor within their department to guide course registration and academic progression. Grading follows the 5.00 CGPA scale: A (80-100, 5 pts), B (60-79, 4 pts), C (50-59, 3 pts), D (45-49, 2 pts), E (40-44, 1 pt), and F/FA (below 40 or poor attendance, 0 pts)."
    },
    {
        "source": "BU-AC-002 Artificial Intelligence Policy",
        "text": "Babcock University's Artificial Intelligence Policy (BU-AC-002) guides the ethical and responsible use of generative AI in teaching, learning, and research. Students and faculty must uphold academic integrity, cite AI assistance where permitted, avoid submitting unverified AI-generated work as original scholarship, and protect institutional and personal data."
    },
    {
        "source": "BU-IT-001 Data Protection & Privacy Policy",
        "text": "The Data Protection Policy (BU-IT-001) ensures that student, staff, and institutional records are processed lawfully, securely, and confidentially. Users must not upload confidential personal identifiable information (PII) or unauthorized university records to public third-party platforms."
    },
    {
        "source": "College of Postgraduate Studies (PGD Computer Science)",
        "text": "The Postgraduate Diploma (PGD) in Computer Science prepares graduates from computing or related disciplines for advanced IT practice and M.Sc. admission, combining foundational computing coursework with a supervised research project."
    },
    {
        "source": "School of Computing (M.Sc. Computer Science)",
        "text": "The M.Sc. Computer Science programme spans 3 semesters. Candidates must take and pass a minimum of 49 units including core courses, 5 specialized electives, COSC 870 Research Seminar (3 credits), and COSC 890 Dissertation (6 credits), maintaining a minimum CGPA of 3.00 on a 5.00 scale."
    },
    {
        "source": "School of Computing (M.Phil. Computer Science)",
        "text": "To complete the M.Phil. Computer Science program, a candidate must pass 40 credits total: 32 credits of coursework (aligned with the Ph.D. first-year structure requirements) and an 8-credit Dissertation."
    },
    {
        "source": "School of Computing (Ph.D. Computer Science)",
        "text": "The Ph.D. in Computer Science under the College of Postgraduate Studies requires advanced doctoral coursework (such as COSC 947 Natural Language Processing and COSC 915 Applied Computer Networking), comprehensive examinations, research seminars, publishable peer-reviewed research outputs, and a defended doctoral thesis."
    },
    {
        "source": "Finance & Tuition Guidelines",
        "text": "Students are required to settle tuition, accommodation, and meal fees according to the university's approved payment schedule before full registration and examination clearance are granted. Official fee schedules and payment deadlines are published by the Bursary each academic session."
    },
    {
        "source": "Student Life, Dress Code & Conduct",
        "text": "As a faith-based institution, Babcock University enforces a modest dress code, Chapel/worship attendance, hall residency regulations, and a strict zero-tolerance policy on alcohol, tobacco, illicit drugs, and violence on campus."
    },
]

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------
def chunk_text(text, chunk_size=180, overlap=30):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks

@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedder = load_embedder()

# Persistent knowledge base in session_state so uploaded bulletins stay added
if "docs" not in st.session_state:
    st.session_state["docs"] = list(DEFAULT_DOCS)
if "uploaded_files_log" not in st.session_state:
    st.session_state["uploaded_files_log"] = []

# ---------------------------------------------------------
# SIDEBAR: UPLOAD BULLETINS & POLICIES
# ---------------------------------------------------------
with st.sidebar:
    st.header("📚 Knowledge Base")
    st.caption(f"Currently indexed passages: **{len(st.session_state['docs'])}**")

    uploaded_files = st.file_uploader(
        "Upload Bulletins or Policy Files (PDF / TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files and st.button("Add to Knowledge Base"):
        added_count = 0
        for uf in uploaded_files:
            if uf.name in st.session_state["uploaded_files_log"]:
                continue
            if uf.name.lower().endswith(".pdf"):
                reader = PdfReader(uf)
                for page_num, page in enumerate(reader.pages, start=1):
                    raw = page.extract_text() or ""
                    for chunk in chunk_text(raw):
                        st.session_state["docs"].append({
                            "source": f"{uf.name} (p. {page_num})",
                            "text": chunk
                        })
                        added_count += 1
            else:
                raw = uf.read().decode("utf-8", errors="ignore")
                for chunk in chunk_text(raw):
                    st.session_state["docs"].append({
                        "source": uf.name,
                        "text": chunk
                    })
                    added_count += 1
            st.session_state["uploaded_files_log"].append(uf.name)

        if added_count > 0:
            st.success(f"Added {added_count} new passages to the knowledge base!")
        else:
            st.info("Those files are already in the knowledge base.")

    if st.session_state["uploaded_files_log"]:
        st.subheader("Uploaded Bulletins")
        for fname in st.session_state["uploaded_files_log"]:
            st.write(f"• {fname}")

    if st.button("Reset to Default Policies"):
        st.session_state["docs"] = list(DEFAULT_DOCS)
        st.session_state["uploaded_files_log"] = []
        st.rerun()

    st.divider()
    top_k = st.slider("Passages to retrieve", 1, 5, 3)

# ---------------------------------------------------------
# BUILD FAISS INDEX
# ---------------------------------------------------------
docs = st.session_state["docs"]
texts = [d["text"] for d in docs]
embeddings = embedder.encode(texts, convert_to_numpy=True)
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# ---------------------------------------------------------
# QUERY & ANSWER SECTION (Works on Enter key OR button click)
# ---------------------------------------------------------
with st.form(key="search_form"):
    question = st.text_input(
        "Ask any question about Babcock University policies, programs, or uploaded bulletins:"
    )
    submitted = st.form_submit_button("Search & Answer", type="primary")

if submitted and question.strip():
    with st.spinner("Searching Babcock knowledge base..."):
        q_vec = embedder.encode([question], convert_to_numpy=True)
        _, indices = index.search(q_vec, min(top_k, len(docs)))
        retrieved = [docs[i] for i in indices[0]]
        context = "\n\n".join([f"[{r['source']}]: {r['text']}" for r in retrieved])

        # Safe secrets lookup (avoids StreamlitSecretNotFoundError locally)
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except (FileNotFoundError, KeyError, Exception):
            api_key = os.getenv("GROQ_API_KEY", "")

        if api_key:
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "llama-3.1-8b-instant",
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "You are the Babcock University Knowledge Base Assistant. "
                                    "Answer the user's question accurately using the provided context. "
                                    "Always cite the source document(s). If the exact answer is not "
                                    "in the context, say 'Information not found in the current knowledge base. "
                                    "Please upload the relevant bulletin or policy PDF.'"
                                )
                            },
                            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
                        ],
                        "temperature": 0.1
                    },
                    timeout=20
                )
                answer = resp.json()["choices"][0]["message"]["content"]
            except Exception as e:
                answer = f"**API unavailable ({e}). Showing top matching excerpt ({retrieved[0]['source']}):**\n\n{retrieved[0]['text']}"
        else:
            answer = f"**Top matching excerpt ({retrieved[0]['source']}):**\n\n{retrieved[0]['text']}"

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Source Citations")
        for r in retrieved:
            with st.expander(f"📄 {r['source']}"):
                st.write(r["text"])
