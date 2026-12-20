import streamlit as st
import faiss
import numpy as np
import os
import re
import requests
from io import BytesIO
from urllib.parse import urljoin
from bs4 import BeautifulSoup
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Babcock University Knowledge Base",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# OFFICIAL DIRECT PDF SOURCES
# ---------------------------------------------------------
EMPLOYEE_HANDBOOK_URL = (
    "https://babcock.edu.ng/storage/media/76d9d8ae-a1e7-4ed5-bf7f-68e8dc9e3a09.pdf"
)

# ---------------------------------------------------------
# ACADEMIC & BABCOCK ACRONYM EXPANSION
# ---------------------------------------------------------
ACRONYM_MAP = {
    r"\bAL\b": "Assistant Lecturer",
    r"\bGA\b": "Graduate Assistant",
    r"\bLII\b|\bL2\b": "Lecturer II",
    r"\bLI\b|\bL1\b": "Lecturer I",
    r"\bSL\b": "Senior Lecturer",
    r"\bAP\b": "Associate Professor",
    r"\bHOD\b": "Head of Department",
    r"\bFA\b": "Failure due to Attendance (FA)",
    r"\bPG\b": "Postgraduate",
    r"\bBU\b": "Babcock University",
    r"\bA&PC\b|\bAPC\b": "Appointments and Promotions Committee",
    r"\bHR\b": "Human Resources",
    r"\bCGPA\b": "Cumulative Grade Point Average (CGPA)",
    r"\bSPEAM\b":"Senate Panel on Examination and Academic Misconduct"
}

def expand_query(text):
    """Expands Babcock/academic abbreviations so FAISS finds better semantic matches."""
    expanded = text
    for pattern, full_term in ACRONYM_MAP.items():
        expanded = re.sub(pattern, full_term, expanded, flags=re.IGNORECASE)
    return expanded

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
# TITLE / HONORIFIC WELCOME GATE (Runs before loading models)
# ---------------------------------------------------------
if "user_title" not in st.session_state:
    st.markdown("### Welcome! How may I address you?")
    with st.form("title_form"):
        choice = st.selectbox(
            "Select a preferred title:",
            ["Prof.", "Dr.", "Sir", "Ma", "Mr.", "Mrs.", "Ms.", "Other (type below)"]
        )
        custom_title = st.text_input(
            "Or enter a custom title / name (optional):",
            placeholder="e.g., Pastor, Elder, Chief"
        )
        proceed = st.form_submit_button("Enter Knowledge Base", type="primary")

    if proceed:
        st.session_state["user_title"] = (
            custom_title.strip()
            if (choice == "Other (type below)" or custom_title.strip())
            else choice
        )
        st.rerun()

    st.markdown(
        """
        <hr style="margin-top: 50px; margin-bottom: 10px;">
        <p style="text-align: center; color: gray; font-size: 13px;">
            © COSC947 NLP 2026. All Rights Reserved.
        </p>
        """,
        unsafe_allow_html=True
    )
    st.stop()

user_title = st.session_state["user_title"]

# ---------------------------------------------------------
# DEFAULT BABCOCK POLICIES & KNOWLEDGE BASE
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
    {
        "source": "Faculty & Staff Handbook (Employment & Conduct)",
        "text": "All faculty and staff of Babcock University are expected to uphold the Seventh-day Adventist Christian values, ethics, and mission of the institution. Staff must maintain professional conduct, punctuality, modest dress code, and loyalty to university policies both on and off campus."
    },
    {
        "source": "Faculty & Staff Handbook (Appointments, Promotion & Tenure)",
        "text": "Academic appointments and promotions are evaluated based on teaching effectiveness, peer-reviewed research publications, community service, and institutional contribution. Advancement through ranks (Assistant Lecturer, Lecturer II, Lecturer I, Senior Lecturer, Associate Professor, and Professor) follows guidelines set by the Appointments and Promotions Committee (A&PC)."
    },
    {
        "source": "Faculty & Staff Handbook (Leave & Welfare)",
        "text": "Eligible faculty and staff (including Graduate Assistants, Assistant Lecturers, and senior faculty) are entitled to annual leave, sick leave, maternity/paternity leave, study leave, and sabbatical leave subject to approval by their Head of Department, Dean, and Human Resources."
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


@st.cache_data(show_spinner=False)
def fetch_direct_pdf(pdf_url, source_label="BU Employee Handbook 2021"):
    """Downloads and chunks a direct PDF URL once and caches the result."""
    headers = {"User-Agent": "Mozilla/5.0"}
    extracted = []
    try:
        resp = requests.get(pdf_url, headers=headers, timeout=25)
        resp.raise_for_status()
        reader = PdfReader(BytesIO(resp.content))
        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            for chunk in chunk_text(raw):
                extracted.append({
                    "source": f"{source_label} (p. {page_num})",
                    "text": chunk
                })
    except Exception:
        return []
    return extracted


@st.cache_data(show_spinner=False)
def auto_fetch_babcock_policies(page_url="https://babcock.edu.ng/policies", max_pdfs=5):
    """Automatically scans Babcock's policies page once and caches the extracted PDF chunks."""
    headers = {"User-Agent": "Mozilla/5.0"}
    added_docs = []
    found_urls = []

    try:
        resp = requests.get(page_url, headers=headers, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for a in soup.find_all("a", href=True):
            href = a["href"]
            if ".pdf" in href.lower():
                full_url = urljoin(page_url, href)
                if full_url not in found_urls:
                    found_urls.append(full_url)
    except Exception:
        return []

    for pdf_url in found_urls[:max_pdfs]:
        try:
            pdf_resp = requests.get(pdf_url, headers=headers, timeout=20)
            pdf_resp.raise_for_status()
            reader = PdfReader(BytesIO(pdf_resp.content))
            filename = pdf_url.split("/")[-1].split("?")[0] or "babcock_policy.pdf"

            for page_num, page in enumerate(reader.pages, start=1):
                raw = page.extract_text() or ""
                for chunk in chunk_text(raw):
                    added_docs.append({
                        "source": f"{filename} (p. {page_num})",
                        "text": chunk
                    })
        except Exception:
            continue

    return added_docs


@st.cache_resource
def load_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")


embedder = load_embedder()

# Persistent knowledge base in session_state (auto-loads Employee Handbook on first run)
if "docs" not in st.session_state:
    st.session_state["docs"] = list(DEFAULT_DOCS)
if "uploaded_files_log" not in st.session_state:
    st.session_state["uploaded_files_log"] = []
if "web_synced" not in st.session_state:
    st.session_state["web_synced"] = False
if "handbook_loaded" not in st.session_state:
    with st.spinner("Loading Babcock Faculty & Staff Employee Handbook..."):
        handbook_docs = fetch_direct_pdf(
            EMPLOYEE_HANDBOOK_URL,
            source_label="BU Employee Handbook 2021"
        )
        if handbook_docs:
            st.session_state["docs"].extend(handbook_docs)
            st.session_state["handbook_loaded"] = True
        else:
            st.session_state["handbook_loaded"] = False

# ---------------------------------------------------------
# SIDEBAR: COLLAPSED BY DEFAULT (UPLOAD BULLETINS & STATUS)
# ---------------------------------------------------------
with st.sidebar:
    st.header("📚 Knowledge Base")
    st.caption(f"Addressing you as: **{user_title}**")
    if st.button("Change Title"):
        st.session_state.pop("user_title", None)
        st.rerun()

    st.divider()
    st.caption(f"Currently indexed passages: **{len(st.session_state['docs'])}**")

    if st.session_state["handbook_loaded"]:
        st.caption("📘 Faculty & Staff Handbook: **Loaded automatically**")
    else:
        st.caption("📘 Faculty & Staff Handbook: **Summary fallback active**")

    if st.session_state["web_synced"]:
        st.caption("🌐 Policy Hub sync: **Synced with babcock.edu.ng**")
    else:
        st.caption("🌐 Policy Hub sync: **Auto-syncs when needed**")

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

    st.divider()
    top_k = st.slider("Passages to retrieve", 1, 5, 3)

    if st.button("Reset to Default Policies"):
        st.session_state["docs"] = list(DEFAULT_DOCS)
        st.session_state["uploaded_files_log"] = []
        st.session_state["web_synced"] = False
        st.session_state.pop("handbook_loaded", None)
        st.rerun()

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
        f"Welcome, {user_title}! Ask any question about Babcock University policies, programs, or the faculty/staff handbook:"
    )
    submitted = st.form_submit_button("Search & Answer", type="primary")

if submitted and question.strip():
    with st.spinner("Searching Babcock knowledge base..."):
        # Expand abbreviations (AL, GA, HOD, FA, etc.) before vector search
        search_query = expand_query(question)
        q_vec = embedder.encode([search_query], convert_to_numpy=True)
        distances, indices = index.search(q_vec, min(top_k, len(docs)))

        # Auto-fetch from babcock.edu.ng/policies if local match is weak
        if distances[0][0] > 1.25 and not st.session_state["web_synced"]:
            with st.spinner("Information not found locally — checking babcock.edu.ng/policies..."):
                web_docs = auto_fetch_babcock_policies("https://babcock.edu.ng/policies", max_pdfs=5)
                st.session_state["web_synced"] = True
                if web_docs:
                    st.session_state["docs"].extend(web_docs)
                    docs = st.session_state["docs"]
                    texts = [d["text"] for d in docs]
                    embeddings = embedder.encode(texts, convert_to_numpy=True)
                    index = faiss.IndexFlatL2(embeddings.shape[1])
                    index.add(embeddings)
                    distances, indices = index.search(q_vec, min(top_k, len(docs)))
                    st.info(f"Auto-indexed {len(web_docs)} passages from babcock.edu.ng to answer your question.")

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
                                    "You are a warm, helpful, and knowledgeable Babcock University assistant. "
                                    "Speak naturally and concisely—address the user's exact question directly first "
                                    "(for example, if they ask 'Is an AL eligible for leave?', start with a clear, friendly "
                                    "answer explaining how it applies to an Assistant Lecturer based on the context). "
                                    "Recognize common university abbreviations: AL = Assistant Lecturer, GA = Graduate Assistant, "
                                    "LII = Lecturer II, LI = Lecturer I, SL = Senior Lecturer, HOD = Head of Department, "
                                    "FA = Failure due to Attendance, PG = Postgraduate. "
                                    "Always ground your answer in the provided context and mention the source naturally "
                                    "(e.g., 'According to the Faculty & Staff Handbook...'). If the exact detail isn't in "
                                    "the context, politely say so and suggest checking with HR, the HOD, or uploading the "
                                    "relevant policy PDF. "
                                    f"Always address the user respectfully and end your response warmly using their preferred title: '{user_title}' "
                                    f"(for example, '...I hope this helps, {user_title}.')."
                                )
                            },
                            {
                                "role": "user",
                                "content": f"Context:\n{context}\n\nOriginal Question: {question}\nExpanded Terms: {search_query}"
                            }
                        ],
                        "temperature": 0.1
                    },
                    timeout=20
                )
                answer = resp.json()["choices"][0]["message"]["content"]
            except Exception as e:
                answer = (
                    f"**API unavailable ({e}). Showing top matching excerpt ({retrieved[0]['source']}):**\n\n"
                    f"{retrieved[0]['text']}\n\n"
                    f"Please let me know if you need more details, {user_title}."
                )
        else:
            answer = (
                f"**Top matching excerpt ({retrieved[0]['source']}):**\n\n"
                f"{retrieved[0]['text']}\n\n"
                f"Please let me know if you need more details, {user_title}."
            )

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Source Citations")
        for r in retrieved:
            with st.expander(f"📄 {r['source']}"):
                st.write(r["text"])

# ---------------------------------------------------------
# FOOTER COPYRIGHT
# ---------------------------------------------------------
st.markdown(
    """
    <hr style="margin-top: 50px; margin-bottom: 10px;">
    <p style="text-align: center; color: gray; font-size: 13px;">
        © COSC947 NLP 2026. All Rights Reserved.
    </p>
    """,
    unsafe_allow_html=True
)
