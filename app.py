import io
import json
import re
import sqlite3
import chromadb
import numpy as np
import soundfile as sf
import streamlit as st
from fpdf import FPDF
from openai import OpenAI

DB_PATH = "script_studio.db"
CHROMA_PATH = "./chroma_script_db"
MAX_PAGES = 60
XAI_BASE_URL = "https://api.x.ai/v1"

# ------------------------------------------------------------------
# 1. SQLite Storage (Pages + Summaries + State Ledger + Scene Schedule)
# ------------------------------------------------------------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS pages (
            page_num INTEGER PRIMARY KEY,
            content TEXT NOT NULL,
            summary TEXT DEFAULT ''
        )
    """)
    try:
        c.execute("ALTER TABLE pages ADD COLUMN summary TEXT DEFAULT ''")
    except sqlite3.OperationalError:
        pass

    c.execute("""
        CREATE TABLE IF NOT EXISTS project_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def get_meta(key: str, default: str = "") -> str:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT value FROM project_meta WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row[0] if row else default

def set_meta(key: str, value: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO project_meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()
    conn.close()

def extract_uploaded_bible(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(uploaded_file)
            return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
        except ImportError:
            st.error("Missing dependency: run `pip install pypdf` to read PDF Concept Bibles.")
            return ""
    return uploaded_file.read().decode("utf-8", errors="replace").strip()

def get_page(page_num: int) -> str:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT content FROM pages WHERE page_num = ?", (page_num,)).fetchone()
    conn.close()
    return row[0] if row else ""

def get_page_summary(page_num: int) -> str:
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute("SELECT summary FROM pages WHERE page_num = ?", (page_num,)).fetchone()
    conn.close()
    return row[0] if row and row[0] else ""

def get_all_pages():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT page_num, content FROM pages ORDER BY page_num").fetchall()
    conn.close()
    return [(p, t) for p, t in rows if t.strip()]

def clear_all_pages():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM pages")
    conn.commit()
    conn.close()
    set_meta("state_ledger", "")
    set_meta("scene_schedule", "[]")
    try:
        col = get_chroma_collection()
        existing = col.get()
        if existing["ids"]:
            col.delete(ids=existing["ids"])
    except Exception:
        pass

def save_page(page_num: int, content: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO pages (page_num, content) VALUES (?, ?) "
        "ON CONFLICT(page_num) DO UPDATE SET content = excluded.content",
        (page_num, content),
    )
    conn.commit()
    conn.close()
    index_page_in_chroma(page_num, content)

def save_page_summary(page_num: int, summary: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE pages SET summary = ? WHERE page_num = ?", (summary.strip(), page_num))
    conn.commit()
    conn.close()

def get_story_so_far(up_to_page: int) -> str:
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT page_num, summary FROM pages WHERE page_num < ? ORDER BY page_num",
        (up_to_page,),
    ).fetchall()
    conn.close()
    lines = [f"Page {p}: {s}" for p, s in rows if s and s.strip()]
    return "\n".join(lines) if lines else "No previous pages yet."

# ------------------------------------------------------------------
# 2. Vector Memory (ChromaDB) for Long-Range 60-Page Continuity
# ------------------------------------------------------------------
@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name="screenplay_pages")

def index_page_in_chroma(page_num: int, content: str):
    col = get_chroma_collection()
    doc_id = f"page_{page_num}"
    if content.strip():
        col.upsert(
            ids=[doc_id],
            documents=[content],
            metadatas=[{"page_num": page_num}],
        )
    else:
        try:
            col.delete(ids=[doc_id])
        except Exception:
            pass

def retrieve_relevant_pages(query: str, current_num: int, n_results: int = 3) -> str:
    col = get_chroma_collection()
    if col.count() == 0:
        return "No earlier pages indexed yet."
    results = col.query(
        query_texts=[query],
        n_results=min(n_results + 2, col.count()),
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    snippets = []
    for doc, meta in zip(docs, metas):
        p = meta.get("page_num", -1)
        if p in (current_num, current_num - 1):
            continue
        snippets.append(f"[Page {p}]\n{doc[:800]}")
        if len(snippets) >= n_results:
            break
    return "\n\n".join(snippets) if snippets else "No additional callbacks found."

# ------------------------------------------------------------------
# 3. Local Kokoro TTS ("Adam" voice - am_adam)
# ------------------------------------------------------------------
@st.cache_resource
def load_tts_pipeline():
    from kokoro import KPipeline
    return KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")

def synthesize_adam_wav(text: str) -> bytes:
    pipeline = load_tts_pipeline()
    audio_chunks = []
    for _, _, audio in pipeline(text, voice="am_adam"):
        audio_chunks.append(audio)
    if not audio_chunks:
        return b""
    full_audio = np.concatenate(audio_chunks)
    buf = io.BytesIO()
    sf.write(buf, full_audio, 24000, format="WAV")
    return buf.getvalue()

# ------------------------------------------------------------------
# 4. Screenplay PDF Export (Courier 12pt, Standard Margins)
# ------------------------------------------------------------------
def build_screenplay_pdf(title: str, pages_data: list) -> bytes:
    pdf = FPDF(format="Letter", unit="in")
    pdf.set_auto_page_break(auto=True, margin=1.0)

    def safe_text(s: str) -> str:
        replacements = {
            "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
            "\u2014": "--", "\u2013": "-", "\u2026": "...",
        }
        for k, v in replacements.items():
            s = s.replace(k, v)
        return s.encode("latin-1", "replace").decode("latin-1")

    pdf.add_page()
    pdf.set_font("Courier", "B", 18)
    pdf.ln(3.5)
    pdf.cell(0, 0.4, safe_text(title.upper() or "UNTITLED SCREENPLAY"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Courier", "", 12)
    pdf.ln(0.3)
    pdf.cell(0, 0.3, "Written in Script Studio", align="C", new_x="LMARGIN", new_y="NEXT")

    for page_num, content in pages_data:
        pdf.add_page()
        pdf.set_font("Courier", "", 10)
        pdf.set_xy(0.5, 0.45)
        pdf.cell(7.5, 0.25, f"{page_num}.", align="R")

        pdf.set_xy(1.5, 1.0)
        pdf.set_font("Courier", "", 12)
        for line in safe_text(content).splitlines():
            stripped = line.strip()
            if not stripped:
                pdf.ln(0.18)
                continue
            is_heading = stripped.startswith(("INT.", "EXT.", "INT/EXT.", "EST."))
            is_char_name = stripped.isupper() and len(stripped) <= 35 and not is_heading and not stripped.endswith((".", "!", "?"))
            if is_heading:
                pdf.set_font("Courier", "B", 12)
                pdf.set_x(1.5)
                pdf.multi_cell(6.0, 0.2, stripped)
                pdf.set_font("Courier", "", 12)
            elif is_char_name:
                pdf.set_x(3.5)
                pdf.multi_cell(4.0, 0.2, stripped)
            elif stripped.startswith("(") and stripped.endswith(")"):
                pdf.set_x(3.0)
                pdf.multi_cell(3.5, 0.2, stripped)
            else:
                pdf.set_x(1.5)
                pdf.multi_cell(6.0, 0.2, stripped)

    return bytes(pdf.output())

# ------------------------------------------------------------------
# 5. Systemic Constraints: Per-Scene Caps, Checklist & Hard-Stop
# ------------------------------------------------------------------
def build_scene_schedule(client: OpenAI, model_choice: str, concept_bible: str, total_pages: int) -> list:
    """
    Creates an explicit per-scene hard page budget (start_page, end_page)
    and mandatory scene checklist covering the entire Concept Bible arc.
    """
    prompt = f"""Break the following CONCEPT BIBLE into a complete, ordered list of scenes for a {total_pages}-page screenplay.
Assign EVERY scene an exact, contiguous start_page and end_page so that:
- Scene 1 starts on page 1.
- The final scene ends on page {total_pages}.
- Every major beat/scene from the Concept Bible is included.
- No scene is given excessive pages unless it is a major set-piece.

CONCEPT BIBLE:
\"\"\"{concept_bible}\"\"\"

Respond with valid JSON ONLY using this exact schema:
{{
  "scenes": [
    {{
      "scene_id": 1,
      "title": "Short descriptive scene title",
      "location": "INT./EXT. LOCATION - TIME",
      "start_page": 1,
      "end_page": 2,
      "required_beat": "1-sentence description of the exact plot beat that MUST happen in this scene",
      "completed": false
    }}
  ]
}}"""
    resp = client.chat.completions.create(
        model=model_choice,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    data = json.loads(resp.choices[0].message.content)
    return data.get("scenes", [])

def get_active_scene_directive(schedule: list, page_num: int, total_pages: int) -> tuple:
    """Returns (active_scene_dict, directive_text) enforcing hard per-scene caps and mandatory checklist."""
    if not schedule:
        return None, f"Page {page_num} of {total_pages}. Follow the Concept Bible arc sequentially."

    active = None
    for sc in schedule:
        if sc["start_page"] <= page_num <= sc["end_page"]:
            active = sc
            break
    if not active:
        active = schedule[-1]

    # Mandatory checklist check: list any earlier required scenes not yet marked completed
    uncompleted_prior = [
        f"Scene {s['scene_id']}: {s['title']} ({s['required_beat']})"
        for s in schedule
        if s["scene_id"] < active["scene_id"] and not s.get("completed", False)
    ]
    is_final_scene = (active["scene_id"] == schedule[-1]["scene_id"])
    checklist_warning = ""
    if is_final_scene and uncompleted_prior:
        checklist_warning = (
            "MANDATORY SCENE CHECKLIST GATE: You are NOT allowed to finish the script until these missing prior beats are included:\n- "
            + "\n- ".join(uncompleted_prior)
            + "\nWeave them in concisely before triggering the final transition."
        )

    is_last_page_of_scene = (page_num == active["end_page"])
    cap_rule = (
        f"HARD SCENE CAP REACHED: This is the FINAL page ({page_num}/{active['end_page']}) of Scene {active['scene_id']}. "
        "You MUST conclude this scene's required beat on this page so the next page can advance to the next scene."
        if is_last_page_of_scene
        else f"Page {page_num} of Scene {active['scene_id']} (budget: Pages {active['start_page']}–{active['end_page']}). "
             "Escalate the stakes, change spatial blocking, or shift the tactical state—do not stall."
    )

    directive = (
        f"ACTIVE SCENE {active['scene_id']}: {active['title']} ({active['location']})\n"
        f"REQUIRED BEAT: {active['required_beat']}\n"
        f"{cap_rule}\n"
        f"{checklist_warning}"
    ).strip()

    return active, directive

def enforce_hard_stop(page_text: str, stop_line: str) -> str:
    """Physically trims anything generated after the designated final transition line."""
    clean_stop = stop_line.strip().rstrip(".").upper()
    if not clean_stop:
        return page_text
    pattern = re.compile(rf"({re.escape(clean_stop)}\.?)", re.IGNORECASE)
    match = pattern.search(page_text)
    if match:
        return page_text[:match.end()].strip()
    return page_text

# ------------------------------------------------------------------
# 6. xAI Grok Client, Summarizer, State Ledger, Generator & Edit
# ------------------------------------------------------------------
def get_xai_client(api_key: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=XAI_BASE_URL)

def summarize_page(client: OpenAI, page_num: int, page_text: str) -> str:
    resp = client.chat.completions.create(
        model="grok-3-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "Summarize what happens on this screenplay page in 1-2 crisp, factual sentences. "
                    "Focus on plot beats, character decisions, new clues/props, and emotional shifts. No filler."
                ),
            },
            {"role": "user", "content": f"PAGE {page_num}:\n{page_text}"},
        ],
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()

def update_state_ledger(client: OpenAI, page_num: int, current_ledger: str, page_text: str) -> str:
    resp = client.chat.completions.create(
        model="grok-3-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "You maintain a strict chronological Continuity State Ledger for a screenplay. "
                    "Update the ledger based ONLY on events that have physically occurred up through this page. "
                    "Track: character injuries/scars, props/items acquired or lost, physical condition, and character locations. "
                    "Keep it concise and bulleted. Do NOT invent future events."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"PREVIOUS LEDGER (through Page {page_num - 1}):\n"
                    f"{current_ledger if current_ledger else '(Empty - start of script)'}\n\n"
                    f"NEW PAGE {page_num}:\n{page_text}\n\n"
                    "Return the updated Continuity State Ledger:"
                ),
            },
        ],
        temperature=0.1,
    )
    return (resp.choices[0].message.content or "").strip()

def generate_full_script(
    client: OpenAI,
    model_choice: str,
    total_pages: int,
    concept_bible: str,
    animation_mode: bool,
    hard_stop_line: str,
    progress_bar,
    status_text,
):
    clear_all_pages()

    status_text.info("Building per-scene page budget & mandatory checklist from Concept Bible...")
    schedule = build_scene_schedule(client, model_choice, concept_bible, total_pages)
    set_meta("scene_schedule", json.dumps(schedule))

    prev_page_text = ""
    current_ledger = ""

    for p in range(1, total_pages + 1):
        status_text.info(f"Generating page {p} of {total_pages}...")
        story_so_far = get_story_so_far(p)
        recalled = retrieve_relevant_pages(prev_page_text or concept_bible[:500], p) if p > 2 else "None yet."
        active_scene, scene_directive = get_active_scene_directive(schedule, p, total_pages)

        visual_rule = (
            "ANIMATION / VISUAL ACTION EXPANSION MODE IS ON: When filling page length without adding new plot beats, "
            "expand choreography, spatial blocking, camera framing, movement timing, and environmental detail inside existing scenes. "
            "Do NOT invent filler scenes or repetitive dialogue."
            if animation_mode
            else "Keep action lines crisp, visual, and cinematic—do not invent filler scenes."
        )

        hard_stop_rule = (
            f"HARD-STOP TERMINATION RULE: This is the final page. End immediately on the exact transition '{hard_stop_line}'. "
            "FORBID any scenes, codas, flashbacks, memory beats, tags, or epilogues after that line."
            if p == total_pages
            else "Do NOT end the script or write an epilogue yet."
        )

        system_prompt = f"""You are a screenwriter adapting the user's CONCEPT BIBLE into a {total_pages}-page screenplay in crisp plain-text Fountain format.

MASTER CONCEPT BIBLE (follow this arc, characters, quirks, and world faithfully):
\"\"\"
{concept_bible}
\"\"\"

PER-SCENE PAGE CAP & MANDATORY CHECKLIST:
{scene_directive}

CHRONOLOGICAL CONTINUITY STATE LEDGER (physical facts as of Page {p - 1}):
{current_ledger if current_ledger else "None yet—script is starting."}
RULE: NEVER leak future injuries, scars, props, or reveals that have not occurred yet.

INTRA-SCENE PROGRESSION / ANTI-LOOP RULE:
FORBID repeating the same physical action, combat exchange, or damage/injury descriptor more than twice within a single scene. Every new page inside a scene must escalate the stakes, change the spatial blocking, or shift the tactical state.

THE STORY SO FAR (ordered summary of every prior page):
{story_so_far}

VISUAL ACTION & PACING:
{visual_rule}

HARD-STOP RULE:
{hard_stop_rule}

RELEVANT EARLIER PAGES (from vector memory for callbacks/continuity):
{recalled}

PREVIOUS PAGE (Page {p - 1}) VERBATIM:
{prev_page_text if prev_page_text else "This is Page 1."}

OUTPUT RULES:
- Output ONLY the screenplay text for Page {p} (~250-350 words).
- Use ALL CAPS scene headings (INT./EXT.), action lines, and ALL CAPS character names above dialogue.
- Do not include commentary, page numbers, or markdown code fences."""

        resp = client.chat.completions.create(
            model=model_choice,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Write Page {p} of {total_pages}, strictly following the active Scene Cap, Anti-Loop Rule, and State Ledger."},
            ],
            temperature=0.72,
        )
        page_text = (resp.choices[0].message.content or "").strip()

        if p == total_pages and hard_stop_line.strip():
            page_text = enforce_hard_stop(page_text, hard_stop_line)

        save_page(p, page_text)

        page_sum = summarize_page(client, p, page_text)
        save_page_summary(p, page_sum)

        current_ledger = update_state_ledger(client, p, current_ledger, page_text)
        set_meta("state_ledger", current_ledger)

        # Mark active scene completed once we hit its hard end_page cap
        if active_scene and p >= active_scene["end_page"]:
            for sc in schedule:
                if sc["scene_id"] == active_scene["scene_id"]:
                    sc["completed"] = True
            set_meta("scene_schedule", json.dumps(schedule))

        prev_page_text = page_text
        progress_bar.progress(p / total_pages, text=f"Completed page {p} of {total_pages}")

    status_text.success(f"Generation complete. All {total_pages} pages saved with Scene Checklist and State Ledger.")

def build_edit_system_prompt(mode: str, page_num: int, concept_bible: str, animation_mode: bool, state_ledger: str, story_so_far: str, prev_page: str, curr_page: str, recalled: str) -> str:
    mode_instructions = {
        "Polish & Format": (
            "Keep the user's plot, jokes, and dialogue intent intact, but polish the prose and format it cleanly "
            "into crisp Fountain screenplay format (ALL CAPS scene headings, action lines, ALL CAPS character names above dialogue). "
            "Output ONLY the polished screenplay text for this page."
        ),
        "Brainstorm / Organize (Don't Overwrite Page)": (
            "Act as a sharp writer's room partner. Help the user organize their thoughts, untangle plot logic "
            "against their Concept Bible, or pitch 2-3 options for the scene. Keep it concise, bulleted, and conversational."
        ),
    }

    anim_rule = "Visual Action Expansion Mode is ON: favor choreography, blocking, framing, and environmental detail." if animation_mode else ""

    return f"""You are a collaborative screenwriting partner helping a writer view, polish, and edit their screenplay.

MODE: {mode}
{mode_instructions[mode]}
{anim_rule}

MASTER CONCEPT BIBLE:
{concept_bible if concept_bible else "None uploaded yet."}

CONTINUITY STATE LEDGER:
{state_ledger if state_ledger else "None recorded yet."}

THE STORY SO FAR:
{story_so_far}

RELEVANT EARLIER PAGES (from vector memory):
{recalled}

PREVIOUS PAGE (Page {page_num - 1}) VERBATIM:
{prev_page if prev_page else "This is Page 1."}

CURRENT PAGE (Page {page_num}) DRAFT:
{curr_page if curr_page else "(Empty page)"}
"""

def request_surgical_edit(client: OpenAI, model_choice: str, curr_page: str, target_snippet: str, instruction: str) -> dict:
    prompt = f"""You are a precise screenplay editor. The user likes the rest of the page and wants ONLY a targeted change.

CURRENT PAGE:
\"\"\"{curr_page}\"\"\"

TARGET SECTION (if provided):
\"\"\"{target_snippet or '(Locate the relevant lines in CURRENT PAGE)'}\"\"\"

USER REQUEST:
{instruction}

Respond with valid JSON ONLY using this exact schema:
{{
  "original": "exact verbatim text copied from CURRENT PAGE to replace",
  "replacement": "the new text that replaces it",
  "note": "brief 1-sentence explanation of the change"
}}"""
    resp = client.chat.completions.create(
        model=model_choice,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)

# ------------------------------------------------------------------
# 7. Streamlit UI (High-Contrast Dark Mode + Screen-Reader Friendly)
# ------------------------------------------------------------------
st.set_page_config(page_title="Script Studio — Grok + Accessible Dark Mode", layout="wide")

st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"],
    [data-testid="stSidebar"], [data-testid="stSidebarContent"] {
        background-color: #000000 !important;
        color: #FFFFFF !important;
    }
    h1, h2, h3, h4, h5, h6, p, label, span, div, li {
        color: #FFFFFF !important;
    }
    textarea, input, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea,
    [data-baseweb="select"] > div {
        background-color: #0D0D0D !important;
        color: #FFFFFF !important;
        border: 1px solid #555555 !important;
    }
    textarea {
        font-family: "Courier New", Courier, monospace !important;
        font-size: 16px !important;
        line-height: 1.55 !important;
    }
    button:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible,
    [tabindex]:focus-visible {
        outline: 3px solid #FFD700 !important;
        outline-offset: 2px !important;
    }
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        background-color: #141414 !important;
        color: #FFFFFF !important;
        border: 1px solid #666666 !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
        background-color: #2A2A2A !important;
        border-color: #FFFFFF !important;
    }
    pre, code, [data-testid="stChatMessage"] {
        background-color: #0D0D0D !important;
        color: #FFFFFF !important;
        border: 1px solid #444444 !important;
        border-radius: 6px;
    }
    [data-testid="stExpander"], [data-testid="stFileUploader"] section {
        background-color: #0A0A0A !important;
        border: 1px solid #444444 !important;
    }
    hr {
        border-color: #444444 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

init_db()

if "page_num" not in st.session_state:
    st.session_state.page_num = 1
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None
if "pending_edit" not in st.session_state:
    st.session_state.pending_edit = None

st.title("Script Studio")
st.caption("Upload a Concept Bible, enforce per-scene page caps & continuity tracking with xAI Grok, listen with Adam TTS, and make targeted edits.")

# ---- Sidebar ----
with st.sidebar:
    st.header("Concept Bible and Generation")
    script_title = st.text_input(
        "Script Title",
        value=get_meta("title", "Untitled Script"),
        help="Used on the PDF cover page and download filename.",
    )
    if script_title != get_meta("title", "Untitled Script"):
        set_meta("title", script_title)

    uploaded_bible = st.file_uploader(
        "Upload Concept Bible (TXT, MD, or PDF)",
        type=["txt", "md", "pdf"],
        help="Upload your full story arc, characters, and world notes.",
    )
    if uploaded_bible is not None:
        extracted = extract_uploaded_bible(uploaded_bible)
        if extracted:
            set_meta("concept_bible", extracted)
            set_meta("concept_bible_name", uploaded_bible.name)
            st.success(f"Loaded Concept Bible: {uploaded_bible.name} ({len(extracted)} characters).")

    concept_bible = get_meta("concept_bible", "")
    bible_name = get_meta("concept_bible_name", "")
    if concept_bible:
        with st.expander(f"Active Concept Bible: {bible_name or 'Saved'} ({len(concept_bible)} characters)"):
            st.text(concept_bible[:1500] + ("..." if len(concept_bible) > 1500 else ""))
            if st.button("Clear Concept Bible"):
                set_meta("concept_bible", "")
                set_meta("concept_bible_name", "")
                st.rerun()

    st.divider()
    st.header("Script Constraints")
    target_pages = st.slider(
        "Target Script Length in Pages",
        min_value=1,
        max_value=MAX_PAGES,
        value=10,
        help="Every scene from your Concept Bible will receive an exact start and end page budget within this total.",
    )
    hard_stop_line = st.text_input(
        "Hard-Stop Final Transition Line",
        value=get_meta("hard_stop_line", "HARD CUT TO BLACK."),
        help="On the final page, generation halts immediately after this line with zero codas or epilogues.",
    )
    if hard_stop_line != get_meta("hard_stop_line", "HARD CUT TO BLACK."):
        set_meta("hard_stop_line", hard_stop_line)

    animation_mode = st.checkbox(
        "Animation / Visual Action Expansion Mode",
        value=(get_meta("animation_mode", "0") == "1"),
        help="Expands choreography, spatial blocking, camera framing, and environmental detail instead of adding filler scenes.",
    )
    set_meta("animation_mode", "1" if animation_mode else "0")

    api_key = st.text_input(
        "xAI Grok API Key",
        type="password",
        placeholder="xai-...",
        help="Paste your xAI API key starting with xai-.",
    )
    model_choice = st.selectbox(
        "xAI Grok Model",
        ["grok-3", "grok-3-mini", "grok-2-1212"],
        index=0,
        help="grok-3 offers the strongest writing; grok-3-mini is faster and cheaper.",
    )

    if st.button("Generate Script from Bible", use_container_width=True):
        if not api_key:
            st.warning("Please paste your xAI Grok API key first.")
        elif not concept_bible:
            st.warning("Please upload your Concept Bible first.")
        else:
            prog = st.progress(0.0, text="Starting script generation...")
            stat = st.empty()
            client = get_xai_client(api_key)
            generate_full_script(
                client, model_choice, target_pages, concept_bible,
                animation_mode, hard_stop_line, prog, stat,
            )
            st.session_state.page_num = 1
            st.session_state.audio_bytes = None
            st.session_state.pending_edit = None
            st.rerun()

    # Live Scene Schedule & Mandatory Checklist Viewer
    try:
        saved_schedule = json.loads(get_meta("scene_schedule", "[]"))
    except Exception:
        saved_schedule = []
    if saved_schedule:
        with st.expander(f"Scene Checklist & Page Caps ({len(saved_schedule)} scenes)"):
            for sc in saved_schedule:
                status_label = "DONE" if sc.get("completed") else "PENDING"
                st.write(f"**[{status_label}] Scene {sc['scene_id']} (Pages {sc['start_page']}–{sc['end_page']}):** {sc['title']}")

    state_ledger = get_meta("state_ledger", "")
    if state_ledger:
        with st.expander("Continuity State Ledger (Injuries, Props, Locations)"):
            st.text(state_ledger)

    st.divider()
    st.header("Reset or Start New Project")
    wipe_bible = st.checkbox(
        "Also clear Concept Bible",
        value=False,
        help="Leave unchecked to keep your Concept Bible when clearing generated pages.",
    )
    if st.button("Clear Memory", use_container_width=True):
        clear_all_pages()
        st.session_state.page_num = 1
        st.session_state.chat_history = []
        st.session_state.audio_bytes = None
        st.session_state.pending_edit = None
        if wipe_bible:
            set_meta("concept_bible", "")
            set_meta("concept_bible_name", "")
            set_meta("title", "Untitled Script")
        st.success("Memory cleared. Ready for a new project.")
        st.rerun()

    st.divider()
    st.header("Export Full Script")
    all_pages = get_all_pages()
    total_saved = len(all_pages)
    if all_pages:
        pdf_bytes = build_screenplay_pdf(script_title, all_pages)
        st.download_button(
            label=f"Download Screenplay PDF ({total_saved} pages)",
            data=pdf_bytes,
            file_name=f"{script_title.lower().replace(' ', '_')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.caption("Generate a script to enable PDF export.")

# ---- Main Layout: Script Viewer (Left) | AI Edit Chat (Right) ----
col_script, col_chat = st.columns([1.3, 1], gap="large")

display_total = max(total_saved, 1)
current_num = min(st.session_state.page_num, display_total)
st.session_state.page_num = current_num
saved_text = get_page(current_num)
page_summary = get_page_summary(current_num)

with col_script:
    st.header(f"Script Viewer — Page {current_num} of {display_total}" if total_saved else "Script Viewer — No Script Generated Yet")

    jump = st.number_input(
        "Jump to page number",
        min_value=1,
        max_value=display_total,
        value=current_num,
        disabled=(total_saved == 0),
        help="Enter a page number to jump directly to it.",
    )
    if jump != current_num:
        st.session_state.page_num = int(jump)
        st.session_state.audio_bytes = None
        st.session_state.pending_edit = None
        st.rerun()

    if page_summary:
        st.info(f"Page {current_num} Summary: {page_summary}")

    nav1, nav2, nav3, nav4 = st.columns(4)
    with nav1:
        if st.button("Previous Page", disabled=current_num <= 1, use_container_width=True):
            st.session_state.page_num -= 1
            st.session_state.audio_bytes = None
            st.session_state.pending_edit = None
            st.rerun()
    with nav2:
        if st.button("Next Page", disabled=current_num >= display_total, use_container_width=True):
            st.session_state.page_num += 1
            st.session_state.audio_bytes = None
            st.session_state.pending_edit = None
            st.rerun()
    with nav3:
        if st.button("Save Manual Edits", disabled=(total_saved == 0), use_container_width=True):
            new_text = st.session_state[f"editor_{current_num}"]
            save_page(current_num, new_text)
            if api_key and new_text.strip():
                save_page_summary(current_num, summarize_page(get_xai_client(api_key), current_num, new_text))
            st.success(f"Saved edits to Page {current_num}.")
            st.rerun()
    with nav4:
        listen_clicked = st.button("Listen with Adam TTS", use_container_width=True, disabled=not saved_text)

    if listen_clicked and saved_text:
        with st.spinner("Generating audio for this page with Adam TTS..."):
            try:
                st.session_state.audio_bytes = synthesize_adam_wav(saved_text)
            except Exception as e:
                st.error(f"Kokoro TTS error: {e}")

    if st.session_state.audio_bytes:
        st.caption(f"Audio playback for Page {current_num} (Adam voice):")
        st.audio(st.session_state.audio_bytes, format="audio/wav", autoplay=True)

    st.text_area(
        f"Screenplay text for Page {current_num} (editable)",
        value=saved_text,
        height=520,
        key=f"editor_{current_num}",
        placeholder="Upload your Concept Bible in the sidebar, configure your constraints, and click Generate Script from Bible.",
    )

with col_chat:
    st.header("Co-Writer Edit Chat")
    mode = st.selectbox(
        "Edit Mode",
        [
            "Targeted Edit",
            "Polish & Format",
            "Brainstorm / Organize (Don't Overwrite Page)",
        ],
        index=0,
        help="Targeted Edit proposes a surgical change with Accept or Discard. Brainstorm never overwrites the page.",
    )

    target_snippet = ""
    if mode == "Targeted Edit":
        target_snippet = st.text_area(
            "Exact section to change (optional)",
            height=75,
            placeholder="Paste the exact lines you want changed, or leave blank and describe the change in chat below.",
        )

    if st.session_state.pending_edit:
        edit = st.session_state.pending_edit
        st.info(f"Proposed Edit: {edit.get('note', '')}")
        c_old, c_new = st.columns(2)
        with c_old:
            st.subheader("Current Text")
            st.code(edit["original"], language="text")
        with c_new:
            st.subheader("Suggested Replacement")
            st.code(edit["replacement"], language="text")
        b_acc, b_rej = st.columns(2)
        with b_acc:
            if st.button("Accept Change", use_container_width=True):
                curr = get_page(current_num)
                if edit["original"] in curr:
                    updated = curr.replace(edit["original"], edit["replacement"], 1)
                    save_page(current_num, updated)
                    if api_key:
                        save_page_summary(current_num, summarize_page(get_xai_client(api_key), current_num, updated))
                    st.session_state.audio_bytes = None
                    st.session_state.chat_history.append(("assistant", f"Applied edit to Page {current_num} and refreshed summary."))
                else:
                    st.warning("Could not find that exact original text on the page. Did you edit it manually?")
                st.session_state.pending_edit = None
                st.rerun()
        with b_rej:
            if st.button("Discard Change", use_container_width=True):
                st.session_state.pending_edit = None
                st.rerun()

    st.subheader("Conversation History")
    chat_box = st.container(height=340)
    with chat_box:
        for role, msg in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(msg)

    user_prompt = st.chat_input(f"Ask to edit or discuss Page {current_num}...")
    if user_prompt:
        if not api_key:
            st.warning("Please paste your xAI Grok API key in the sidebar first.")
        elif total_saved == 0:
            st.warning("Please generate a script first using the sidebar.")
        else:
            st.session_state.chat_history.append(("user", f"[{mode}] {user_prompt}"))
            live_curr_text = st.session_state.get(f"editor_{current_num}", saved_text)
            client = get_xai_client(api_key)

            if mode == "Targeted Edit":
                with st.spinner("Finding exact surgical edit..."):
                    edit = request_surgical_edit(client, model_choice, live_curr_text, target_snippet, user_prompt)
                st.session_state.pending_edit = edit
                st.rerun()
            else:
                prev_page_text = get_page(current_num - 1) if current_num > 1 else ""
                story_so_far = get_story_so_far(current_num)
                recalled_context = retrieve_relevant_pages(user_prompt + " " + live_curr_text, current_num)
                messages = [
                    {
                        "role": "system",
                        "content": build_edit_system_prompt(
                            mode, current_num, concept_bible,
                            animation_mode, state_ledger, story_so_far,
                            prev_page_text, live_curr_text, recalled_context,
                        ),
                    },
                    {"role": "user", "content": user_prompt},
                ]
                with chat_box:
                    with st.chat_message("assistant"):
                        stream = client.chat.completions.create(
                            model=model_choice,
                            messages=messages,
                            stream=True,
                            temperature=0.75,
                        )
                        full_response = ""
                        placeholder = st.empty()
                        for chunk in stream:
                            delta = chunk.choices[0].delta.content or ""
                            full_response += delta
                            placeholder.markdown(full_response)

                if mode == "Brainstorm / Organize (Don't Overwrite Page)":
                    st.session_state.chat_history.append(("assistant", full_response))
                else:
                    cleaned = full_response.strip()
                    save_page(current_num, cleaned)
                    save_page_summary(current_num, summarize_page(client, current_num, cleaned))
                    st.session_state.chat_history.append(("assistant", f"Updated and saved Page {current_num} (summary refreshed)."))
                    st.session_state.audio_bytes = None
                st.rerun()
