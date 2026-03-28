import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bibliophile AI",
    page_icon="📖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Premium CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;1,400&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: #0e0c0a !important;
    color: #f0ebe3 !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stAppViewContainer"] {
    background:
        radial-gradient(ellipse 80% 60% at 50% -10%, rgba(180,130,60,0.18) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 80% 90%, rgba(120,80,30,0.12) 0%, transparent 60%),
        #0e0c0a !important;
    min-height: 100vh;
}

[data-testid="stHeader"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; }
.stDeployButton { display: none !important; }
#MainMenu { display: none !important; }
footer { display: none !important; }

/* ── Main container ── */
.block-container {
    max-width: 740px !important;
    padding: 0 2rem 6rem !important;
    margin: 0 auto !important;
}

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 5rem 0 3.5rem;
    position: relative;
}

.hero-eyebrow {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    color: #c8973a;
    margin-bottom: 1.2rem;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(2.8rem, 6vw, 4.2rem);
    font-weight: 700;
    line-height: 1.1;
    color: #f5ede0;
    margin-bottom: 0.4rem;
    letter-spacing: -0.02em;
}

.hero-title em {
    font-style: italic;
    color: #c8973a;
}

.hero-subtitle {
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    font-weight: 300;
    color: rgba(240,235,227,0.5);
    margin-top: 1.2rem;
    letter-spacing: 0.01em;
}

.divider {
    width: 60px;
    height: 1px;
    background: linear-gradient(90deg, transparent, #c8973a, transparent);
    margin: 2rem auto;
}

/* ── Search box ── */
.search-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: rgba(200,151,58,0.8);
    margin-bottom: 0.6rem;
    display: block;
}

[data-testid="stTextInput"] > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(200,151,58,0.25) !important;
    border-radius: 4px !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease !important;
}

[data-testid="stTextInput"] > div > div:focus-within {
    border-color: rgba(200,151,58,0.7) !important;
    box-shadow: 0 0 0 3px rgba(200,151,58,0.08), 0 0 20px rgba(200,151,58,0.06) !important;
}

[data-testid="stTextInput"] input {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.05rem !important;
    color: #f0ebe3 !important;
    background: transparent !important;
    padding: 1rem 1.2rem !important;
    caret-color: #c8973a !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: rgba(240,235,227,0.2) !important;
    font-style: italic !important;
}

/* ── Button ── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #c8973a 0%, #a87828 100%) !important;
    color: #0e0c0a !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.2em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.85rem 2rem !important;
    margin-top: 0.8rem !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(200,151,58,0.25) !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #d4a84a 0%, #b88838 100%) !important;
    box-shadow: 0 6px 28px rgba(200,151,58,0.4) !important;
    transform: translateY(-1px) !important;
}

.stButton > button:active {
    transform: translateY(0) !important;
}

/* ── Spinner ── */
[data-testid="stSpinner"] {
    color: #c8973a !important;
}

/* ── Response area ── */
.response-wrapper {
    margin-top: 3rem;
    animation: fadeUp 0.6s ease forwards;
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

.response-header {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: rgba(200,151,58,0.7);
    margin-bottom: 1.4rem;
    display: flex;
    align-items: center;
    gap: 0.8rem;
}

.response-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(200,151,58,0.3), transparent);
}

.response-body {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(200,151,58,0.12);
    border-radius: 6px;
    padding: 2rem 2.2rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.97rem;
    font-weight: 300;
    line-height: 1.85;
    color: rgba(240,235,227,0.85);
    backdrop-filter: blur(10px);
}

.response-body strong, .response-body b {
    color: #f0ebe3;
    font-weight: 500;
}

/* ── Suggestion chips ── */
.chips-label {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    color: rgba(200,151,58,0.5);
    margin: 2.5rem 0 0.9rem;
    text-align: center;
}

.chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
    margin-bottom: 2rem;
}

.chip {
    background: rgba(200,151,58,0.07);
    border: 1px solid rgba(200,151,58,0.2);
    border-radius: 100px;
    padding: 0.4rem 1rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.8rem;
    color: rgba(240,235,227,0.6);
    cursor: pointer;
    transition: all 0.25s ease;
}

.chip:hover {
    background: rgba(200,151,58,0.15);
    border-color: rgba(200,151,58,0.5);
    color: #f0ebe3;
}

/* ── Footer ── */
.app-footer {
    text-align: center;
    margin-top: 5rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.7rem;
    color: rgba(240,235,227,0.18);
    letter-spacing: 0.1em;
}
</style>
""", unsafe_allow_html=True)


# ── Load models (cached so they load only once) ───────────────────────────────
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def load_collection():
    client = chromadb.PersistentClient(path="./book_db")
    return client.get_collection("books")

@st.cache_resource
def load_groq():
    return Groq(api_key=os.environ.get("GROQ_API_KEY", ""))

model      = load_model()
collection = load_collection()
groq_client = load_groq()


# ── Recommender function ──────────────────────────────────────────────────────
def chat_recommender(user_message: str) -> str:
    query_embedding = model.encode([user_message]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=3)

    book_context = ""
    for meta, doc in zip(results["metadatas"][0], results["documents"][0]):
        book_context += (
            f"- {meta['title_and_subtitle']} by {meta['authors']} "
            f"(Rating: {meta['average_rating']})\n"
            f"  Description: {doc[:150]}...\n\n"
        )

    # Retry up to 3 times
    for attempt in range(3):
        try:
            response = groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an elegant, knowledgeable book curator with refined taste. "
                            "Recommend books from the list below with warmth and insight. "
                            "For each book explain clearly why it matches the reader's request. "
                            "Use a sophisticated but approachable tone. "
                            "Format each recommendation with the book title in bold.\n\n"
                            f"Available books:\n{book_context}"
                        ),
                    },
                    {"role": "user", "content": user_message},
                ],
                timeout=30,
            )
            return response.choices[0].message.content
        except Exception as e:
            if attempt == 2:
                return f"Sorry, could not connect to the AI service. Please try again in a moment."
            continue

# ── Hero section ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">✦ AI-Powered Reading Guide Developed by PARIKSHIT ✦</div>
    <div class="hero-title">Find Your Next<br><em>Favourite Book</em></div>
    <div class="hero-subtitle">Describe what you're in the mood for — we'll find the perfect match.</div>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# ── Suggestion chips ──────────────────────────────────────────────────────────
SUGGESTIONS = [
    "A thrilling mystery 🔍",
    "Inspiring true story 🌟",
    "Mind-bending sci-fi 🚀",
    "Cozy romance ☕",
    "Dark psychological drama 🌑",
    "Life-changing self-help 💡",
]

st.markdown('<div class="chips-label">Try a mood</div>', unsafe_allow_html=True)
chip_html = '<div class="chips">' + "".join(
    f'<div class="chip">{s}</div>' for s in SUGGESTIONS
) + '</div>'
st.markdown(chip_html, unsafe_allow_html=True)


# ── Search input ──────────────────────────────────────────────────────────────
st.markdown('<span class="search-label">Describe your perfect read</span>', unsafe_allow_html=True)
query = st.text_input(
    label="query",
    label_visibility="collapsed",
    placeholder="e.g. a haunting story about identity set in post-war Europe…",
    key="query_input",
)

search = st.button("Discover Books →")


# ── Results ───────────────────────────────────────────────────────────────────
if search and query.strip():
    with st.spinner("Curating your reading list…"):
        response = chat_recommender(query.strip())

    st.markdown('<div class="response-wrapper">', unsafe_allow_html=True)
    st.markdown('<div class="response-header">✦ &nbsp; Your Recommendations</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="response-body">{response}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif search and not query.strip():
    st.warning("Please describe what kind of book you're looking for.")


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-footer">
    Bibliophile AI &nbsp;·&nbsp; 7,000+ books &nbsp;·&nbsp; Powered by LLaMA 3
</div>
""", unsafe_allow_html=True)