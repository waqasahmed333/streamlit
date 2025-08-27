
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from io import StringIO

st.set_page_config(page_title="Simple AI Chatbot (Demo)", page_icon="💬", layout="wide")

@st.cache_data
def load_sample_kb():
    csv_text = """question,answer,tag
What is your purpose?,I'm a simple AI chatbot demo that answers questions from a small knowledge base.,about
Who built this chatbot?,It was generated as a small demo using Streamlit + scikit-learn TF-IDF.,about
How do I customize the knowledge base?,Use the sidebar to upload a CSV with 'question' and 'answer' columns, or add entries in the form below.,howto
What file format do you accept?,A CSV file with two columns: 'question' and 'answer' (case-insensitive headers).,howto
How do I run this app?,Install requirements then run: 'streamlit run app.py' in the project folder.,howto
Can you handle small talk?,A bit! Try saying 'hi', 'thanks', or 'bye'.,about
What algorithm powers this demo?,TF-IDF retrieval with cosine similarity over the question field, then we return the paired answer.,tech
What is TF-IDF?,It is a weighting scheme that scores terms by how important they are to a document relative to a collection.,tech
What is cosine similarity?,It measures similarity between two vectors by the cosine of the angle between them.,tech
Can I edit the knowledge base?,Yes. Use the 'Add Q/A' form then click 'Train/Update Model' to refresh.,howto
What happens if you don't know the answer?,I'll say I am not sure and optionally show the top matching questions if Debug is enabled.,about
How can I export this chat?,Use the 'Export Chat' button in the sidebar to download a .txt transcript.,howto
"""
    return pd.read_csv(StringIO(csv_text))

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

class TfidfChatbot:
    def __init__(self, threshold: float = 0.25, top_k: int = 3):
        self.threshold = threshold
        self.top_k = top_k
        self.vectorizer = None
        self.matrix = None
        self.df = None

    def fit(self, df: pd.DataFrame):
        if not {"question", "answer"}.issubset(set(map(str.lower, df.columns))):
            # Try to normalize column names
            cols = {c.lower(): c for c in df.columns}
            q_col = cols.get("question")
            a_col = cols.get("answer")
            if q_col is None or a_col is None:
                raise ValueError("CSV must contain 'question' and 'answer' columns.")
            df = df.rename(columns={q_col: "question", a_col: "answer"})
        else:
            # Ensure exact names
            rename_map = {c: c.lower() for c in df.columns}
            df = df.rename(columns=rename_map)
        df = df.dropna(subset=["question", "answer"]).reset_index(drop=True)
        df["question_norm"] = df["question"].astype(str).map(normalize_text)

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.9)
        self.matrix = self.vectorizer.fit_transform(df["question_norm"].tolist())
        self.df = df

    def get_answer(self, user_text: str, debug=False):
        if self.vectorizer is None or self.matrix is None or self.df is None or self.df.empty:
            return "Knowledge base is empty. Please load or add Q/A pairs."
        query = normalize_text(user_text)
        q_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])

        suggestions = []
        top_indices = np.argsort(sims)[::-1][: self.top_k]
        for i in top_indices:
            suggestions.append((float(sims[i]), self.df.loc[i, "question"]))

        if best_score >= self.threshold:
            answer = self.df.loc[best_idx, "answer"]
        else:
            answer = "I'm not sure about that. Try rephrasing your question or add it to the knowledge base."

        if debug:
            details = {
                "best_score": round(best_score, 3),
                "top_matches": [(round(s, 3), q) for s, q in suggestions],
            }
            return answer, details
        return answer

def init_state():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "kb_df" not in st.session_state:
        st.session_state.kb_df = load_sample_kb()
    if "bot" not in st.session_state:
        st.session_state.bot = TfidfChatbot()

init_state()

st.sidebar.header("⚙️ Settings")
threshold = st.sidebar.slider("Similarity threshold", 0.0, 1.0, 0.25, 0.01)
top_k = st.sidebar.slider("Top-K suggestions (Debug)", 1, 10, 3, 1)
debug = st.sidebar.toggle("Debug mode (show matches)", value=False)
if st.sidebar.button("Reset chat"):
    st.session_state.messages = []

uploaded = st.sidebar.file_uploader("Upload knowledge base CSV", type=["csv"])
if uploaded is not None:
    try:
        df_u = pd.read_csv(uploaded)
        st.session_state.kb_df = df_u
        st.sidebar.success(f"Loaded {len(df_u)} Q/A pairs.")
    except Exception as e:
        st.sidebar.error(f"Failed to read CSV: {e}")

# Editable preview of current KB
with st.expander("📚 Current Knowledge Base (editable preview)"):
    st.dataframe(st.session_state.kb_df, use_container_width=True)

# Add Q/A form
with st.expander("➕ Add Q/A"):
    with st.form("add_qa"):
        new_q = st.text_input("Question")
        new_a = st.text_area("Answer", height=100)
        add = st.form_submit_button("Add to KB")
        if add:
            if new_q.strip() and new_a.strip():
                st.session_state.kb_df = pd.concat(
                    [st.session_state.kb_df, pd.DataFrame([{"question": new_q, "answer": new_a}])],
                    ignore_index=True
                )
                st.success("Added! Don't forget to (re)train the model.")
            else:
                st.warning("Please provide both a question and an answer.")

if st.sidebar.button("Train / Update Model"):
    try:
        st.session_state.bot = TfidfChatbot(threshold=threshold, top_k=top_k)
        st.session_state.bot.fit(st.session_state.kb_df)
        st.sidebar.success("Model trained on current KB.")
    except Exception as e:
        st.sidebar.error(f"Training error: {e}")

# Export chat
def export_chat_txt():
    lines = []
    for m in st.session_state.messages:
        role = m["role"]
        text = m["content"].replace("\n", " ").strip()
        lines.append(f"{role.upper()}: {text}")
    return "\n".join(lines).encode("utf-8")

st.sidebar.download_button(
    label="⬇️ Export Chat (.txt)",
    data=export_chat_txt(),
    file_name="chat_transcript.txt",
    mime="text/plain",
)

# Header
st.title("💬 Simple AI Chatbot (Demo)")
st.caption("Streamlit + scikit-learn TF-IDF • Upload your own FAQ CSV or add entries live • No external API required")

# Basic small talk hooks
def small_talk(user_text: str):
    t = user_text.lower().strip()
    if any(greet in t for greet in ["hi", "hello", "salam", "assalam", "hey"]):
        return "Hi! How can I help you today?"
    if "thank" in t:
        return "You're welcome! Anything else I can help with?"
    if any(bye in t for bye in ["bye", "goodbye", "khuda hafiz"]):
        return "Goodbye! 👋"
    return None

# Ensure model is fitted at least once
if st.session_state.bot.vectorizer is None:
    try:
        st.session_state.bot.fit(st.session_state.kb_df)
    except Exception as e:
        st.error(f"Initialization error: {e}")

# Chat history display
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
prompt = st.chat_input("Type your message...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Small talk check
    reply = small_talk(prompt)
    if reply is None:
        # Retrieval answer
        if debug:
            ans, details = st.session_state.bot.get_answer(prompt, debug=True)
            reply = ans
        else:
            reply = st.session_state.bot.get_answer(prompt)

    # Render assistant message
    with st.chat_message("assistant"):
        st.markdown(reply)
        if debug and isinstance(reply, str):
            # If debug was requested and we computed details, recompute for display
            try:
                _, details = st.session_state.bot.get_answer(prompt, debug=True)
                st.code(details, language="json")
            except Exception:
                pass

    st.session_state.messages.append({"role": "assistant", "content": reply})
