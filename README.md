
# Simple AI Chatbot (Demo)

A tiny, no‑API chatbot you can demo to your professor. It uses **TF‑IDF** + **cosine similarity** (via scikit‑learn) to retrieve answers from a small FAQ knowledge base. Runs locally with **Streamlit**.

## ✨ Features
- Chat UI with message history
- Upload your own **CSV** knowledge base (`question,answer` columns)
- Add Q/A pairs live, then **Train / Update** the model
- Adjustable similarity **threshold** and **debug** mode (shows top matches)
- **Export** chat transcript as `.txt`
- No internet or external AI keys required

## 🧰 Quick Start
1. **Create & activate** a virtual environment (recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

2. **Install** requirements:

   ```bash
   pip install -r requirements.txt
   ```

3. **Run** the app:

   ```bash
   streamlit run app.py
   ```

4. Open the local URL Streamlit prints (usually `http://localhost:8501`).

## 🗂️ Customizing the Knowledge Base
- Use the sidebar **file uploader** to load a CSV with column headers: `question,answer`.
- Or expand **"Add Q/A"** to append entries during the demo, then click **Train / Update Model**.

> Tip: Keep questions concise and phrased similarly to how users might ask them.

## 📁 Folder Layout
```
simple_ai_chatbot/
  app.py
  requirements.txt
  README.md
  data/
    faq.csv    # sample knowledge base
```

## 🧪 How it works (1‑minute explanation)
- We TF‑IDF vectorize the **questions** in the KB.
- On each user message, we vectorize it and compute **cosine similarity** vs. all questions.
- If the best match score crosses a **threshold** (default 0.25), we return the paired answer.
- Otherwise we reply with an "I'm not sure" fallback. In **Debug** mode we also show the top matching questions.

## 🧯 Troubleshooting
- If the app says the knowledge base is empty, upload a CSV or use the sample in `data/faq.csv`.
- If you add entries, remember to click **Train / Update Model**.
- If ports are blocked, run Streamlit on a different port, e.g. `streamlit run app.py --server.port 8502`.

## 📄 License
MIT – do whatever you like, attribution appreciated.
