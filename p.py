
import os
import json
import time
import html
import requests
import faiss
import numpy as np
import streamlit as st

from collections import defaultdict
from sentence_transformers import SentenceTransformer

# ==================== STREAMLIT CONFIG ====================

st.set_page_config(
    page_title="KIBA",
    page_icon="🧠",
    layout="centered"
)

st.subheader("by Evans")

st.markdown("""
<style>
body {
    background-color:#0b0f19;
    color:#e6e6e6;
    font-family:'Segoe UI',sans-serif;
}
.stTextArea textarea {
    background:rgba(255,255,255,0.05);
    color:#e6e6e6;
    border:1px solid rgba(255,255,255,0.2);
    border-radius:8px;
    padding:6px;
}
.stButton button {
    background:rgba(255,255,255,0.05);
    color:#e6e6e6;
    border:1px solid rgba(255,255,255,0.2);
    border-radius:8px;
    font-weight:bold;
}
.stButton button:hover {
    background:rgba(255,255,255,0.1);
}
.user {
    background:rgba(255,255,255,0.05);
    padding:10px;
    border-radius:12px;
    margin-bottom:8px;
    border-left:4px solid rgba(255,255,255,0.2);
    overflow-wrap:anywhere;
}
.ai {
    background:rgba(255,255,255,0.08);
    padding:10px;
    border-radius:12px;
    margin-bottom:12px;
    border-left:4px solid rgba(255,255,255,0.3);
    overflow-wrap:anywhere;
}
::-webkit-scrollbar { width:8px; }
::-webkit-scrollbar-thumb {
    background:rgba(255,255,255,0.2);
    border-radius:4px;
}
</style>
""", unsafe_allow_html=True)


# ==================== CLOUDFLARE SECRETS ====================

def get_secret(name):
    try:
        return st.secrets.get(name) or os.getenv(name)
    except Exception:
        return os.getenv(name)


CLOUDFLARE_API_TOKEN = get_secret("CLOUDFLARE_API_TOKEN")
CLOUDFLARE_ACCOUNT_ID = get_secret("CLOUDFLARE_ACCOUNT_ID")

MODEL = "@cf/zai-org/glm-4.7-flash"


# ==================== SECURITY ====================

BLOCKED = [
    'harmful', 'dangerous', 'illegal', 'hate speech',
    'violence', 'terrorism', 'self-harm', 'suicide',
    'exploit', 'malware', 'phishing', 'scam', 'fraud',
    'porn', 'nsfw', 'racist', 'sexist',
    'discriminatory', 'harassment', 'bullying'
]


def check_rate_limit(limit=20, per=60):

    now = time.time()

    if "request_times" not in st.session_state:
        st.session_state.request_times = []

    st.session_state.request_times = [
        t for t in st.session_state.request_times
        if now - t < per
    ]

    if len(st.session_state.request_times) >= limit:
        return False

    st.session_state.request_times.append(now)

    return True


def check_safety(text):
    return not any(word in text.lower() for word in BLOCKED)


def secure_request(text):

    if not check_rate_limit():
        return {"error": "Rate limit exceeded. Try again later."}

    if not check_safety(text):
        return {"error": "Content blocked."}

    return {"ok": True}


# ==================== LOAD RAG ====================

@st.cache_resource
def load_rag():

    with open("chunks.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        raise ValueError("chunks.json is empty.")

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = embedding_model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return embedding_model, index, chunks


embedding_model, faiss_index, document_chunks = load_rag()


# ==================== DOCUMENT RETRIEVAL ====================

def retrieve_documents(query, k=3):

    if faiss_index.ntotal == 0:
        return []

    embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embedding = embedding.astype("float32")

    k = min(k, faiss_index.ntotal)

    scores, indices = faiss_index.search(embedding, k)

    return [
        document_chunks[i]
        for i in indices[0]
        if i >= 0
    ]


# ==================== CLOUDFLARE LLM ====================

def query_llama(prompt):

    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        raise RuntimeError("Cloudflare credentials are missing.")

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions"
    )

    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "max_completion_tokens": 512
    }

    try:

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=60
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Cloudflare API Error {response.status_code}: "
                f"{response.text}"
            )

        data = response.json()

        return {
            "generated_text": data["choices"][0]["message"]["content"]
        }

    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Connection Error: {e}")


# ==================== RAG GENERATION ====================

def rag_generate(llm, query, history):

    docs = retrieve_documents(query)

    context = "\n".join(docs) if docs else "No relevant context found."

    conversation = ""

    for message in history[-4:]:
        conversation += (
            f"{message['role'].capitalize()}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are the GlobalTech Inquiry Bot.

Use the provided knowledge base to answer questions about GlobalTech.

Context:
{context}

Instructions:
- Answer professionally and naturally.
- Keep answers concise and relevant.
- If the context does not contain the answer, answer independently.
- Never invent GlobalTech information.
- Do not repeat the user's question.
- Do not mention missing context.
- If thanked, respond: "You are welcome."
- For requests to contact a real person or administrator,
  provide this number: +2349051434437.

Previous conversation:
{conversation}

User: {query}

Assistant:
"""

    print("QUESTION:", query)
    print("RETRIEVED CONTEXT:", context)

    try:
        response = llm(prompt)

        print("API RESPONSE:", response)

        if not isinstance(response, dict):
            print("INVALID API RESPONSE")
            return "Sorry, I'm having trouble responding. Please try again."

        raw_response = response.get("generated_text")

        print("RAW RESPONSE:", raw_response)

        if not raw_response:
            print("EMPTY MODEL RESPONSE:", response)
            return "Sorry, I couldn't generate a response. Please try again."

        return raw_response.strip()

    except Exception as e:
        print("RAG ERROR:", str(e))
        return "Sorry, I'm having trouble responding. Please try again."


# ==================== CHAT SYSTEM ====================

def init_chat(llm):
    return {
        "llm": llm,
        "history": []
    }


def chat(sys, msg):

    reply = rag_generate(
        sys["llm"],
        msg,
        sys["history"]
    )

    sys["history"].append({
        "role": "user",
        "content": msg
    })

    sys["history"].append({
        "role": "assistant",
        "content": reply
    })

    return reply


# ==================== INITIALIZE ====================

if "chat" not in st.session_state:
    st.session_state.chat = init_chat(query_llama)

if "log" not in st.session_state:
    st.session_state.log = []


# ==================== CHAT UI ====================

st.markdown("## 🧠 GlobalTech Inquiry Bot")


# Display history

for role, message in st.session_state.log:

    css_class = "user" if role == "user" else "ai"

    safe_message = html.escape(message).replace("\n", "<br>")

    st.markdown(
        f"<div class='{css_class}'>{safe_message}</div>",
        unsafe_allow_html=True
    )


# ==================== CHAT INPUT ====================

with st.form(key="chat_form", clear_on_submit=True):

    user_input = st.text_area(
        "Message",
        height=80,
        key="input_text"
    )

    submit_button = st.form_submit_button("Send")

    if submit_button and user_input.strip():

        st.session_state.log.append(("user", user_input))

        security = secure_request(user_input)

        if "error" in security:
            raw_response = security["error"]

        else:

            try:
                raw_response = chat(
                    st.session_state.chat,
                    user_input
                )

            except Exception as e:
                raw_response = str(e)

        # Stream response

        response_placeholder = st.empty()
        streamed_response = ""

        raw_response = str(raw_response or "")
        for word in raw_response.split():

            streamed_response += word + " "

            safe_response = html.escape(
                streamed_response
            ).replace("\n", "<br>")

            response_placeholder.markdown(
                f"<div class='ai'>{safe_response}</div>",
                unsafe_allow_html=True
            )

            time.sleep(0.02)

        st.session_state.log.append(
            ("ai", streamed_response.strip())
        )

        st.rerun()
