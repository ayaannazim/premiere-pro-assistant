import streamlit as st
from google import genai
from google.genai import types
import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

st.set_page_config(page_title="Premiere Pro AI Assistant", page_icon="🎬")
st.title("🎬 Premiere Pro Editing Assistant")

# ---------- 1. Knowledge Base (Adobe Premiere Pro) ----------
knowledge_base = [
    "Premiere Pro mein playhead (blue line) par direct cut lagane ka shortcut Ctrl+K (Mac par Cmd+K) hai.",
    "Premiere Pro mein Razor Tool (blade se cut lagane) ke liye C aur wapas Selection Tool par aane ke liye V dabate hain.",
    "Normal Delete (Delete ya Backspace) se clip hat jata hai lekin gap rehta hai; Ripple Delete (Shift+Delete ya Shift+Backspace) se clip delete karke aage ki clips khiskakar gap khatam ho jata hai.",
    "Premiere Pro ke zaroori shortcuts: Spacebar (Play/Pause), Ctrl+Z (Undo), Ctrl+S (Save), + aur - (Timeline Zoom), \\ (Fit sequence to screen).",
    "Premiere Pro mein In aur Out point lagane ke liye I aur O dabate hain, aur selected cut par default transition (Cross Dissolve) lagane ka shortcut Ctrl+Shift+D hai.",
    "Premiere Pro mein clip ki speed ya slow motion badalne ke liye clip par right-click karke Speed/Duration (Ctrl+R) kholein ya Rate Stretch Tool (R) istemal karein.",
    "Premiere Pro mein color correction aur grading ke liye Window -> Lumetri Color khola jata hai; pehle Basic Correction aur phir Creative/LUT lagate hain.",
    "Premiere Pro mein voiceover/dialogue audio levels -6dB se -12dB aur background music -20dB se -25dB ke darmiyan rakhna behtar rehta hai.",
    "Agar Premiere Pro mein playback ya rendering slow ho, tou Sequence -> Render In to Out karein, playback resolution 1/2 ya 1/4 karein, ya Proxy files banayein.",
    "Premiere Pro se video export karne ke liye timeline select karke Ctrl+M (Mac par Cmd+M) dabayein, Format mein H.264 select karein, aur High Bitrate ya Match Source select karein."
]

# ---------- 2. Embeddings (Cached taake har message par dobara embed na ho) ----------
@st.cache_resource
def get_embedding(text: str):
    result = client.models.embed_content(model="gemini-embedding-001", contents=text)
    return np.array(result.embeddings[0].values)

@st.cache_resource
def load_kb_embeddings():
    return [get_embedding(doc) for doc in knowledge_base]

kb_embeddings = load_kb_embeddings()

# ---------- 3. Similarity Search ----------
def retrieve_context(query: str, top_k: int = 3) -> str:
    query_emb = get_embedding(query)
    scores = [
        np.dot(query_emb, doc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))
        for doc_emb in kb_embeddings
    ]
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return "\n".join(knowledge_base[i] for i in top_indices)

# ---------- 4. Tool ----------
def estimate_video_size(duration_minutes: float, bitrate_mbps: float = 15.0) -> str:
    """Video ki duration (minutes) aur bitrate (Mbps) ke hisab se estimated file size (MB mein) batata hai."""
    total_seconds = duration_minutes * 60
    size_mb = (total_seconds * bitrate_mbps) / 8
    return f"{duration_minutes} minute ki video ({bitrate_mbps} Mbps par) ka estimated size taqreeban {size_mb:.2f} MB hoga."

# ---------- 5. Memory (Gemini Chat + Streamlit Session State) ----------
if "gemini_chat" not in st.session_state:
    st.session_state.gemini_chat = client.chats.create(
        model="gemini-3.1-flash-lite",
        config=types.GenerateContentConfig(
            tools=[estimate_video_size],
            system_instruction=(
                "Tum ek fast aur practical Adobe Premiere Pro Editing Assistant ho. "
                "User ke Premiere Pro se jure har sawal (cuts, shortcuts, ripple delete, effects, audio, color, export) ka "
                "seedha, wazeh, aur foran kaam aane wala jawab do. "
                "Diye gaye Context ko pehli tarjeeh do, aur agar sawal Premiere Pro ka koi aur feature ho tou apni expert knowledge se madad karo."
            )
        )
    )

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Assalam-o-Alaikum! Premiere Pro ke cuts, shortcuts, ripple delete, audio, color ya export ke baray mein koi bhi sawal poochein."}
    ]

# Purani chat screen par dikhayein
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ---------- 6. Interactive Chat Input ----------
user_input = st.chat_input("Premiere Pro ka sawal likhein (e.g. cut kese lagta hai?)...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Jawab tayyar ho raha hai..."):
            context = retrieve_context(user_input)
            full_message = f"Context:\n{context}\n\nSawal: {user_input}"
            response = st.session_state.gemini_chat.send_message(full_message)
            reply = response.text
            st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})