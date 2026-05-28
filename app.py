import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from groq import Groq

# Load API key
load_dotenv()

# Page config
st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 RAG Document Chatbot")
st.caption("PDF upload karo aur sawaal poocho!")

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- Helper Functions ---

def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text, chunk_size=2000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

def find_relevant_chunks(question, chunks, top_k=3):
    """Simple keyword-based search"""
    question_words = set(question.lower().split())
    scored = []
    for i, chunk in enumerate(chunks):
        chunk_words = set(chunk.lower().split())
        score = len(question_words & chunk_words)
        scored.append((score, i, chunk))
    scored.sort(reverse=True)
    return [chunk for _, _, chunk in scored[:top_k]]

def get_answer(question, context, chat_history):
    """Groq se answer lo"""
    
    # Chat history format karo
    history_text = ""
    for msg in chat_history[-4:]:  # last 4 messages
        history_text += f"{msg['role'].upper()}: {msg['content']}\n"
    
    messages = [
        {
            "role": "system",
            "content": f"""Tu ek helpful document assistant hai. 
Neeche diye gaye document ke context ke basis par sawaalon ke jawab de.
Agar answer context mein nahi hai toh clearly bol do.

DOCUMENT CONTEXT:
{context}
"""
        }
    ]
    
    # Previous chat history add karo
    for msg in chat_history[-4:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    
    # Current question
    messages.append({"role": "user", "content": question})
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.5,
        max_tokens=1024,
    )
    return response.choices[0].message.content

# --- Session State ---
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# --- Sidebar: PDF Upload ---
with st.sidebar:
    st.header("📁 PDF Upload")
    uploaded_file = st.file_uploader("PDF file choose karo", type=["pdf"])

    if uploaded_file and not st.session_state.pdf_processed:
        with st.spinner("PDF process ho rahi hai..."):
            text = extract_text_from_pdf(uploaded_file)
            if text.strip():
                st.session_state.chunks = chunk_text(text)
                st.session_state.pdf_processed = True
                st.success(f"✅ PDF ready! {len(st.session_state.chunks)} chunks bane.")
            else:
                st.error("❌ PDF mein text nahi mila.")

    if st.session_state.pdf_processed:
        if st.button("🔄 Naya PDF Upload karo"):
            st.session_state.chunks = []
            st.session_state.chat_history = []
            st.session_state.pdf_processed = False
            st.rerun()

# --- Main Chat Area ---
if not st.session_state.pdf_processed:
    st.info("👈 Pehle sidebar se PDF upload karo!")
else:
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # User input
    if question := st.chat_input("PDF ke baare mein kuch poocho..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Find relevant chunks
        relevant = find_relevant_chunks(question, st.session_state.chunks)
        context = "\n\n---\n\n".join(relevant)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Soch raha hun..."):
                answer = get_answer(question, context, st.session_state.chat_history[:-1])
            st.markdown(answer)

        st.session_state.chat_history.append({"role": "assistant", "content": answer})