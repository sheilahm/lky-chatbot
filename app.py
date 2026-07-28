"""
Streamlit UI for the LKY persona chatbot.

Usage:
    streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv

from chatbot import load_retriever, answer

load_dotenv()

st.set_page_config(page_title="What Would Lee Kuan Yew Do?", page_icon="🇸🇬")
st.title("What Would Lee Kuan Yew Do?")
st.caption(
    "Educational simulation grounded in retrieved source material — "
    "not a real statement by the person. See README for methodology."
)

if "retriever" not in st.session_state:
    st.session_state.retriever = load_retriever()
if "client" not in st.session_state:
    st.session_state.client = Anthropic()
if "history" not in st.session_state:
    st.session_state.history = []

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.markdown(msg)

question = st.chat_input("Ask about policy, geopolitics, governance...")
if question:
    st.session_state.history.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and reasoning..."):
            reply = answer(question, st.session_state.retriever, st.session_state.client)
        st.markdown(reply)
    st.session_state.history.append(("assistant", reply))
