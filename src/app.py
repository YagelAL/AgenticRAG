import json

import streamlit as st

from agent import LLM, ask
from config import TICKETS_PATH, TOP_K
from render import esc, link, render

st.set_page_config(page_title="Kafka Jira Assistant")


@st.cache_resource
def components():
    return ["All", "none"] + sorted({t["component"] for t in json.loads(TICKETS_PATH.read_text())} - {"none"})


@st.cache_resource
def llm():
    return LLM()


@st.cache_data(ttl=15)
def llm_up():
    return llm().is_up()


with st.sidebar:
    comp = st.selectbox("Component", components())
    k = st.slider("Top-k", 3, 10, TOP_K)
    show_trace = st.toggle("Show agent trace", True)
    up = llm_up()
    st.markdown(f":{'green' if up else 'red'}[LLM {'online' if up else 'offline (retrieval-only)'}]")

st.title("Kafka Jira Assistant")
if "history" not in st.session_state:
    st.session_state.history = []
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if question := st.chat_input("Ask about Apache Kafka tickets"):
    st.session_state.history.append({"role": "user", "content": esc(question)})
    with st.chat_message("user"):
        st.markdown(esc(question))
    with st.chat_message("assistant"):
        with st.spinner("Thinking"):
            r = ask(question, None if comp == "All" else comp, k, llm())
        answer = render(r["answer"], r["citations"])
        st.markdown(answer)
        with st.expander("Sources"):
            for d in r.get("relevant", []):
                st.markdown(f"{link(d['key'])}: {esc(d['summary'])}")
        if show_trace:
            with st.expander("Agent trace"):
                st.code("\n".join(r["trace"]))
    st.session_state.history.append({"role": "assistant", "content": answer})
