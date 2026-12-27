import streamlit as st
from rag import answer

st.set_page_config(page_title="Kestrel Nova HR Policy Assistant", page_icon="📘")
st.title("Kestrel Nova HR Policy Assistant")
st.caption("Answers come only from official Kestrel Nova Ltd policy documents.")

if "msgs" not in st.session_state:
    st.session_state.msgs = [("Assistant", "Hi! Ask me anything about Kestrel Nova Ltd HR policies.", [])]

for role, text, src in st.session_state.msgs:
    with st.chat_message("assistant" if role == "Assistant" else "user"):
        st.write(text)
        if src:
            st.caption("Sources: " + ", ".join(src))

q = st.chat_input("Ask about annual leave, sick leave, carryover...")
if q:
    history = [(r, t) for r, t, _ in st.session_state.msgs]
    with st.chat_message("user"):
        st.write(q)
    with st.spinner("Thinking..."):
        reply, sources = answer(q, history)
    with st.chat_message("assistant"):
        st.write(reply)
        if sources:
            st.caption("Sources: " + ", ".join(sources))
    st.session_state.msgs += [("Staff", q, []), ("Assistant", reply, sources)]