import time
import uuid
import streamlit as st
from query_logger import log_query
from rag import FALLBACK_ANSWER, prepare_answer, stream_reply

st.set_page_config(
    page_title="Kestrel Nova HR policy assistant",
    page_icon=":material/policy:",
)

# Theme lives here so no config.toml is needed
st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp textarea {
    font-family: 'Nunito', sans-serif;
}
.stApp, [data-testid="stHeader"], [data-testid="stBottom"] > div { background: #FFFBF9; color: #33232C; }
.stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp li, .stApp summary { color: #33232C; }
[data-testid="stSidebar"] { background: #F7E1D7; }
.stApp button { border-radius: 999px; border-color: #EBCFC4; background: #FFFBF9; color: #33232C; }
.stApp button:hover:enabled, .stApp button:focus-visible { border-color: #8E3B63; color: #8E3B63; }
.stApp button:disabled, .stApp button:disabled p { opacity: .5; }
[data-testid="stChatInput"] > div { background: #FBEBE4; border-color: #EBCFC4; border-radius: 999px; }
[data-testid="stChatInput"] > div:focus-within { border-color: #8E3B63; }
[data-testid="stChatInput"] textarea { color: #33232C; background: transparent; }
[data-testid="stChatMessage"] { border-radius: 16px; }
[data-testid="stExpander"] details { border-color: #EBCFC4; border-radius: 16px; }
</style>
""")

# (icon, card title, question sent to the assistant)
TOPICS = [
    (":material/beach_access:", "Annual leave", "How many annual leave days do full-time employees receive?"),
    (":material/event_repeat:", "Carrying leave over", "How many unused annual leave days can be carried over?"),
    (":material/medical_information:", "Sick notes", "When is a medical certificate required for sick leave?"),
]

if "msgs" not in st.session_state:
    st.session_state.msgs = []


def clear_chat() -> None:
    st.session_state.msgs = []


def ask(question: str) -> None:
    st.session_state.pending = question


def show_sources(sources: list, chunks: list, query: str | None, question: str | None) -> None:
    if sources:
        st.caption("Sources: " + ", ".join(sources))
    if not chunks:
        return
    label = "View sources" if sources else "View sections searched"
    with st.expander(label, icon=":material/menu_book:"):
        if query and query != question:
            st.caption(f"Searched for: {query}")
        for chunk in chunks:
            st.markdown(f"**{chunk['source']}**")
            st.caption(chunk["content"])


with st.sidebar:
    st.header("HR help desk")
    st.caption("Kestrel Nova Ltd")
    st.subheader("You can ask about")
    st.markdown(
        ":material/beach_access: Annual leave\n\n"
        ":material/event_repeat: Carryover rules\n\n"
        ":material/medical_information: Sick leave"
    )
    st.caption(":material/forum: Follow-up questions work. Just ask in your own words.")
    st.divider()
    st.button(
        "Clear chat",
        icon=":material/delete_sweep:",
        width="stretch",
        on_click=clear_chat,
        disabled=not st.session_state.msgs,
    )

st.title("Kestrel Nova HR policy assistant")
st.caption("Answers come only from official Kestrel Nova Ltd policy documents.")

typed = st.chat_input(
    "Ask about annual leave, sick leave, or carryover rules...",
    submit_mode="disable",
)
pending = st.session_state.pop("pending", None)
prompt = typed or pending

welcome = st.empty()
if not st.session_state.msgs and not prompt:
    with welcome.container():
        st.subheader("Hello! What can we help you with?")
        st.write("Pick a common question, or type your own below.")
        for column, (icon, title, question) in zip(st.columns(len(TOPICS)), TOPICS):
            with column.container(border=True, height="stretch"):
                st.markdown(f"### {icon}\n**{title}**")
                st.caption(question)
                st.button("Ask this", key=f"topic_{title}", on_click=ask, args=(question,), width="stretch")

# Display conversation history
for msg in st.session_state.msgs:
    role = "assistant" if msg["role"] == "Assistant" else "user"
    with st.chat_message(role):
        st.markdown(msg["content"])
        if role == "assistant":
            show_sources(msg.get("sources"), msg.get("chunks"), msg.get("rewritten_query"), msg.get("question"))

if prompt:
    history = [(m["role"], m["content"]) for m in st.session_state.msgs]
    st.session_state.msgs.append(
        {"id": uuid.uuid4().hex, "role": "Staff", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        start = time.perf_counter()
        try:
            with st.spinner("Checking the policies..."):
                prepared = prepare_answer(prompt, history=history)
            elapsed = time.perf_counter() - start

            reply = st.write_stream(stream_reply(prepared), cursor=":primary[▍]")
            if not isinstance(reply, str):
                reply = str(reply)
            reply = reply.strip()
            refused = reply.rstrip(".") == FALLBACK_ANSWER.rstrip(".")
            sources = [] if refused else prepared["sources"]
            show_sources(sources, prepared["chunks"], prepared["rewritten_query"], prompt.strip())

            total_latency_ms = (time.perf_counter() - start) * 1000
            log_query(
                channel="ui",
                session_id="streamlit",
                question=prompt.strip(),
                rewritten_query=prepared["rewritten_query"],
                sources=sources,
                chunks=prepared["chunks"],
                refused=refused,
                latency_ms=total_latency_ms,
            )

            st.session_state.msgs.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "Assistant",
                    "content": reply,
                    "sources": sources,
                    "chunks": prepared["chunks"],
                    "rewritten_query": prepared["rewritten_query"],
                    "question": prompt.strip(),
                    "latency_s": elapsed,
                }
            )
        except Exception as exc:
            st.error(
                f"Could not answer your question: {exc}",
                title="Assistant error",
            )