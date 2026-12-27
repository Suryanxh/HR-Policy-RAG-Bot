import time
import uuid
import streamlit as st
from query_logger import log_query
from rag import FALLBACK_ANSWER, prepare_answer, stream_reply

st.set_page_config(
    page_title="Kestrel Nova HR policy assistant",
    page_icon=":material/policy:",
)

SUGGESTIONS = {
    ":material/beach_access: Annual leave entitlement": "How many annual leave days do full-time employees receive?",
    ":material/event_repeat: Carryover limit": "How many unused annual leave days can be carried over?",
    ":material/medical_information: Sick note rule": "When is a medical certificate required for sick leave?",
}

if "msgs" not in st.session_state:
    st.session_state.msgs = []


def clear_chat() -> None:
    st.session_state.msgs = []


with st.sidebar:
    st.header("HR policy assistant")
    st.caption("Answers are grounded strictly in Kestrel Nova Ltd policy documents.")
    st.button(
        "Clear chat",
        icon=":material/delete_sweep:",
        width="stretch",
        on_click=clear_chat,
        disabled=not st.session_state.msgs,
    )
    st.divider()
    st.caption("Ask a follow-up question after any answer—the assistant rewrites it using recent context before searching.")

st.title("Kestrel Nova HR policy assistant")
st.caption("Answers come only from official Kestrel Nova Ltd policy documents.")

# Display conversation history
for msg in st.session_state.msgs:
    role = "assistant" if msg["role"] == "Assistant" else "user"
    with st.chat_message(role):
        if role == "assistant" and msg.get("chunks"):
            secs = msg.get("latency_s", 0.0)
            label = f"Retrieved {len(msg['chunks'])} section(s) in {secs:.1f}s"
            with st.status(label, type="compact", state="complete"):
                if msg.get("rewritten_query") and msg["rewritten_query"] != msg.get("question"):
                    st.caption(f"Search query: {msg['rewritten_query']}")
                for chunk in msg["chunks"]:
                    st.markdown(f"**{chunk['source']}** (score: `{chunk['score']:.2f}`)")
                    st.caption(chunk["content"])
        st.markdown(msg["content"])
        if role == "assistant" and msg.get("sources"):
            st.caption("Sources: " + ", ".join(msg["sources"]))

prompt = st.chat_input(
    "Ask about annual leave, sick leave, or carryover rules...",
    submit_mode="disable",
)

if not st.session_state.msgs:
    suggestions_slot = st.empty()
    selected = suggestions_slot.pills(
        "Example policy questions",
        list(SUGGESTIONS.keys()),
        label_visibility="collapsed",
        key="starter_suggestions",
    )
    if selected:
        prompt = SUGGESTIONS[selected]
    if prompt:
        suggestions_slot.empty()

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
            with st.status(":shimmer[Searching policies]", type="compact") as status:
                prepared = prepare_answer(prompt, history=history)
                elapsed = time.perf_counter() - start
                count = len(prepared["chunks"])
                if prepared["rewritten_query"] and prepared["rewritten_query"] != prompt.strip():
                    st.caption(f"Search query: {prepared['rewritten_query']}")
                for chunk in prepared["chunks"]:
                    st.markdown(f"**{chunk['source']}** (score: `{chunk['score']:.2f}`)")
                    st.caption(chunk["content"])
                if count:
                    status.update(
                        label=f"Retrieved {count} section(s) in {elapsed:.1f}s",
                        state="complete",
                    )
                else:
                    status.update(
                        label=f"No matching policy sections ({elapsed:.1f}s)",
                        state="complete",
                    )

            reply = st.write_stream(stream_reply(prepared), cursor=":primary[▍]")
            if not isinstance(reply, str):
                reply = str(reply)
            reply = reply.strip()
            refused = reply.rstrip(".") == FALLBACK_ANSWER.rstrip(".")
            sources = [] if refused else prepared["sources"]
            if sources:
                st.caption("Sources: " + ", ".join(sources))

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