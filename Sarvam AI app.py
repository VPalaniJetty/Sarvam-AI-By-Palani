"""Streamlit chat app backed by Sarvam and LangChain conversation history."""

import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_sarvam import ChatSarvam


MODEL_NAME = "sarvam-105b"
MAX_OUTPUT_TOKENS = 10000


def get_api_key() -> str | None:
    """Read the API key from Streamlit secrets or the local .env file."""
    load_dotenv()
    try:
        secret_key = st.secrets.get("SARVAM_API_KEY")
    except (FileNotFoundError, AttributeError):
        secret_key = None
    return secret_key or os.getenv("SARVAM_API_KEY")


def get_app_password() -> str | None:
    """Read the app access password from Streamlit secrets or the environment."""
    load_dotenv()
    try:
        secret_password = st.secrets.get("APP_PASSWORD")
    except (FileNotFoundError, AttributeError):
        secret_password = None
    return secret_password or os.getenv("APP_PASSWORD")


def check_password() -> bool:
    """Show a login form and return True only after a valid password is entered."""
    password = get_app_password()
    if not password:
        st.error("App access is not configured. Set `APP_PASSWORD` in your deployment secrets.")
        return False

    if st.session_state.get("authenticated", False):
        return True

    st.title("App Password")
    with st.form("login_form"):
        entered_password = st.text_input("App password", type="password")
        submitted = st.form_submit_button("Continue", width="stretch")

    if submitted:
        if entered_password == password:
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Incorrect password.")
    return False


def initialize_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("history_store", {})
    st.session_state.setdefault("usage_totals", {"input": 0, "output": 0, "total": 0})
    st.session_state.setdefault("chat_started", False)
    st.session_state.setdefault("system_prompt", "")


def get_history(session_id: str) -> InMemoryChatMessageHistory:
    store = st.session_state["history_store"]
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


def build_chat(api_key: str, system_prompt: str) -> RunnableWithMessageHistory:
    model = ChatSarvam(
        api_key=api_key,
        model=MODEL_NAME,
        max_tokens=MAX_OUTPUT_TOKENS,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )
    return RunnableWithMessageHistory(
        prompt | model,
        get_history,
        input_messages_key="question",
        history_messages_key="history",
    )


def usage_for(reply) -> dict[str, int | None]:
    metadata = getattr(reply, "usage_metadata", None) or {}
    return {
        "input": metadata.get("input_tokens"),
        "output": metadata.get("output_tokens"),
        "total": metadata.get("total_tokens"),
    }


st.set_page_config(page_title="Sarvam AI Chat", page_icon=":material/forum:")
initialize_state()

if not check_password():
    st.stop()

with st.sidebar:
    st.header("Token usage")
    st.caption(f"Maximum generated tokens per reply: **{MAX_OUTPUT_TOKENS:,}**")
    totals = st.session_state["usage_totals"]
    col1, col2 = st.columns(2)
    col1.metric("Input", f"{totals['input']:,}")
    col2.metric("Output", f"{totals['output']:,}")
    st.metric("Session total", f"{totals['total']:,}")
    st.caption("Usage totals are reported by Sarvam and cover this browser session.")
    if st.button("New chat", icon=":material/add_comment:", width="stretch"):
        st.session_state["messages"] = []
        st.session_state["history_store"] = {}
        st.session_state["usage_totals"] = {"input": 0, "output": 0, "total": 0}
        st.session_state["chat_started"] = False
        st.session_state["system_prompt"] = ""
        st.rerun()

st.title("Palani AI")
if not st.session_state["chat_started"]:
    st.caption("Set the assistant's instructions before starting a chat.")
    with st.form("chat_setup_form"):
        system_prompt = st.text_area(
            "System prompt",
            placeholder="Describe how you want the assistant to respond.",
            height=180,
            help="These instructions guide the assistant throughout this chat.",
        )
        start_chat = st.form_submit_button("Start chat", type="primary", width="stretch")

    if start_chat:
        if not system_prompt.strip():
            st.error("Enter a system prompt before starting the chat.")
        else:
            st.session_state["system_prompt"] = system_prompt.strip()
            st.session_state["chat_started"] = True
            st.rerun()
    st.stop()

st.caption("Ask a question. The assistant remembers earlier messages in this chat.")

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("usage"):
            usage = message["usage"]
            with st.expander("Token usage for this reply"):
                a, b, c = st.columns(3)
                a.metric("Input", usage["input"] if usage["input"] is not None else "—")
                b.metric("Output", usage["output"] if usage["output"] is not None else "—")
                c.metric("Total", usage["total"] if usage["total"] is not None else "—")

api_key = get_api_key()
if not api_key:
    st.info("Add `SARVAM_API_KEY` to a `.env` file or Streamlit secrets to start chatting.")
    st.stop()

if question := st.chat_input("Ask about anything here"):
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                chat = build_chat(api_key, st.session_state["system_prompt"])
                reply = chat.invoke(
                    {"question": question},
                    config={"configurable": {"session_id": "current-chat"}},
                )
                answer = str(reply.content)
                usage = usage_for(reply)
                st.markdown(answer)
                with st.expander("Token usage for this reply"):
                    d, e, f = st.columns(3)
                    d.metric("Input", usage["input"] if usage["input"] is not None else "—")
                    e.metric("Output", usage["output"] if usage["output"] is not None else "—")
                    f.metric("Total", usage["total"] if usage["total"] is not None else "—")
                for key, value in usage.items():
                    if value is not None:
                        st.session_state["usage_totals"][key] += value
                st.session_state["messages"].append(
                    {"role": "assistant", "content": answer, "usage": usage}
                )
            except Exception as exc:
                st.error(f"Sarvam request failed: {exc}")
