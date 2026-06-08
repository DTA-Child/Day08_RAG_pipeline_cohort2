from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

load_dotenv(PROJECT_DIR / ".env")

from src.task10_generation import generate_with_citation


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Chao ban. Hay hoi ve phap luat ma tuy hoac tin tuc lien quan; toi se tra loi kem citation va nguon.",
                "sources": [],
                "retrieval_source": "none",
            }
        ]


def build_follow_up_query(question: str) -> str:
    history = []
    for message in st.session_state.messages[-6:]:
        if message["role"] in {"user", "assistant"}:
            history.append(f"{message['role']}: {message['content']}")
    if not history:
        return question
    return (
        "Conversation history:\n"
        + "\n".join(history)
        + "\n\nFollow-up question:\n"
        + question
    )


def source_label(source: dict, index: int) -> str:
    metadata = source.get("metadata", {})
    title = metadata.get("source") or f"Source {index}"
    doc_type = metadata.get("type") or "unknown"
    score = source.get("score")
    score_text = f" - score {score:.3f}" if isinstance(score, (int, float)) else ""
    return f"{index}. {title} ({doc_type}){score_text}"


def render_sources(sources: list[dict]) -> None:
    if not sources:
        st.info("Khong co source document duoc tra ve.")
        return

    for index, source in enumerate(sources, 1):
        with st.expander(source_label(source, index), expanded=index == 1):
            st.caption(f"Retrieval source: {source.get('source', 'unknown')}")
            st.write(source.get("content", "")[:1800])


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            render_sources(message["sources"])


def main() -> None:
    st.set_page_config(
        page_title="DrugLaw RAG Chatbot",
        layout="wide",
    )
    init_state()

    with st.sidebar:
        st.title("DrugLaw RAG")
        st.caption("Streamlit UI cho Task 9 + Task 10")
        top_k = st.slider("So source documents", min_value=3, max_value=10, value=5)
        use_memory = st.toggle("Dung conversation memory", value=True)
        show_debug = st.toggle("Hien thong tin debug", value=False)

        if st.button("Xoa chat history", use_container_width=True):
            st.session_state.messages = []
            init_state()
            st.rerun()

        st.divider()
        st.markdown("**Evaluation**")
        st.code("python group_project/evaluation/eval_pipeline.py --use-gemini", language="bash")
        st.code("python group_project/evaluation/eval_pipeline.py --dashboard", language="bash")

    st.title("DrugLaw RAG Chatbot")
    st.caption("Hoi dap ve phap luat ma tuy va tin tuc lien quan, co citation va source documents.")

    for message in st.session_state.messages:
        render_message(message)

    prompt = st.chat_input("Nhap cau hoi cua ban...")
    if not prompt:
        return

    user_message = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    query = build_follow_up_query(prompt) if use_memory else prompt
    with st.chat_message("assistant"):
        with st.spinner("Dang truy xuat tai lieu va tao cau tra loi..."):
            try:
                result = generate_with_citation(query, top_k=top_k)
                answer = result["answer"]
            except Exception as exc:
                result = {"sources": [], "retrieval_source": "error"}
                answer = f"Da xay ra loi khi chay RAG pipeline: `{exc}`"

        st.markdown(answer)
        sources = result.get("sources", [])
        render_sources(sources)

        if show_debug:
            st.json(
                {
                    "top_k": top_k,
                    "memory_enabled": use_memory,
                    "retrieval_source": result.get("retrieval_source"),
                    "source_count": len(sources),
                }
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": result.get("sources", []),
            "retrieval_source": result.get("retrieval_source", "unknown"),
        }
    )


if __name__ == "__main__":
    main()
