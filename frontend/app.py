import os
from uuid import uuid4

import requests
import streamlit as st

API = os.getenv("PAPERPILOT_API_URL", "http://localhost:8000")
PREVIEW = os.getenv("PAPERPILOT_PREVIEW", "false").lower() == "true"
if PREVIEW:
    import preview_data


@st.cache_data(ttl=30, show_spinner="Loading papers. Starting the server can take a few minutes.")
def load_library():
    if PREVIEW:
        return preview_data.library()
    response = requests.get(f"{API}/papers", timeout=600)
    response.raise_for_status()
    return response.json()


def api_post(path, **kwargs):
    if PREVIEW:
        return preview_data.post(path, **kwargs)
    # Complete cold-start redirects with a GET before sending a POST body.
    with st.spinner("Processing your request. Starting the server can take a few minutes."):
        requests.get(f"{API}/health", timeout=600).raise_for_status()
        return requests.post(f"{API}{path}", **kwargs)


def render_message(message):
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
            return
        st.markdown(message["content"])
        report = message.get("report")
        if not report:
            return
        if report.get("status") == "needs_clarification":
            st.caption("Waiting for your clarification — reply below to continue this conversation.")
        else:
            st.caption(f"Confidence: {report['confidence']} · Tool calls: {report['iterations']}")
        if report.get("action_trace"):
            with st.expander("Agent actions"):
                for step in report["action_trace"]:
                    st.markdown(f"**{step['action']}**")
                    if step.get("reason"):
                        st.caption(step["reason"])
                    if step.get("query"):
                        st.write(step["query"])
                    if step.get("observation"):
                        st.write(step["observation"])
        if report.get("status") in {"budget_exhausted", "controller_error"}:
            st.warning(report.get("stop_reason") or "The agent stopped before completing the request.")
        if report.get("plan"):
            with st.expander("Search queries" if report.get("action_trace") else "Research plan"):
                if report.get("plan_rationale"):
                    st.caption(report["plan_rationale"])
                for item in report["plan"]:
                    st.write(f"• {item}")
        if report.get("papers"):
            with st.expander("Discovered papers"):
                for paper in report["papers"]:
                    st.markdown(f"**{paper['title']}** ({paper.get('year') or 'year unknown'}) · {paper.get('access_status', 'unknown')}")
                    if paper.get("doi"):
                        st.caption(f"DOI: {paper['doi']}")
                    if paper.get("landing_page_url"):
                        st.markdown(f"[Paper page]({paper['landing_page_url']})")
        if report.get("verification"):
            st.info(report["verification"])
        for index, citation in enumerate(report.get("citations", []), 1):
            source_label = "abstract" if citation.get("source_type") == "abstract" else f"page {citation['page']}"
            with st.expander(f"[{index}] {citation['title']} — {source_label}"):
                st.write(citation["passage"])
                if citation.get("source_url"):
                    st.markdown(f"[Source]({citation['source_url']})")


st.set_page_config(page_title="PaperPilot", page_icon="📄", layout="wide")
st.title("📄 PaperPilot")
st.caption("Search and synthesize research papers with page-linked evidence.")
if PREVIEW:
    st.caption("Preview · Synthetic sample data · No model inference")
    if "research_chats" not in st.session_state:
        st.session_state["research_chats"] = preview_data.conversations()
        st.session_state["research_session_id"] = "preview-retrieval"
st.session_state.setdefault("research_session_id", str(uuid4()))
st.session_state.setdefault("research_chats", {})
chats = st.session_state["research_chats"]
if st.session_state["research_session_id"] not in chats:
    chats[st.session_state["research_session_id"]] = {"title": "New chat", "messages": []}

with st.sidebar:
    if st.button("New chat", use_container_width=True):
        session_id = str(uuid4())
        chats[session_id] = {"title": "New chat", "messages": []}
        st.session_state["research_session_id"] = session_id
        st.session_state["chat_session_choice"] = session_id
    st.session_state.setdefault("chat_session_choice", st.session_state["research_session_id"])
    selected_session = st.radio("Conversations", options=list(reversed(chats)),
                                format_func=lambda session_id: chats[session_id]["title"],
                                key="chat_session_choice")
    st.session_state["research_session_id"] = selected_session
    st.caption("Conversations stay available while this browser session is open.")
    st.divider()

with st.sidebar:
    st.header("Paper library")
    uploads = st.file_uploader("Upload research PDFs", type=["pdf"], accept_multiple_files=True, disabled=PREVIEW)
    if st.button("Ingest PDFs", disabled=not uploads):
        try:
            files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploads]
            response = api_post("/papers/upload", files=files, timeout=300)
            response.raise_for_status()
            st.success(f"Ingested {len(response.json()['ingested'])} paper(s).")
            load_library.clear()
        except requests.RequestException as exc:
            st.error(f"Ingestion failed: {exc}")

tabs = st.tabs(["Ask", "Search", "Library"])
with tabs[0]:
    chat = chats[selected_session]
    if not chat["messages"]:
        st.info("Ask about a paper, compare papers, or explore a research topic, then keep asking follow-up questions in this conversation.")
    for message in chat["messages"]:
        render_message(message)
    question = st.chat_input("Ask about research papers…", max_chars=2000, key=f"chat_input_{selected_session}")
    if question:
        question = question.strip()
        if len(question) < 3:
            st.warning("Please enter a question with at least 3 characters.")
        else:
            message = {"role": "user", "content": question}
            chat["messages"].append(message)
            if len(chat["messages"]) == 1:
                chat["title"] = question[:60]
            render_message(message)
            try:
                payload = {"question": question, "session_id": selected_session}
                response = api_post("/ask", json=payload, timeout=300)
                response.raise_for_status()
                report = response.json()
                chat["messages"].append({"role": "assistant", "content": report["answer"], "report": report})
            except (requests.RequestException, ValueError, KeyError) as exc:
                chat["messages"].append({"role": "assistant", "content": f"Question failed: {exc}", "error": True})
            st.rerun()

with tabs[1]:
    query = st.text_input("Search indexed papers")
    search_mode = st.selectbox("Retrieval", ["hybrid", "naive"])
    if st.button("Search", disabled=len(query.strip()) < 2):
        try:
            response = api_post("/search", json={"query": query, "mode": search_mode}, timeout=90)
            response.raise_for_status()
            for result in response.json()["results"]:
                chunk = result["chunk"]
                st.markdown(f"**{chunk['title']}**, page {chunk['page']} · score {result['score']:.3f}")
                st.write(chunk["text"])
                st.divider()
        except requests.RequestException as exc:
            st.error(f"Search failed: {exc}")

with tabs[2]:
    try:
        papers = load_library()
        st.metric("Indexed papers", len(papers))
        for paper in papers:
            with st.expander(f"{paper['title']} — {paper['year'] or 'year unknown'}"):
                st.write("Authors: " + (", ".join(paper["authors"]) or "Not available"))
                st.write("Abstract: " + (paper["abstract"] or "Not available"))
                st.caption(f"ID: {paper['paper_id']} · File: {paper['filename']}")
    except requests.RequestException:
        st.info("The paper library is temporarily unavailable. Please retry shortly.")
