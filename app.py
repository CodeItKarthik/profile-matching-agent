import uuid
from pathlib import Path
import streamlit as st
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from matching_agent import build_matching_graph
from rag_pipeline import index_resumes, RESUMES_DIR

# ==========================================
# 1. PAGE CONFIG & SESSION STATE
# ==========================================
st.set_page_config(
    page_title="Agentic Profile Matching System",
    page_icon="🎯",
    layout="wide",
)

if "graph" not in st.session_state:
    st.session_state.graph = build_matching_graph()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"streamlit-session-{uuid.uuid4().hex[:8]}"

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": "user"|"assistant", "content": str}

if "pipeline_started" not in st.session_state:
    st.session_state.pipeline_started = False

if "indexed_count" not in st.session_state:
    st.session_state.indexed_count = index_resumes(RESUMES_DIR)

config = {"configurable": {"thread_id": st.session_state.thread_id}}


# ==========================================
# 2. SIDEBAR: RESUME POOL, REQUIREMENTS & SHORTLIST
# ==========================================
with st.sidebar:
    st.title("🎯 Matching Control Panel")

    # Resume Upload & Re-indexing
    st.subheader("1. Candidate Resume Pool")
    st.caption(f"Currently indexed: **{st.session_state.indexed_count}** resumes in `{RESUMES_DIR}`")

    uploaded_files = st.file_uploader(
        "Upload additional resumes (.txt, .md, .pdf)",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        folder = Path(RESUMES_DIR)
        folder.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_files:
            (folder / uf.name).write_bytes(uf.getbuffer())
        st.session_state.indexed_count = index_resumes(RESUMES_DIR)
        st.success(f"Saved & indexed {len(uploaded_files)} file(s)! Total: {st.session_state.indexed_count}")

    if st.button("🔄 Re-index Resumes Folder", use_container_width=True):
        with st.spinner("Indexing resumes into Chroma..."):
            st.session_state.indexed_count = index_resumes(RESUMES_DIR)
        st.success(f"Indexed {st.session_state.indexed_count} resumes.")

    st.divider()

    # Live Graph State Inspection (Requirements & Ranked Shortlist)
    snapshot = st.session_state.graph.get_state(config)
    state_vals = snapshot.values if snapshot else {}

    reqs = state_vals.get("requirements")
    if reqs:
        st.subheader("2. Active Job Requirements")
        st.markdown(f"**Role:** {reqs.get('role_title', 'Target Role')}")
        st.markdown(f"**Min Exp:** {reqs.get('min_years_experience') or 'Any'} yrs")
        st.markdown("**Must-Haves:** " + (", ".join(f"`{s}`" for s in reqs.get("must_have_skills", [])) or "None"))
        st.markdown("**Nice-to-Haves:** " + (", ".join(f"`{s}`" for s in reqs.get("nice_to_have_skills", [])) or "None"))
        st.divider()

    shortlist = state_vals.get("shortlist", [])
    if shortlist:
        st.subheader(f"3. Top {len(shortlist)} Shortlist")
        for c in shortlist:
            verdict = c.get("recommendation", "REVIEW")
            badge = "🟢" if verdict == "HIRE" else ("🟡" if verdict == "BORDERLINE" else "🔴")
            st.markdown(f"{badge} **#{c['rank']} {c['name']}** — `{c['deep_score']:.0f}/100` ({verdict})")
        st.divider()

    if st.button("🗑️ Reset Conversation", use_container_width=True):
        st.session_state.thread_id = f"streamlit-session-{uuid.uuid4().hex[:8]}"
        st.session_state.chat_history = []
        st.session_state.pipeline_started = False
        st.rerun()


# ==========================================
# 3. MAIN CHAT INTERFACE
# ==========================================
st.title("🤖 Agentic Profile Matching Assistant")
st.caption("Powered by LangGraph + Local Ollama (`qwen3:8b`) + Chroma RAG")

# Quick-action prompt chips when a report is already generated
if st.session_state.pipeline_started and shortlist:
    st.markdown("**Quick Actions:**")
    col1, col2, col3 = st.columns(3)
    quick_prompt = None
    if col1.button("⚖️ Compare Top 3 Candidates", use_container_width=True):
        top3_ids = [c["candidate_id"] for c in shortlist[:3]]
        quick_prompt = f"Compare {', '.join(top3_ids)} side by side"
    if col2.button("❓ Why #1 over #2?", use_container_width=True) and len(shortlist) >= 2:
        quick_prompt = f"Why did {shortlist[0]['name']} rank higher than {shortlist[1]['name']}?"
    if col3.button("🎤 Interview Questions (#1)", use_container_width=True):
        quick_prompt = f"Generate interview questions for {shortlist[0]['candidate_id']}"
else:
    quick_prompt = None

# Render existing chat history
if not st.session_state.chat_history:
    with st.chat_message("assistant"):
        st.markdown(
            "👋 Welcome! Paste a **Job Description**, enter a JD file path (e.g., `./data/job_description.txt`), "
            "or describe the role you're hiring for (e.g., *\"Find me candidates with React, TypeScript, and 3+ years experience\"*)."
        )

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ==========================================
# 4. GRAPH EXECUTION HELPER
# ==========================================
def run_agent_turn(user_text: str):
    st.session_state.chat_history.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant"):
        response_text = ""

        # First turn: run the initial 3-round screening pipeline
        if not st.session_state.pipeline_started:
            with st.status("Running Multi-Round Screening Pipeline...", expanded=True) as status:
                for event in st.session_state.graph.stream(
                    {"raw_jd": user_text, "messages": [HumanMessage(content=user_text)]},
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, output in event.items():
                        if node_name == "extract_requirements":
                            st.write("✅ Extracted structured job requirements")
                        elif node_name == "round1_initial_screen":
                            st.write(f"✅ **Round 1 Complete:** Narrowed pool to Top {len(output.get('round1_pool', []))} candidates")
                        elif node_name == "round2_deep_analysis":
                            st.write(f"✅ **Round 2 Complete:** Deep-analyzed {len(output.get('top10_deep_analysis', []))} resumes")
                        elif node_name == "round3_final_decision":
                            st.write("✅ **Round 3 Complete:** Generated Hire / Borderline / No-Hire decisions")
                        elif node_name == "generate_report" and "report" in output:
                            response_text = output["report"]

                status.update(label="Multi-Round Screening Complete!", state="complete", expanded=False)
            st.session_state.pipeline_started = True

        # Follow-up turns: resume from human_feedback interrupt()
        else:
            with st.status("Processing your request...", expanded=True) as status:
                for event in st.session_state.graph.stream(
                    Command(resume=user_text),
                    config=config,
                    stream_mode="updates",
                ):
                    for node_name, output in event.items():
                        if node_name == "refine_requirements":
                            st.write("🔄 Updated job requirements — re-running 3-round screening...")
                        elif node_name == "round1_initial_screen":
                            st.write(f"✅ **Round 1 Complete:** Top {len(output.get('round1_pool', []))} selected")
                        elif node_name == "round2_deep_analysis":
                            st.write("✅ **Round 2 Complete:** Deep analysis updated")
                        elif node_name == "round3_final_decision":
                            st.write("✅ **Round 3 Complete:** Verdicts updated")
                        elif node_name == "generate_report" and "report" in output:
                            response_text = output["report"]
                        elif node_name == "conversational_qa" and "messages" in output:
                            response_text = output["messages"][-1].content

                status.update(label="Done!", state="complete", expanded=False)

        if not response_text:
            response_text = "Session ended. Click **Reset Conversation** in the sidebar to start a new search."

        st.markdown(response_text)
        st.session_state.chat_history.append({"role": "assistant", "content": response_text})
        st.rerun()


# Handle either quick-action button or chat input box
user_input = st.chat_input("Enter a JD, ask a follow-up question, or refine requirements...")
if quick_prompt:
    run_agent_turn(quick_prompt)
elif user_input:
    run_agent_turn(user_input)