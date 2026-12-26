import json
from typing import Annotated, TypedDict, Literal, Optional
from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from fs_tools import read_file, list_files, write_file, search_in_file, read_document_text
from rag_pipeline import index_resumes, query_candidates_fast, search_resumes_rag

OLLAMA_MODEL = "qwen3:8b"

def get_llm(temperature: float = 0.0) -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL,
        temperature=temperature,
        reasoning=False,
    )


# ==========================================
# 1. STRUCTURED SCHEMAS (Parts A, B & C)
# ==========================================

class JobRequirements(BaseModel):
    role_title: str = Field(default="Target Role")
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    min_years_experience: Optional[int] = Field(default=None)
    domain_constraints: list[str] = Field(default_factory=list)

# Round 1 Schema: Fast triage
class Round1Score(BaseModel):
    candidate_id: str
    name: str
    round1_score: float = Field(description="Quick initial triage score 0-100")
    triage_note: str = Field(description="1-sentence screening note")

class Round1BatchOutput(BaseModel):
    screened: list[Round1Score]

# Round 2 Schema: Deep analysis of Top 10
class DeepCandidateAnalysis(BaseModel):
    candidate_id: str
    name: str
    deep_score: float = Field(description="Comprehensive match score from 0 to 100")
    matched_must_haves: list[str] = Field(default_factory=list)
    missing_must_haves: list[str] = Field(default_factory=list)
    matched_nice_to_haves: list[str] = Field(default_factory=list)
    years_of_experience_estimated: Optional[float] = Field(default=None)
    key_strengths: list[str] = Field(description="Concrete strengths backed by resume evidence")
    critical_gaps: list[str] = Field(description="Specific missing skills, depth, or experience gaps")
    reasoning: str = Field(description="Detailed justification for score and rank")

# Round 3 Schema: Final Hire / No-Hire + Borderline Improvement Plan
class FinalDecision(BaseModel):
    candidate_id: str
    recommendation: Literal["HIRE", "BORDERLINE", "NO-HIRE"] = Field(
        description="HIRE (strong fit >=80), BORDERLINE (promising with fixable gaps 60-79), NO-HIRE (<60 or critical blocker)"
    )
    decision_rationale: str = Field(description="Executive summary explaining the final hiring verdict")
    improvement_suggestions: list[str] = Field(
        default_factory=list,
        description="Actionable skill, project, or experience improvements for BORDERLINE candidates (or key upskilling areas)"
    )

class IntentClassification(BaseModel):
    intent: Literal["refine_requirements", "chat_qa", "exit"]


# ==========================================
# 2. LANGGRAPH STATE
# ==========================================

class MatchingAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    raw_jd: str
    parsed_jd_text: str
    requirements: Optional[dict]

    # Part C Multi-Round Funnel State
    round1_pool: list[dict]          # Up to 100 retrieved resumes -> scored & filtered to Top 10
    top10_deep_analysis: list[dict]  # Round 2 deep evaluation of Top 10
    shortlist: list[dict]            # Round 3 final ranked shortlist with Hire/No-Hire & explainability
    previous_shortlist: list[dict]   # Snapshot for refinement deltas

    report: str
    is_refinement: bool


# ==========================================
# 3. AGENT TOOLS (Part A.2)
# ==========================================

@tool
def extract_requirements(jd: str) -> dict:
    """Parse a job description into structured must-have vs nice-to-have skills and experience."""
    structured_llm = get_llm().with_structured_output(JobRequirements)
    prompt = (
        "Extract the structured job requirements from the text below. "
        "Clearly separate 'must_have_skills' from 'nice_to_have_skills'.\n\n"
        f"Job Description:\n{jd}"
    )
    res: JobRequirements = structured_llm.invoke(prompt)
    return res.model_dump()

@tool
def compare_candidates(candidate_ids: list[str]) -> str:
    """Perform a head-to-head comparison of specific candidates using their stored resumes."""
    profiles = []
    for cid in candidate_ids:
        matches = query_candidates_fast(cid, top_k=3)
        exact = next((m for m in matches if m["candidate_id"] == cid.lower()), matches[0] if matches else None)
        if exact:
            profiles.append(f"### {exact['name']} ({exact['candidate_id']})\n{exact['full_resume'][:2200]}")
        else:
            profiles.append(f"### {cid}\nResume not found.")

    prompt = (
        "Compare these candidates head-to-head in a concise markdown table followed by "
        "strengths, gaps, and hiring trade-offs:\n\n" + "\n\n---\n\n".join(profiles)
    )
    return get_llm(temperature=0.1).invoke(prompt).content

@tool
def generate_interview_questions(candidate_id: str, focus_role: str = "") -> str:
    """Generate tailored technical and behavioral screening questions for a candidate."""
    matches = query_candidates_fast(candidate_id, top_k=2)
    candidate = next((m for m in matches if m["candidate_id"] == candidate_id.lower()), matches[0] if matches else None)
    resume_text = candidate["full_resume"][:2500] if candidate else "No resume found."

    prompt = (
        f"Generate 5 targeted screening interview questions for candidate '{candidate_id}' "
        f"(Role context: {focus_role or 'General Technical Fit'}). "
        "Include: 2 questions verifying claimed experience, 2 probing potential skill gaps, "
        "and 1 scenario/architecture question. Include what a strong answer looks like.\n\n"
        f"Candidate Resume:\n{resume_text}"
    )
    return get_llm(temperature=0.2).invoke(prompt).content


# ==========================================
# 4. GRAPH NODES (Part C Multi-Round Funnel)
# ==========================================

def parse_jd_node(state: MatchingAgentState) -> dict:
    raw = state["raw_jd"].strip()
    parsed = read_document_text(raw) if raw.endswith((".txt", ".md", ".pdf")) else raw
    return {"parsed_jd_text": parsed}

def extract_requirements_node(state: MatchingAgentState) -> dict:
    req_dict = extract_requirements.invoke({"jd": state["parsed_jd_text"]})
    return {"requirements": req_dict}

def round1_initial_screen_node(state: MatchingAgentState) -> dict:
    """ROUND 1: Screen up to 100 resumes via vector search + batch triage -> narrow down to Top 10."""
    req = state["requirements"] or {}
    query_str = (
        f"Role: {req.get('role_title', '')}. "
        f"Must-have skills: {', '.join(req.get('must_have_skills', []))}. "
        f"Nice-to-have: {', '.join(req.get('nice_to_have_skills', []))}. "
        f"Minimum experience: {req.get('min_years_experience') or 0} years."
    )

    # Retrieve up to 100 candidate matches from Chroma
    raw_pool = query_candidates_fast(query=query_str, top_k=100)
    if not raw_pool:
        return {"round1_pool": []}

    # Score in batches of 15 to respect local Ollama context window
    triage_llm = get_llm(temperature=0.0).with_structured_output(Round1BatchOutput)
    scored_map: dict[str, dict] = {c["candidate_id"]: c for c in raw_pool}

    batch_size = 15
    for i in range(0, len(raw_pool), batch_size):
        batch = raw_pool[i : i + batch_size]
        snippets_text = "\n\n".join(
            f"ID: {c['candidate_id']} | Name: {c['name']}\nSnippet: {c['matched_snippet'][:500]}"
            for c in batch
        )
        prompt = (
            "Perform a fast Round-1 resume triage (score 0-100) against these job requirements:\n"
            f"{json.dumps(req)}\n\nCandidates:\n{snippets_text}"
        )
        batch_res: Round1BatchOutput = triage_llm.invoke(prompt)
        for item in batch_res.screened:
            if item.candidate_id in scored_map:
                scored_map[item.candidate_id]["round1_score"] = item.round1_score
                scored_map[item.candidate_id]["triage_note"] = item.triage_note

    # Sort all screened resumes and keep Top 10 for Round 2
    ranked_pool = sorted(
        scored_map.values(),
        key=lambda x: x.get("round1_score", 0.0),
        reverse=True,
    )
    top10 = ranked_pool[:10]

    # Load full resume text ONLY for the Top 10 advancing to Round 2
    for c in top10:
        c["full_resume"] = read_document_text(c["source_file"])

    return {"round1_pool": top10}

def round2_deep_analysis_node(state: MatchingAgentState) -> dict:
    """ROUND 2: Deep full-resume analysis of the Top 10 candidates (strengths, gaps, skill audit)."""
    req = state["requirements"] or {}
    top10 = state.get("round1_pool", [])
    if not top10:
        return {"top10_deep_analysis": []}

    analyzer_llm = get_llm(temperature=0.0).with_structured_output(DeepCandidateAnalysis)
    analyzed: list[dict] = []

    for c in top10:
        prompt = (
            "Conduct a deep Round-2 technical resume evaluation against the job requirements.\n"
            "- Populate `matched_must_haves`, `missing_must_haves`, and `matched_nice_to_haves` accurately.\n"
            "- List specific, evidence-backed `key_strengths` and `critical_gaps`.\n"
            "- Score strictly from 0 to 100.\n\n"
            f"JOB REQUIREMENTS:\n{json.dumps(req, indent=2)}\n\n"
            f"CANDIDATE: {c['name']} (`{c['candidate_id']}`)\n"
            f"FULL RESUME:\n{c['full_resume'][:3500]}"
        )
        res: DeepCandidateAnalysis = analyzer_llm.invoke(prompt)
        entry = res.model_dump()
        entry["round1_score"] = c.get("round1_score", 0.0)
        analyzed.append(entry)

    analyzed.sort(key=lambda x: x["deep_score"], reverse=True)
    for idx, item in enumerate(analyzed, start=1):
        item["rank"] = idx

    return {"top10_deep_analysis": analyzed}

def round3_final_decision_node(state: MatchingAgentState) -> dict:
    """ROUND 3: Generate Hire / Borderline / No-Hire verdicts + improvement suggestions for borderline candidates."""
    req = state["requirements"] or {}
    analyzed = state.get("top10_deep_analysis", [])
    previous_shortlist = state.get("shortlist", [])

    if not analyzed:
        return {"previous_shortlist": previous_shortlist, "shortlist": []}

    decider_llm = get_llm(temperature=0.1).with_structured_output(FinalDecision)
    final_shortlist: list[dict] = []

    for c in analyzed:
        prompt = (
            "You are the final hiring committee chair. Review this candidate's Round-2 deep analysis "
            "and issue a final verdict:\n"
            "- `HIRE`: Strong match across must-haves and experience (typically score >= 80).\n"
            "- `BORDERLINE`: Solid core foundation but missing 1-2 must-haves or slightly short on experience (typically score 60-79).\n"
            "- `NO-HIRE`: Missing critical core requirements (typically score < 60).\n"
            "- If `BORDERLINE` (or close to threshold), provide 2-4 concrete, actionable `improvement_suggestions` "
            "(e.g., specific technologies to build projects in, certifications, or experience milestones needed to become a Hire).\n\n"
            f"JOB REQUIREMENTS:\n{json.dumps(req, indent=2)}\n\n"
            f"ROUND-2 DEEP ANALYSIS:\n{json.dumps(c, indent=2)}"
        )
        decision: FinalDecision = decider_llm.invoke(prompt)
        merged = {**c, **decision.model_dump()}
        merged["score"] = c["deep_score"]  # Compatibility alias for Q&A and delta checks
        final_shortlist.append(merged)

    return {
        "previous_shortlist": previous_shortlist,
        "shortlist": final_shortlist,
    }

def generate_report_node(state: MatchingAgentState) -> dict:
    """Generates a detailed, explainable multi-round report with verdicts, strengths, gaps, and improvement tips."""
    req = state.get("requirements") or {}
    shortlist = state.get("shortlist", [])
    prev = {c["candidate_id"]: c for c in state.get("previous_shortlist", [])}
    is_refinement = state.get("is_refinement", False)

    lines = [f"## Multi-Round Candidate Screening Report — {req.get('role_title', 'Target Role')}"]
    lines.append(
        f"**Must-Haves:** {', '.join(req.get('must_have_skills', [])) or 'None'} | "
        f"**Nice-to-Haves:** {', '.join(req.get('nice_to_have_skills', [])) or 'None'} | "
        f"**Min Exp:** {req.get('min_years_experience') or 'Any'} yrs"
    )
    lines.append(f"**Funnel Summary:** Screened pool → Top {len(shortlist)} Deep-Analyzed → Final Hiring Decisions\n")

    if not shortlist:
        lines.append("No matching candidates found in `./data/resumes`.")
    else:
        for c in shortlist:
            delta_badge = ""
            if is_refinement and c["candidate_id"] in prev:
                old_rank = prev[c["candidate_id"]]["rank"]
                old_score = prev[c["candidate_id"]]["score"]
                rank_diff = old_rank - c["rank"]
                arrow = f"▲ +{rank_diff}" if rank_diff > 0 else (f"▼ {rank_diff}" if rank_diff < 0 else "▬ 0")
                delta_badge = f" *(Prev: #{old_rank}, {old_score:.0f} → {arrow})*"
            elif is_refinement:
                delta_badge = " *(New to Top 10)*"

            verdict = c.get("recommendation", "REVIEW")
            lines.append(
                f"### #{c['rank']} {c['name']} (`{c['candidate_id']}`) — "
                f"**[{verdict}]** | Score: {c['deep_score']:.0f}/100 (R1: {c.get('round1_score', 0):.0f}){delta_badge}"
            )
            lines.append(f"- **Decision Rationale:** {c.get('decision_rationale', '')}")
            lines.append(f"- **Matched Must-Haves:** {', '.join(c.get('matched_must_haves', [])) or 'None'}")
            lines.append(f"- **Missing Must-Haves:** {', '.join(c.get('missing_must_haves', [])) or 'None'}")
            lines.append(f"- **Strengths:** {'; '.join(c.get('key_strengths', [])) or 'None'}")
            lines.append(f"- **Gaps:** {'; '.join(c.get('critical_gaps', [])) or 'None'}")

            if c.get("improvement_suggestions"):
                lines.append("- **Improvement Suggestions (Borderline / Upskilling):**")
                for tip in c["improvement_suggestions"]:
                    lines.append(f"  - {tip}")
            lines.append("")

    if is_refinement and prev:
        explanation_prompt = (
            "Briefly summarize in 3-4 bullet points why the candidate rankings and Hire/No-Hire verdicts changed "
            "after updating the requirements.\n\n"
            f"Updated Requirements: {json.dumps(req)}\n"
            f"Previous Shortlist: {json.dumps(list(prev.values()))}\n"
            f"New Shortlist: {json.dumps(shortlist)}"
        )
        delta_summary = get_llm(temperature=0.1).invoke(explanation_prompt).content
        lines.append("### What Changed & Why")
        lines.append(delta_summary)

    report_md = "\n".join(lines)
    return {
        "report": report_md,
        "messages": [AIMessage(content=report_md)],
        "is_refinement": False,
    }

def human_feedback_node(
    state: MatchingAgentState,
) -> Command[Literal["refine_requirements", "conversational_qa", "__end__"]]:
    user_input = interrupt("Ask a follow-up question, refine requirements, or type 'exit':")
    text = str(user_input).strip()
    lower_text = text.lower()

    if lower_text in {"exit", "quit", "done", "q"}:
        return Command(goto=END)

    msg_update = {"messages": [HumanMessage(content=text)]}

    qa_starters = (
        "why ", "how ", "what ", "who ", "which ", "when ",
        "compare", "explain", "tell me", "generate interview", "interview questions", "previous"
    )
    if lower_text.startswith(qa_starters) or "previous question" in lower_text:
        return Command(goto="conversational_qa", update=msg_update)

    classifier = get_llm(temperature=0.0).with_structured_output(IntentClassification)
    classification: IntentClassification = classifier.invoke(
        "Classify the recruiter's message into 'chat_qa', 'refine_requirements', or 'exit':\n"
        f"Message: \"{text}\""
    )

    if classification.intent == "exit":
        return Command(goto=END)
    elif classification.intent == "refine_requirements":
        return Command(goto="refine_requirements", update=msg_update)
    else:
        return Command(goto="conversational_qa", update=msg_update)

def refine_requirements_node(state: MatchingAgentState) -> dict:
    current_req = state.get("requirements") or {}
    latest_instruction = state["messages"][-1].content

    updater_llm = get_llm(temperature=0.0).with_structured_output(JobRequirements)
    prompt = (
        "Update the existing JobRequirements JSON based on the recruiter's new instruction. "
        "Keep unchanged fields intact.\n\n"
        f"Current Requirements:\n{json.dumps(current_req, indent=2)}\n\n"
        f"Recruiter Instruction:\n{latest_instruction}"
    )
    updated: JobRequirements = updater_llm.invoke(prompt)
    return {
        "requirements": updated.model_dump(),
        "is_refinement": True,
    }

def conversational_qa_node(state: MatchingAgentState) -> Command[Literal["human_feedback"]]:
    tools = [
        read_file,
        list_files,
        write_file,
        search_in_file,
        search_resumes_rag,
        extract_requirements,
        compare_candidates,
        generate_interview_questions,
    ]
    tool_map = {t.name: t for t in tools}

    # 1. Extract prior turns and current question from LangGraph state["messages"]
    all_messages = state.get("messages", [])
    prior_messages = all_messages[:-1]  # Everything before the current question
    current_question = all_messages[-1].content if all_messages else ""
    q_lower = current_question.lower().strip()

    # Fast, exact recall when user asks about their previous question(s)
    if any(phrase in q_lower for phrase in ("previous question", "last question", "what did i ask", "earlier question")):
        prior_user_msgs = [m.content for m in prior_messages if isinstance(m, HumanMessage)]
        if len(prior_user_msgs) >= 2:
            reply = f'Your previous question was: **"{prior_user_msgs[-1]}"**'
        elif len(prior_user_msgs) == 1:
            reply = f'Your only prior input in this session was the initial job description: **"{prior_user_msgs[0]}"**'
        else:
            reply = "You haven't asked any previous questions in this session yet."
        return Command(
            goto="human_feedback",
            update={"messages": [AIMessage(content=reply)]},
        )

    # 2. Build an explicit, readable transcript of ALL prior turns for contextual follow-ups
    history_lines = []
    user_turn_num = 0
    for m in prior_messages:
        if isinstance(m, HumanMessage):
            user_turn_num += 1
            label = "Initial JD/Query" if user_turn_num == 1 else f"Follow-up Question #{user_turn_num - 1}"
            history_lines.append(f'{label}: "{m.content}"')
        elif isinstance(m, AIMessage) and m.content:
            snippet = m.content[:400] + "... [Report truncated]" if len(m.content) > 400 else m.content
            history_lines.append(f"Assistant Reply: {snippet}")

    history_transcript = "\n".join(history_lines) if history_lines else "(No prior messages yet)"

    # 3. Compact shortlist context
    compact_shortlist = [
        {
            "rank": c.get("rank"),
            "candidate_id": c.get("candidate_id"),
            "name": c.get("name"),
            "score": c.get("deep_score", c.get("score")),
            "verdict": c.get("recommendation"),
            "matched_must_haves": c.get("matched_must_haves", []),
            "missing_must_haves": c.get("missing_must_haves", []),
            "strengths": c.get("key_strengths", []),
            "gaps": c.get("critical_gaps", []),
            "reasoning": c.get("reasoning", ""),
        }
        for c in state.get("shortlist", [])
    ]

    prompt_text = (
        "You are an AI Recruitment Assistant helping a recruiter analyze candidate screening results.\n\n"
        "=== CONVERSATION HISTORY (EARLIER TURNS IN THIS SESSION) ===\n"
        f"{history_transcript}\n"
        "=============================================================\n\n"
        f"Current Job Requirements:\n{json.dumps(state.get('requirements', {}), indent=2)}\n\n"
        f"Final Shortlist Summary:\n{json.dumps(compact_shortlist, indent=2)}\n\n"
        f"Current User Message: {current_question}\n\n"
        "Instructions:\n"
        "- Use the CONVERSATION HISTORY block above when the user refers to earlier questions or answers (e.g., 'tell me more about that candidate').\n"
        "- If the user asks why one candidate ranked higher than another, explain using the Final Shortlist Summary.\n"
        "- Only call tools if the user asks to compare candidates side-by-side, generate interview questions, search resumes, or read/write files."
    )

    # 4. Only bind tools if the user actually needs a tool action
    needs_tools = any(
        kw in q_lower
        for kw in ("compare", "interview", "search", "file", "save", "write", "read", "list", "extract")
    )

    if needs_tools:
        llm_with_tools = get_llm(temperature=0.1).bind_tools(tools)
        convo = [HumanMessage(content=prompt_text)]
        ai_msg = llm_with_tools.invoke(convo)

        for _ in range(3):
            if not ai_msg.tool_calls:
                break
            convo.append(ai_msg)
            for tc in ai_msg.tool_calls:
                fn = tool_map.get(tc["name"])
                output = fn.invoke(tc["args"]) if fn else f"Unknown tool: {tc['name']}"
                convo.append(ToolMessage(content=str(output), tool_call_id=tc["id"]))
            ai_msg = llm_with_tools.invoke(convo)
    else:
        ai_msg = get_llm(temperature=0.1).invoke([HumanMessage(content=prompt_text)])

    return Command(
        goto="human_feedback",
        update={"messages": [ai_msg]},
    )


# ==========================================
# 5. GRAPH BUILDER & CLI RUNNER
# ==========================================

def build_matching_graph():
    builder = StateGraph(MatchingAgentState)

    builder.add_node("parse_jd", parse_jd_node)
    builder.add_node("extract_requirements", extract_requirements_node)
    builder.add_node("round1_initial_screen", round1_initial_screen_node)
    builder.add_node("round2_deep_analysis", round2_deep_analysis_node)
    builder.add_node("round3_final_decision", round3_final_decision_node)
    builder.add_node("generate_report", generate_report_node)
    builder.add_node("human_feedback", human_feedback_node)
    builder.add_node("refine_requirements", refine_requirements_node)
    builder.add_node("conversational_qa", conversational_qa_node)

    builder.add_edge(START, "parse_jd")
    builder.add_edge("parse_jd", "extract_requirements")
    builder.add_edge("extract_requirements", "round1_initial_screen")
    builder.add_edge("round1_initial_screen", "round2_deep_analysis")
    builder.add_edge("round2_deep_analysis", "round3_final_decision")
    builder.add_edge("round3_final_decision", "generate_report")
    builder.add_edge("generate_report", "human_feedback")

    # Iterative refinement re-runs the 3-round screening funnel
    builder.add_edge("refine_requirements", "round1_initial_screen")

    return builder.compile(checkpointer=MemorySaver())


if __name__ == "__main__":
    print("Indexing resumes from ./data/resumes...")
    count = index_resumes("./data/resumes")
    print(f"Indexed {count} resumes into Chroma.\n")

    graph = build_matching_graph()
    config = {"configurable": {"thread_id": "recruiter-session-1"}}

    initial_input = input("Enter JD file path (e.g. ./data/job_description.txt) or paste JD/query:\n> ").strip()
    if not initial_input:
        initial_input = "./data/job_description.txt"

    for event in graph.stream(
        {"raw_jd": initial_input, "messages": [HumanMessage(content=initial_input)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, output in event.items():
            if node_name == "round1_initial_screen":
                print(f"[Round 1 Complete] Narrowed pool to Top {len(output.get('round1_pool', []))} candidates.")
            elif node_name == "round2_deep_analysis":
                print(f"[Round 2 Complete] Deep analysis finished for {len(output.get('top10_deep_analysis', []))} candidates.")
            elif node_name == "round3_final_decision":
                print("[Round 3 Complete] Generated Hire / Borderline / No-Hire decisions.")
            elif node_name == "generate_report" and "report" in output:
                print("\n" + output["report"] + "\n")

    while True:
        state_snapshot = graph.get_state(config)
        if not state_snapshot.next:
            print("Session ended.")
            break

        user_msg = input("\nYou (ask a question, refine criteria, or type 'exit'):\n> ").strip()
        for event in graph.stream(Command(resume=user_msg), config=config, stream_mode="updates"):
            for node_name, output in event.items():
                if node_name == "generate_report" and "report" in output:
                    print("\n" + output["report"] + "\n")
                elif node_name == "conversational_qa" and "messages" in output:
                    print("\nAgent:\n" + output["messages"][-1].content + "\n")