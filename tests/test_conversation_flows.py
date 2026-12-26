import uuid
from pathlib import Path
from langchain_core.messages import HumanMessage
from langgraph.types import Command

from matching_agent import build_matching_graph


def _run_turn(graph, config: dict, user_text: str, is_first: bool = False) -> tuple[str, dict]:
    payload = (
        {"raw_jd": user_text, "messages": [HumanMessage(content=user_text)]}
        if is_first
        else Command(resume=user_text)
    )
    last_report = ""
    last_qa = ""

    for event in graph.stream(payload, config=config, stream_mode="updates"):
        for node_name, output in event.items():
            if node_name == "generate_report" and "report" in output:
                last_report = output["report"]
            elif node_name == "conversational_qa" and "messages" in output:
                last_qa = output["messages"][-1].content

    snapshot = graph.get_state(config)
    return (last_report or last_qa), snapshot.values


def _new_config() -> dict:
    return {"configurable": {"thread_id": f"test-{uuid.uuid4().hex[:8]}"}}


def test_flow_1_multi_round_funnel_and_explainability():
    graph = build_matching_graph()
    config = _new_config()

    reply, state = _run_turn(graph, config, "./data/job_description.txt", is_first=True)
    shortlist = state.get("shortlist", [])

    assert len(shortlist) > 0, "Expected non-empty shortlist"
    assert len(shortlist) <= 10, "Round 1/2/3 should cap shortlist at Top 10"
    assert "Multi-Round Candidate Screening Report" in reply
    for c in shortlist:
        assert c.get("recommendation") in {"HIRE", "BORDERLINE", "NO-HIRE"}
        assert "key_strengths" in c and "critical_gaps" in c
        if c.get("recommendation") == "BORDERLINE":
            assert len(c.get("improvement_suggestions", [])) > 0


def test_flow_2_ranking_qa_and_exact_history_recall():
    graph = build_matching_graph()
    config = _new_config()

    _run_turn(graph, config, "./data/job_description.txt", is_first=True)
    q1 = "why aarav sharma is ranked at top?"
    ans1, _ = _run_turn(graph, config, q1)
    assert len(ans1.strip()) > 0

    ans2, _ = _run_turn(graph, config, "what was my previous question?")
    assert q1 in ans2.lower()


def test_flow_3_requirement_refinement_re_screens_funnel():
    graph = build_matching_graph()
    config = _new_config()

    _, state_before = _run_turn(graph, config, "./data/job_description.txt", is_first=True)
    before_ids = [c["candidate_id"] for c in state_before.get("shortlist", [])]

    report_after, state_after = _run_turn(
        graph,
        config,
        "Require at least 6 years of experience and make GraphQL and AWS must-haves.",
    )
    after_ids = [c["candidate_id"] for c in state_after.get("shortlist", [])]

    assert "Multi-Round Candidate Screening Report" in report_after
    assert state_after["requirements"]["min_years_experience"] >= 6
    assert before_ids != after_ids or state_after.get("previous_shortlist")


def test_flow_4_head_to_head_comparison_tool():
    graph = build_matching_graph()
    config = _new_config()

    _, state = _run_turn(graph, config, "./data/job_description.txt", is_first=True)
    top_ids = [c["candidate_id"] for c in state["shortlist"][:2]]
    assert len(top_ids) == 2

    comp_reply, _ = _run_turn(graph, config, f"Compare {top_ids[0]} and {top_ids[1]} side by side")
    assert len(comp_reply.strip()) > 50


def test_flow_5_interview_questions_and_followup_context():
    graph = build_matching_graph()
    config = _new_config()

    _, state = _run_turn(graph, config, "./data/job_description.txt", is_first=True)
    top_candidate = state["shortlist"][0]

    q_reply, _ = _run_turn(
        graph,
        config,
        f"Generate interview questions for {top_candidate['candidate_id']}",
    )
    assert len(q_reply.strip()) > 50

    hist_reply, _ = _run_turn(graph, config, "what was my previous question?")
    assert top_candidate["candidate_id"] in hist_reply.lower()


def test_flow_6_thread_isolation_and_clean_exit():
    graph = build_matching_graph()
    cfg_a = _new_config()
    cfg_b = _new_config()

    _run_turn(graph, cfg_a, "./data/job_description.txt", is_first=True)
    _run_turn(graph, cfg_a, "why aarav sharma is ranked at top?")

    _run_turn(graph, cfg_b, "./data/job_description.txt", is_first=True)
    isolated_reply, _ = _run_turn(graph, cfg_b, "what was my previous question?")
    assert "aarav" not in isolated_reply.lower()

    graph.stream(Command(resume="exit"), config=cfg_b, stream_mode="updates")
    assert graph.get_state(cfg_b).next == ()


if __name__ == "__main__":
    out_lines = ["# Test Conversation Flows Transcript\n"]
    transcript_path = Path("./test_flows_transcript.md")
    graph = build_matching_graph()

    # Run the initial 3-round screening once on a base thread, then branch/test all 6 flows cleanly
    flows = [
        ("Flow 1: Initial 3-Round Funnel & Explainability", ["./data/job_description.txt"]),
        ("Flow 2: Ranking Justification & Exact History Recall", ["why aarav sharma is ranked at top?", "what was my previous question?"]),
        ("Flow 3: Head-to-Head Candidate Comparison", ["Compare aarav_sharma and priya_nair side by side"]),
        ("Flow 4: Tailored Interview Prep & Contextual Recall", ["Generate interview questions for aarav_sharma", "what was my previous question?"]),
        ("Flow 5: Iterative Requirement Refinement & Deltas", ["Require at least 6 years of experience and make GraphQL must-have."]),
        ("Flow 6: Clean Exit", ["exit"]),
    ]

    cfg = _new_config()
    for flow_idx, (title, turns) in enumerate(flows):
        print(f"Running {title}...", flush=True)
        out_lines.append(f"## {title}\n")
        for turn_idx, t in enumerate(turns):
            print(f"  -> Turn: {t}", flush=True)
            out_lines.append(f"**User:** {t}\n")
            if t == "exit":
                list(graph.stream(Command(resume="exit"), config=cfg, stream_mode="updates"))
                out_lines.append("**Agent:** *(Session ended)*\n")
            else:
                is_first = (flow_idx == 0 and turn_idx == 0)
                ans, _ = _run_turn(graph, cfg, t, is_first=is_first)
                out_lines.append(f"**Agent:**\n\n{ans}\n")

        # Save after each flow so you can inspect progress immediately
        transcript_path.write_text("\n".join(out_lines), encoding="utf-8")

    print(f"\nDone! Saved full transcript to {transcript_path.resolve()}", flush=True)