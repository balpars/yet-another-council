import asyncio
import json
import random
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from council.providers import (
    EventCallback,
    ParticipantSpec,
    ask_participants_parallel,
    get_all_providers,
    normalize_participants,
)


@dataclass
class StageRecord:
    stage_id: str
    stage_title: str
    stage_type: str  # "parallel", "judge", "voting"
    responses: dict[str, dict] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


@dataclass
class CouncilResult:
    question: str
    algorithm: str
    judge_provider: str
    active_providers: list[str]
    stages: list[StageRecord]
    final_decision: str
    total_duration_sec: float
    scoreboard: Optional[dict] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        total_calls = 0
        total_chars = len(self.question or "")
        for st in self.stages:
            for r in st.responses.values():
                total_calls += 1
                total_chars += len(r.get("content") or "") + len(self.question or "")
        data["telemetry"] = {
            "total_calls": total_calls,
            "estimated_tokens": max(120, int(total_chars / 3.8)),
        }
        return data


def _extract_json_block(text: str) -> Optional[dict]:
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fence_match.group(1) if fence_match else None
    if not candidate:
        brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
        candidate = brace_match.group(1) if brace_match else None
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except Exception:
        return None


async def _emit(on_event: EventCallback, payload: dict) -> None:
    if on_event:
        await on_event(payload)


def _resolve_judge_spec(
    judge_id: str,
    seats: list[ParticipantSpec],
    models: Optional[dict[str, str]] = None,
    efforts: Optional[dict[str, str]] = None,
) -> ParticipantSpec:
    models = models or {}
    efforts = efforts or {}
    for s in seats:
        if s.seat_id == judge_id:
            return s
    for s in seats:
        if s.provider_id == judge_id:
            return s
    all_p = get_all_providers()
    base_pid = judge_id if judge_id in all_p else (seats[0].provider_id if seats else "claude")
    base = all_p[base_pid]
    return ParticipantSpec(
        seat_id=f"judge_{base_pid}",
        provider_id=base_pid,
        name=base.name,
        model=models.get(base_pid) or base.default_model,
        effort=efforts.get(base_pid) or base.default_effort,
    )


async def run_multi_agent_debate(
    question: str,
    seats: list[ParticipantSpec],
    judge_spec: ParticipantSpec,
    rounds: int = 2,
    on_event: EventCallback = None,
) -> CouncilResult:
    start_ts = time.monotonic()
    stages: list[StageRecord] = []
    seat_by_id = {s.seat_id: s for s in seats}

    # --- Round 1: Independent Answers ---
    stage_1_title = "Round 1: Independent First Opinions"
    await _emit(on_event, {"type": "stage_start", "stage_id": "round_1", "stage_title": stage_1_title})

    initial_prompts = {
        s.seat_id: (
            f"User Question / Problem:\n{question}\n\n"
            "Provide a comprehensive, well-reasoned, and structured answer from your specialized perspective."
        )
        for s in seats
    }
    current_responses = await ask_participants_parallel(
        participants=seats,
        prompts_by_seat=initial_prompts,
        stage_id="round_1",
        stage_title=stage_1_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="round_1",
            stage_title=stage_1_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in current_responses.items()},
        )
    )

    # --- Round 2..N: Cross-Critique & Revision ---
    for r in range(2, rounds + 1):
        stage_id = f"round_{r}"
        stage_title = f"Round {r}: Cross-Critique & Revision"
        await _emit(on_event, {"type": "stage_start", "stage_id": stage_id, "stage_title": stage_title})

        debate_prompts: dict[str, str] = {}
        for s in seats:
            sid = s.seat_id
            own_prev = current_responses[sid].content if current_responses[sid].ok else "(No response in previous round)"
            peers_text = "\n\n".join(
                f"=== {seat_by_id[other_id].name}'s Argument ===\n{resp.content}"
                for other_id, resp in current_responses.items()
                if other_id != sid and resp.ok
            )
            debate_prompts[sid] = (
                f"Original Question:\n{question}\n\n"
                f"Your Previous Answer ({s.name}):\n{own_prev}\n\n"
                f"Other Council Members' Answers:\n{peers_text}\n\n"
                "YOUR TASK:\n"
                "1. Briefly evaluate the strong points and any logical flaws or blind spots in your peers' arguments.\n"
                "2. Avoid sycophancy — do not abandon a correct position just to conform, but update your view if a peer "
                "presented concrete evidence or an angle you missed.\n"
                "3. Present your refined, stronger final argument."
            )

        current_responses = await ask_participants_parallel(
            participants=seats,
            prompts_by_seat=debate_prompts,
            stage_id=stage_id,
            stage_title=stage_title,
            on_event=on_event,
        )
        stages.append(
            StageRecord(
                stage_id=stage_id,
                stage_title=stage_title,
                stage_type="parallel",
                responses={k: asdict(v) for k, v in current_responses.items()},
            )
        )

    # --- Final: Judge Synthesis ---
    judge_title = f"Final: Supreme Judge Verdict ({judge_spec.name})"
    await _emit(on_event, {"type": "stage_start", "stage_id": "final_judge", "stage_title": judge_title})

    all_history_parts = []
    for st in stages:
        round_block = [f"### {st.stage_title}"]
        for sid, rdict in st.responses.items():
            if rdict.get("ok"):
                round_block.append(f"**[{rdict['provider_name']}]**:\n{rdict['content']}")
        all_history_parts.append("\n\n".join(round_block))

    full_transcript = "\n\n---\n\n".join(all_history_parts)
    judge_prompt = (
        f"User Question:\n{question}\n\n"
        f"Council Deliberation Transcript:\n{full_transcript}\n\n"
        "You are the Supreme Judge of this council. Your task:\n"
        "1. **Points of Consensus:** Key truths agreed upon by the council members.\n"
        "2. **Key Disagreements & Resolution:** Which member was right where, and which critiques were valid?\n"
        "3. **Final Verdict / Synthesized Answer:** The most accurate, complete, and actionable final answer distilled from the debate."
    )

    judge_map = await ask_participants_parallel(
        participants=[judge_spec],
        prompts_by_seat={judge_spec.seat_id: judge_prompt},
        stage_id="final_judge",
        stage_title=judge_title,
        on_event=on_event,
    )
    judge_resp = judge_map[judge_spec.seat_id]

    stages.append(
        StageRecord(
            stage_id="final_judge",
            stage_title=judge_title,
            stage_type="judge",
            responses={judge_spec.seat_id: asdict(judge_resp)},
        )
    )

    return CouncilResult(
        question=question,
        algorithm="debate",
        judge_provider=judge_spec.name,
        active_providers=[s.name for s in seats],
        stages=stages,
        final_decision=judge_resp.content,
        total_duration_sec=round(time.monotonic() - start_ts, 2),
    )


async def run_karpathy_council(
    question: str,
    seats: list[ParticipantSpec],
    judge_spec: ParticipantSpec,
    on_event: EventCallback = None,
) -> CouncilResult:
    """Karpathy's 3-Stage LLM Council."""
    start_ts = time.monotonic()
    stages: list[StageRecord] = []
    seat_by_id = {s.seat_id: s for s in seats}

    s1_title = "Stage 1: First Opinions"
    await _emit(on_event, {"type": "stage_start", "stage_id": "kp_stage1", "stage_title": s1_title})

    s1_prompts = {s.seat_id: question for s in seats}
    s1_responses = await ask_participants_parallel(
        participants=seats,
        prompts_by_seat=s1_prompts,
        stage_id="kp_stage1",
        stage_title=s1_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="kp_stage1",
            stage_title=s1_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in s1_responses.items()},
        )
    )

    valid_sids = [sid for sid, r in s1_responses.items() if r.ok]
    shuffled_sids = valid_sids.copy()
    random.shuffle(shuffled_sids)
    labels = [f"Response_{chr(65 + i)}" for i in range(len(shuffled_sids))]
    label_to_sid = dict(zip(labels, shuffled_sids))

    anon_text = "\n\n".join(
        f"=== {lbl} ===\n{s1_responses[sid].content}" for lbl, sid in label_to_sid.items()
    )

    s2_title = "Stage 2: Anonymous Peer Review & Ranking"
    await _emit(
        on_event,
        {
            "type": "stage_start",
            "stage_id": "kp_stage2",
            "stage_title": s2_title,
            "mapping": {lbl: seat_by_id[sid].name for lbl, sid in label_to_sid.items()},
        },
    )

    peer_prompt = (
        f"User Question:\n{question}\n\n"
        "Below are anonymized responses generated by different council members:\n\n"
        f"{anon_text}\n\n"
        "YOUR TASK (Anonymous Peer Review):\n"
        "1. Objectively critique each anonymized response (`Response_A`, `Response_B`, etc.) for accuracy, depth, "
        "potential hallucinations, and omissions.\n"
        "2. Rank the responses from best to worst (e.g., `Ranking: Response_B > Response_A > Response_C`) and explain why."
    )
    s2_prompts = {s.seat_id: peer_prompt for s in seats}
    s2_responses = await ask_participants_parallel(
        participants=seats,
        prompts_by_seat=s2_prompts,
        stage_id="kp_stage2",
        stage_title=s2_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="kp_stage2",
            stage_title=s2_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in s2_responses.items()},
            metadata={"mapping": {lbl: seat_by_id[sid].name for lbl, sid in label_to_sid.items()}},
        )
    )

    s3_title = f"Stage 3: Chairman Synthesis ({judge_spec.name})"
    await _emit(on_event, {"type": "stage_start", "stage_id": "kp_stage3", "stage_title": s3_title})

    revealed_opinions = "\n\n".join(
        f"=== {lbl} (Member: {seat_by_id[sid].name}) ===\n{s1_responses[sid].content}"
        for lbl, sid in label_to_sid.items()
    )
    peer_reviews_text = "\n\n".join(
        f"=== Peer Review by {seat_by_id[sid].name} ===\n{resp.content}"
        for sid, resp in s2_responses.items()
        if resp.ok
    )
    chairman_prompt = (
        f"User Question:\n{question}\n\n"
        f"STAGE 1 RESPONSES:\n{revealed_opinions}\n\n"
        f"STAGE 2 ANONYMOUS PEER REVIEWS & RANKINGS:\n{peer_reviews_text}\n\n"
        "You are the Chairman of the Council. Your task:\n"
        "- Briefly summarize which response stood out in the peer reviews and which flaws were caught.\n"
        "- Combine the strongest insights from all members and peer corrections into a single, definitive Council Verdict."
    )

    chairman_map = await ask_participants_parallel(
        participants=[judge_spec],
        prompts_by_seat={judge_spec.seat_id: chairman_prompt},
        stage_id="kp_stage3",
        stage_title=s3_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="kp_stage3",
            stage_title=s3_title,
            stage_type="judge",
            responses={k: asdict(v) for k, v in chairman_map.items()},
        )
    )

    return CouncilResult(
        question=question,
        algorithm="karpathy",
        judge_provider=judge_spec.name,
        active_providers=[s.name for s in seats],
        stages=stages,
        final_decision=chairman_map[judge_spec.seat_id].content,
        total_duration_sec=round(time.monotonic() - start_ts, 2),
    )


async def run_mixture_of_agents(
    question: str,
    seats: list[ParticipantSpec],
    judge_spec: ParticipantSpec,
    on_event: EventCallback = None,
) -> CouncilResult:
    """Together AI style Mixture-of-Agents (MoA): Layer 1 Proposers -> Layer 2 Aggregator."""
    start_ts = time.monotonic()
    stages: list[StageRecord] = []
    seat_by_id = {s.seat_id: s for s in seats}

    stage_1_title = "Layer 1: Parallel Proposers"
    await _emit(on_event, {"type": "stage_start", "stage_id": "moa_proposers", "stage_title": stage_1_title})

    proposer_prompts = {
        s.seat_id: (
            f"Question / Task:\n{question}\n\n"
            "Generate a high-quality, detailed solution reflecting your specialized role perspective."
        )
        for s in seats
    }
    prop_responses = await ask_participants_parallel(
        participants=seats,
        prompts_by_seat=proposer_prompts,
        stage_id="moa_proposers",
        stage_title=stage_1_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="moa_proposers",
            stage_title=stage_1_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in prop_responses.items()},
        )
    )

    agg_title = f"Layer 2: Master Aggregator ({judge_spec.name})"
    await _emit(on_event, {"type": "stage_start", "stage_id": "moa_aggregator", "stage_title": agg_title})

    candidates_text = "\n\n".join(
        f"=== Reference Proposal ({seat_by_id[sid].name}) ===\n{resp.content}"
        for sid, resp in prop_responses.items()
        if resp.ok
    )
    agg_prompt = (
        f"User Question:\n{question}\n\n"
        "Below are reference proposals from different expert council members:\n\n"
        f"{candidates_text}\n\n"
        "YOUR TASK (Mixture-of-Agents Aggregator):\n"
        "Carefully analyze these proposals. Fuse the most accurate, deepest, and best-articulated insights from each "
        "while filtering out weak or flawed parts. Produce a single cohesive, superior final response."
    )

    agg_map = await ask_participants_parallel(
        participants=[judge_spec],
        prompts_by_seat={judge_spec.seat_id: agg_prompt},
        stage_id="moa_aggregator",
        stage_title=agg_title,
        on_event=on_event,
    )
    agg_resp = agg_map[judge_spec.seat_id]
    stages.append(
        StageRecord(
            stage_id="moa_aggregator",
            stage_title=agg_title,
            stage_type="judge",
            responses={judge_spec.seat_id: asdict(agg_resp)},
        )
    )

    return CouncilResult(
        question=question,
        algorithm="moa",
        judge_provider=judge_spec.name,
        active_providers=[s.name for s in seats],
        stages=stages,
        final_decision=agg_resp.content,
        total_duration_sec=round(time.monotonic() - start_ts, 2),
    )


async def run_blind_peer_review(
    question: str,
    seats: list[ParticipantSpec],
    judge_spec: ParticipantSpec,
    on_event: EventCallback = None,
) -> CouncilResult:
    """Blind Peer-Review & Borda Leaderboard."""
    start_ts = time.monotonic()
    stages: list[StageRecord] = []
    seat_by_id = {s.seat_id: s for s in seats}

    stage_1_title = "Stage 1: Candidate Generation"
    await _emit(on_event, {"type": "stage_start", "stage_id": "blind_candidates", "stage_title": stage_1_title})

    cand_prompts = {s.seat_id: question for s in seats}
    cand_responses = await ask_participants_parallel(
        participants=seats,
        prompts_by_seat=cand_prompts,
        stage_id="blind_candidates",
        stage_title=stage_1_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="blind_candidates",
            stage_title=stage_1_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in cand_responses.items()},
        )
    )

    valid_sids = [sid for sid, r in cand_responses.items() if r.ok]
    shuffled_sids = valid_sids.copy()
    random.shuffle(shuffled_sids)
    labels = [f"Candidate_{chr(65 + i)}" for i in range(len(shuffled_sids))]
    label_to_sid = dict(zip(labels, shuffled_sids))
    sid_to_label = dict(zip(shuffled_sids, labels))

    anon_block = "\n\n".join(
        f"=== {lbl} ===\n{cand_responses[sid].content}" for lbl, sid in label_to_sid.items()
    )

    stage_2_title = "Stage 2: Blind Peer Scoring (1–10 JSON)"
    await _emit(
        on_event,
        {
            "type": "stage_start",
            "stage_id": "blind_voting",
            "stage_title": stage_2_title,
            "mapping": {lbl: seat_by_id[sid].name for lbl, sid in label_to_sid.items()},
        },
    )

    example_scores = {lbl: {"score": 8, "pros": "...", "cons": "..."} for lbl in labels}
    vote_prompt_text = (
        f"Original Question:\n{question}\n\n"
        "Below are anonymized candidate responses:\n\n"
        f"{anon_block}\n\n"
        "YOUR TASK (Blind Peer Evaluation):\n"
        "Score each candidate from 1 to 10 on Accuracy, Depth, and Practicality.\n"
        "You MUST start your response with the following JSON block (`json` code fence) followed by a brief critique:\n"
        "```json\n"
        + json.dumps({"scores": example_scores, "winner": labels[0] if labels else "Candidate_A"}, ensure_ascii=False, indent=2)
        + "\n```"
    )

    vote_prompts = {s.seat_id: vote_prompt_text for s in seats}
    vote_responses = await ask_participants_parallel(
        participants=seats,
        prompts_by_seat=vote_prompts,
        stage_id="blind_voting",
        stage_title=stage_2_title,
        on_event=on_event,
    )

    totals: dict[str, dict] = {
        sid: {
            "provider_id": sid,
            "provider_name": seat_by_id[sid].name,
            "anonymous_label": sid_to_label[sid],
            "total_score": 0.0,
            "vote_count": 0,
            "first_place_votes": 0,
            "reviews": [],
        }
        for sid in valid_sids
    }

    for voter_id, vresp in vote_responses.items():
        if not vresp.ok:
            continue
        parsed = _extract_json_block(vresp.content)
        if parsed and isinstance(parsed.get("scores"), dict):
            scores_map = parsed["scores"]
            for lbl, target_sid in label_to_sid.items():
                entry = scores_map.get(lbl)
                if isinstance(entry, dict) and isinstance(entry.get("score"), (int, float)):
                    sc = float(entry["score"])
                    totals[target_sid]["total_score"] += sc
                    totals[target_sid]["vote_count"] += 1
                    totals[target_sid]["reviews"].append(
                        {
                            "voter": seat_by_id[voter_id].name,
                            "score": sc,
                            "pros": entry.get("pros", ""),
                            "cons": entry.get("cons", ""),
                        }
                    )
                elif isinstance(entry, (int, float)):
                    sc = float(entry)
                    totals[target_sid]["total_score"] += sc
                    totals[target_sid]["vote_count"] += 1
            winner_lbl = parsed.get("winner")
            if winner_lbl in label_to_sid:
                totals[label_to_sid[winner_lbl]]["first_place_votes"] += 1

    for sid, info in totals.items():
        cnt = info["vote_count"]
        info["avg_score"] = round(info["total_score"] / cnt, 2) if cnt > 0 else 0.0

    ranking = sorted(
        totals.values(),
        key=lambda x: (x["avg_score"], x["first_place_votes"], x["total_score"]),
        reverse=True,
    )

    scoreboard = {
        "mapping": {lbl: seat_by_id[sid].name for lbl, sid in label_to_sid.items()},
        "ranking": ranking,
        "winner": ranking[0] if ranking else None,
    }

    stages.append(
        StageRecord(
            stage_id="blind_voting",
            stage_title=stage_2_title,
            stage_type="voting",
            responses={k: asdict(v) for k, v in vote_responses.items()},
            metadata=scoreboard,
        )
    )

    await _emit(on_event, {"type": "scoreboard", "scoreboard": scoreboard})

    if ranking:
        win = ranking[0]
        win_sid = win["provider_id"]
        summary_lines = [
            f"## 🏆 Blind Vote Winner: **{win['provider_name']}** (`{win['anonymous_label']}`) — Avg Score: **{win['avg_score']} / 10**\n",
            "### Leaderboard",
        ]
        for idx, item in enumerate(ranking, start=1):
            summary_lines.append(
                f"{idx}. **{item['provider_name']}** (`{item['anonymous_label']}`): "
                f"**{item['avg_score']}/10** (Total: {item['total_score']}, 1st Votes: {item['first_place_votes']})"
            )
        summary_lines.append(
            f"\n---\n\n### Top-Rated Response ({win['provider_name']})\n\n{cand_responses[win_sid].content}"
        )
        final_text = "\n".join(summary_lines)
    else:
        final_text = "Could not compute voting results."

    return CouncilResult(
        question=question,
        algorithm="blind_vote",
        judge_provider=judge_spec.name,
        active_providers=[s.name for s in seats],
        stages=stages,
        final_decision=final_text,
        total_duration_sec=round(time.monotonic() - start_ts, 2),
        scoreboard=scoreboard,
    )


async def run_red_team(
    question: str,
    seats: list[ParticipantSpec],
    judge_spec: ParticipantSpec,
    on_event: EventCallback = None,
) -> CouncilResult:
    """Devil's Advocate / Red-Team."""
    start_ts = time.monotonic()
    stages: list[StageRecord] = []
    seat_by_id = {s.seat_id: s for s in seats}

    proposer_spec = seats[0]
    critic_specs = seats[1:] if len(seats) > 1 else [seats[0]]

    s1_title = f"Stage 1: Thesis Proposal ({proposer_spec.name})"
    await _emit(on_event, {"type": "stage_start", "stage_id": "rt_proposal", "stage_title": s1_title})
    prop_map = await ask_participants_parallel(
        participants=[proposer_spec],
        prompts_by_seat={
            proposer_spec.seat_id: (
                f"Question / Problem:\n{question}\n\n"
                "Propose a comprehensive architectural solution or strategy (THESIS) for this problem."
            )
        },
        stage_id="rt_proposal",
        stage_title=s1_title,
        on_event=on_event,
    )
    proposal_text = prop_map[proposer_spec.seat_id].content
    stages.append(
        StageRecord(
            stage_id="rt_proposal",
            stage_title=s1_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in prop_map.items()},
        )
    )

    s2_title = "Stage 2: Devil's Advocate & Stress Test (Antithesis)"
    await _emit(on_event, {"type": "stage_start", "stage_id": "rt_critique", "stage_title": s2_title})
    critique_prompts: dict[str, str] = {}
    for idx, cspec in enumerate(critic_specs):
        if idx == 0:
            critique_prompts[cspec.seat_id] = (
                f"Question:\n{question}\n\n"
                f"Proposed Thesis ({proposer_spec.name}):\n{proposal_text}\n\n"
                "YOUR ROLE: Devil's Advocate (Red-Team). Do NOT praise this proposal! Ruthlessly uncover hidden assumptions, "
                "logical flaws, security/scaling bottlenecks, failure modes, and worst-case edge cases."
            )
        else:
            critique_prompts[cspec.seat_id] = (
                f"Question:\n{question}\n\n"
                f"Proposed Thesis ({proposer_spec.name}):\n{proposal_text}\n\n"
                "YOUR ROLE: Pragmatic Engineer & Cost/Complexity Auditor. "
                "Identify any over-engineering, operational pitfalls, and simpler/leaner alternatives."
            )

    crit_map = await ask_participants_parallel(
        participants=critic_specs,
        prompts_by_seat=critique_prompts,
        stage_id="rt_critique",
        stage_title=s2_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="rt_critique",
            stage_title=s2_title,
            stage_type="parallel",
            responses={k: asdict(v) for k, v in crit_map.items()},
        )
    )

    s3_title = f"Stage 3: Dialectical Synthesis ({judge_spec.name})"
    await _emit(on_event, {"type": "stage_start", "stage_id": "rt_verdict", "stage_title": s3_title})

    critiques_combined = "\n\n".join(
        f"=== {seat_by_id[cid].name} (Critique / Stress Test) ===\n{cresp.content}"
        for cid, cresp in crit_map.items()
        if cresp.ok
    )
    verdict_prompt = (
        f"Question:\n{question}\n\n"
        f"=== INITIAL THESIS ({proposer_spec.name}) ===\n{proposal_text}\n\n"
        f"{critiques_combined}\n\n"
        "YOUR TASK (Supreme Judge — Dialectical Synthesis):\n"
        "1. Which Red-Team and Stress-Test critiques are genuinely critical and valid?\n"
        "2. Resolve those vulnerabilities to produce a battle-tested, production-ready **Final Verdict**."
    )

    verdict_map = await ask_participants_parallel(
        participants=[judge_spec],
        prompts_by_seat={judge_spec.seat_id: verdict_prompt},
        stage_id="rt_verdict",
        stage_title=s3_title,
        on_event=on_event,
    )
    stages.append(
        StageRecord(
            stage_id="rt_verdict",
            stage_title=s3_title,
            stage_type="judge",
            responses={k: asdict(v) for k, v in verdict_map.items()},
        )
    )

    return CouncilResult(
        question=question,
        algorithm="red_team",
        judge_provider=judge_spec.name,
        active_providers=[s.name for s in seats],
        stages=stages,
        final_decision=verdict_map[judge_spec.seat_id].content,
        total_duration_sec=round(time.monotonic() - start_ts, 2),
    )


async def run_council(
    question: str,
    algorithm: str = "debate",
    active_providers: Optional[list[str]] = None,
    participants: Optional[list[dict | ParticipantSpec]] = None,
    judge_provider: str = "claude",
    rounds: int = 2,
    personas: Optional[dict[str, str]] = None,
    models: Optional[dict[str, str]] = None,
    efforts: Optional[dict[str, str]] = None,
    on_event: EventCallback = None,
) -> CouncilResult:
    # May probe installed CLIs (blocking subprocesses), so run it off the event loop.
    seats = await asyncio.to_thread(
        normalize_participants,
        active_providers=active_providers,
        participants=participants,
        personas=personas,
        models=models,
        efforts=efforts,
    )
    judge_spec = _resolve_judge_spec(judge_provider, seats, models=models, efforts=efforts)

    if algorithm == "karpathy":
        return await run_karpathy_council(
            question=question,
            seats=seats,
            judge_spec=judge_spec,
            on_event=on_event,
        )
    if algorithm == "moa":
        return await run_mixture_of_agents(
            question=question,
            seats=seats,
            judge_spec=judge_spec,
            on_event=on_event,
        )
    if algorithm == "blind_vote":
        return await run_blind_peer_review(
            question=question,
            seats=seats,
            judge_spec=judge_spec,
            on_event=on_event,
        )
    if algorithm == "red_team":
        return await run_red_team(
            question=question,
            seats=seats,
            judge_spec=judge_spec,
            on_event=on_event,
        )

    return await run_multi_agent_debate(
        question=question,
        seats=seats,
        judge_spec=judge_spec,
        rounds=max(1, min(rounds, 4)),
        on_event=on_event,
    )
