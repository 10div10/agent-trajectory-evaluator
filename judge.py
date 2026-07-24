"""Groq LLM-as-judge for agent trajectories. Free tier friendly."""
import json
import os
from groq import Groq
from trajectory import Trajectory

MODEL = "llama-3.3-70b-versatile"

JUDGE_SYSTEM_PROMPT = """You are a strict evaluator of AI agent trajectories. \
Score the agent's run on the rubric below using ONLY the transcript given. \
Do not reward verbosity. Do not assume success if the final output is vague.

Return ONLY valid JSON, no markdown, no preamble, matching this schema:
{
  "task_completion": {"score": <1-5>, "reason": "<one line>"},
  "tool_correctness": {"score": <1-5>, "reason": "<one line>"},
  "efficiency": {"score": <1-5>, "reason": "<one line>"},
  "overall": <1-5>
}

Rubric:
- task_completion: 5 = fully solved the task as stated, 1 = did not address it.
- tool_correctness: 5 = every tool call had the right tool + correct/necessary args, \
1 = wrong tools or hallucinated args.
- efficiency: 5 = minimal necessary steps, no redundant/looping calls, 1 = excessive \
or repeated calls for no reason.
- overall: your holistic judgment, not necessarily the average.
"""


def judge_trajectory(trajectory: Trajectory, client: Groq = None) -> dict:
    client = client or Groq(api_key=os.environ["GROQ_API_KEY"])

    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": trajectory.to_transcript()},
        ],
    )
    raw = resp.choices[0].message.content
    try:
        scores = json.loads(raw)
    except json.JSONDecodeError:
        scores = {"error": "unparseable_judge_output", "raw": raw}
    return scores


def deterministic_check(trajectory: Trajectory) -> dict | None:
    """Skip the judge when we already know the right answer (exact-match end state)."""
    if trajectory.expected_output is None:
        return None
    match = trajectory.final_output.strip().lower() == trajectory.expected_output.strip().lower()
    return {"task_completion": {"score": 5 if match else 1, "reason": "exact_match_check"}}


def score(trajectory: Trajectory, client: Groq = None) -> dict:
    det = deterministic_check(trajectory)
    if det:
        return {**det, "method": "deterministic"}
    result = judge_trajectory(trajectory, client)
    result["method"] = "llm_judge"
    return result
