"""Score trajectories: hardcoded demo, a custom JSON file, or a raw LangGraph result dict."""
import argparse
import json
from groq import Groq
from trajectory import Trajectory
from judge import score

client = Groq()  # reads GROQ_API_KEY from env


def hardcoded_trajectory() -> Trajectory:
    """Demo data — use this to sanity-check the judge works before wiring a real agent."""
    t = Trajectory(task="Find open PRs older than 7 days and summarize them")
    t.add_step(
        thought="Need to list PRs first",
        tool_name="github_list_prs",
        tool_input={"state": "open"},
        observation="3 PRs found: #12, #14, #19",
    )
    t.add_step(
        thought="Filter by age, then summarize",
        tool_name="github_get_pr",
        tool_input={"pr_number": 12},
        observation="PR #12: opened 9 days ago, 'Fix auth bug'",
    )
    t.finish(final_output="PR #12 (Fix auth bug, 9 days old) needs review.")
    return t


def trajectory_from_json(path: str) -> Trajectory:
    """
    Load a custom trajectory from a JSON file with this shape:
    {
      "task": "...",
      "expected_output": "..." (optional, enables deterministic scoring),
      "steps": [
        {"thought": "...", "tool_name": "...", "tool_input": {...}, "observation": "..."},
        ...
      ],
      "final_output": "..."
    }
    """
    with open(path) as f:
        data = json.load(f)

    t = Trajectory(task=data["task"], expected_output=data.get("expected_output"))
    for s in data.get("steps", []):
        t.add_step(
            thought=s.get("thought"),
            tool_name=s.get("tool_name"),
            tool_input=s.get("tool_input"),
            observation=s.get("observation"),
        )
    t.finish(final_output=data["final_output"])
    return t


def run(trajectory: Trajectory):
    result = score(trajectory, client)
    print(json.dumps(result, indent=2))
    with open("eval_results.jsonl", "a") as f:
        f.write(json.dumps({"trajectory_id": trajectory.trajectory_id, **result}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", "-i",
        help="Path to a custom trajectory JSON file. Omit to use hardcoded demo data.",
    )
    args = parser.parse_args()

    if args.input:
        run(trajectory_from_json(args.input))
    else:
        print("[using hardcoded demo trajectory — pass --input file.json for real data]")
        run(hardcoded_trajectory())
