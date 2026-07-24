"""Trajectory capture for agent runs. Import and wrap your LangGraph agent calls."""
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class Step:
    step_num: int
    thought: Optional[str] = None
    tool_name: Optional[str] = None
    tool_input: Optional[dict] = None
    observation: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class Trajectory:
    task: str
    trajectory_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    steps: list = field(default_factory=list)
    final_output: Optional[str] = None
    expected_output: Optional[str] = None  # optional, for deterministic checks
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None

    def add_step(self, thought=None, tool_name=None, tool_input=None, observation=None):
        self.steps.append(Step(
            step_num=len(self.steps) + 1,
            thought=thought,
            tool_name=tool_name,
            tool_input=tool_input,
            observation=observation,
        ))

    def finish(self, final_output: str):
        self.final_output = final_output
        self.end_time = time.time()

    def to_transcript(self) -> str:
        """Human/LLM-readable transcript for judge prompt."""
        lines = [f"Task: {self.task}\n"]
        for s in self.steps:
            lines.append(f"Step {s.step_num}:")
            if s.thought:
                lines.append(f"  Thought: {s.thought}")
            if s.tool_name:
                lines.append(f"  Action: {s.tool_name}({json.dumps(s.tool_input)})")
            if s.observation:
                lines.append(f"  Observation: {s.observation}")
        lines.append(f"\nFinal output: {self.final_output}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def save(self, path: str):
        with open(path, "a") as f:
            f.write(json.dumps(self.to_dict()) + "\n")
