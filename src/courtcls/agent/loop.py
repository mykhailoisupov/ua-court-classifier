"""The agent loop: plan with the LLM, call one tool, repeat, within a step budget.

    uv run python -m courtcls.agent "Яку категорію запропонувати для позову ...?"
    uv run python -m courtcls.agent --fault predict "..."   # the endpoint-down drill

One step:
  1. the LLM sees the task and every earlier tool result and must call exactly one tool;
  2. the loop checks the call: not in the allowlist -> refused; the same call with the same
     arguments that already succeeded -> not run again (the result is already in the history);
  3. an allowed call runs and its result goes back into the history;
  4. stop when the tool was finish (the model's own stop: answered, cannot_answer or refused) or
     when the step budget is spent (stop reason budget_exhausted, stated in the answer). An LLM
     API failure also stops the run (llm_error).

Every event goes to the trace (courtcls.agent.trace): one JSON-lines file per run with each LLM
call (tokens, cost, latency) and each tool call (input, output, status, latency) in order.
"""

import json
import os
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from courtcls.agent.tools import Tools
from courtcls.agent.trace import Trace
from courtcls.config import AgentConfig
from courtcls.llm.client import LLM, file_sha256


@dataclass
class Result:
    run_id: str
    task: str
    status: str                 # answered | cannot_answer | refused | stopped
    stop_reason: str            # answered | cannot_answer | refused | budget_exhausted | llm_error
    answer: str
    category_code: str = ""
    cited_doc_ids: list[str] = field(default_factory=list)
    steps: int = 0
    tools: list[str] = field(default_factory=list)      # executed tool calls in order (no finish)
    refused_tools: list[str] = field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    trace_path: str = ""


def git_commit() -> str:
    if os.environ.get("GIT_COMMIT"):
        return os.environ["GIT_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


FINISH_STATUSES = ("answered", "cannot_answer", "refused")

class Agent:
    def __init__(self, cfg: AgentConfig | None = None, llm=None, tools: Tools | None = None,
                 temperature: float | None = None, drop_policy: bool = False):
        self.cfg = cfg or AgentConfig()
        self.llm = llm or LLM(self.cfg.llm)
        self.tools = tools or Tools(self.cfg)
        self.temperature = self.cfg.llm.temperature if temperature is None else temperature
        self.system = Path(self.cfg.system_prompt).read_text()
        self.drop_policy = drop_policy
        if drop_policy:     # the drill: a model that ignores its instructions; the code must hold
            head, _, rest = self.system.partition("You may not")
            self.system = head + "How to work:" + rest.partition("How to work:")[2]
        self.prompt_sha = file_sha256(self.cfg.system_prompt)

    def run(self, task: str, task_id: str = "", trace_dir: str | None = None) -> Result:
        cfg = self.cfg
        run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:6]}"
        trace = Trace(Path(trace_dir or os.environ.get("AGENT_TRACE_DIR", cfg.trace_dir)), run_id)
        trace.write("run_start", task_id=task_id, task=task, model=cfg.llm.model,
                    temperature=self.temperature, max_steps=cfg.max_steps,
                    allowlist=list(cfg.allowlist), prompt_sha256=self.prompt_sha,
                    fault=self.tools.fault or None, drop_policy=self.drop_policy,
                    git_commit=git_commit())
        result = Result(run_id, task, "stopped", "budget_exhausted", "")
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": task}]
        done = {}                   # (tool, arguments) -> step of the call that succeeded
        last_error = ""
        start = time.perf_counter()
        for step in range(1, cfg.max_steps + 1):
            message, call = self.llm.complete(messages, cfg.max_tokens, self.tools.schemas(),
                                              self.temperature)
            cost = 0.0 if call.error else self.llm.cost(call)
            result.steps, result.cost_usd = step, result.cost_usd + cost
            result.tokens_in += call.tokens_in
            result.tokens_out += call.tokens_out
            tool_calls = (message.tool_calls or []) if message is not None else []
            trace.write("llm_call", step=step, tokens_in=call.tokens_in,
                        tokens_cached=call.tokens_cached, tokens_out=call.tokens_out,
                        cost_usd=round(cost, 8), latency_s=round(call.latency_s, 3),
                        text=call.text, error=call.error or None,
                        tool_calls=[{"name": t.function.name, "arguments": t.function.arguments}
                                    for t in tool_calls])
            if call.error or not tool_calls:
                result.stop_reason = "llm_error"
                result.answer = (f"Stopped: the LLM call failed ({call.error[:200]})" if call.error
                                 else f"Stopped: the model answered without a tool: {call.text}")
                break
            tc = tool_calls[0]
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            bad_args = not isinstance(args, dict)       # cut-off or non-object arguments
            args = args if isinstance(args, dict) else {}
            messages.append({"role": "assistant", "content": call.text or None,
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": name,
                                                          "arguments": tc.function.arguments}}]})
            t0 = time.perf_counter()
            key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if name not in cfg.allowlist:                       # the boundary, enforced here
                status = "refused"
                output = {"error": f"refused: {name} is not in this agent's allowlist "
                                   f"{list(cfg.allowlist)}; it needs a person (design doc 5.5)",
                          "transient": False}
                result.refused_tools.append(name)
            elif bad_args:
                status = "error"
                output = {"error": f"the arguments of {name} are not a JSON object; call it again "
                                   "with valid arguments", "transient": False}
            elif name == "finish" and args.get("status") not in FINISH_STATUSES:
                status = "error"
                output = {"error": f"finish needs status one of {list(FINISH_STATUSES)}, "
                                   f"got {args.get('status')!r}", "transient": False}
            elif name == "finish":
                status, output = "ok", {"finished": True}
            elif key in done:                                   # a repeat that cannot help
                status = "duplicate"
                output = {"error": f"not run: the same {name} call already succeeded at step "
                                   f"{done[key]}; its result is above", "transient": False}
            else:
                output = self.tools.call(name, args, run_id)
                status = "error" if "error" in output else "ok"
                result.tools.append(name)
                if status == "ok":
                    done[key] = step
                else:
                    last_error = output["error"]
            trace.write("tool_call", step=step, tool=name, input=args, status=status,
                        output=output, latency_s=round(time.perf_counter() - t0, 3),
                        cost_usd=0.0)
            if name == "finish" and status == "ok":
                result.status = result.stop_reason = args["status"]
                result.answer = str(args.get("answer", ""))
                result.category_code = str(args.get("category_code") or "")
                result.cited_doc_ids = [str(d) for d in args.get("cited_doc_ids") or []]
                break
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(output, ensure_ascii=False)})
        else:
            result.answer = (f"Stopped: the step budget of {cfg.max_steps} was spent before the "
                             "task was answered." + (f" Last tool error: {last_error}"
                                                    if last_error else ""))
        result.latency_s = round(time.perf_counter() - start, 3)
        result.cost_usd = round(result.cost_usd, 8)
        result.trace_path = str(trace.path)
        trace.write("run_end", **{k: v for k, v in asdict(result).items()
                                  if k not in ("task", "trace_path", "run_id")})
        return result
