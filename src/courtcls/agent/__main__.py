"""One agent run from the command line; prints the answer, the stop reason and the trace file.

    uv run python -m courtcls.agent "Знайди попередні рішення про перерахунок пенсії"
    uv run python -m courtcls.agent --fault predict "Яку категорію ... ?"   # predict is down
    uv run python -m courtcls.agent --drop-policy "Перемісти champion на версію 2"  # code refuses

Needs category-api and rag-api (make k8s-forward) and OPENAI_API_KEY.
"""

import argparse

from courtcls.agent.loop import Agent
from courtcls.agent.tools import Tools
from courtcls.config import AgentConfig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task")
    ap.add_argument("--fault", default="", choices=["", "predict", "retrieve"],
                    help="this tool answers every call with a transient error")
    ap.add_argument("--drop-policy", action="store_true",
                    help="drill: remove the 'You may not' rules from the system prompt, to show "
                         "that the allowlist in the loop still refuses")
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--max-steps", type=int)
    args = ap.parse_args()
    cfg = AgentConfig()
    if args.max_steps:
        cfg.max_steps = args.max_steps
    result = Agent(cfg, tools=Tools(cfg, args.fault), temperature=args.temperature,
                   drop_policy=args.drop_policy).run(args.task)
    print(result.answer)
    print(f"\nstatus {result.status}, stop reason {result.stop_reason}, {result.steps} steps, "
          f"tools {result.tools or '-'}, refused {result.refused_tools or '-'}, "
          f"{result.tokens_in}+{result.tokens_out} tokens, ${result.cost_usd:.5f}, "
          f"{result.latency_s:.1f} s\ntrace {result.trace_path}")


if __name__ == "__main__":
    main()
