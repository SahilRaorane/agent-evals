"""Ask the agent one question from the command line."""

import argparse

from examples.finance_agent.agent import VARIANTS, run_agent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--variant", choices=list(VARIANTS), default="baseline")
    args = parser.parse_args()

    out = run_agent(args.question, args.variant)
    print(out["answer"])
    print("---")
    print("variant:  ", out["variant"])
    print("retrieved:", [c["id"] for c in out["contexts"]])
    print("cited:    ", out["cited_ids"])
    print("supported:", out.get("supported", "n/a (no self-check)"))
    print("draft:    ", out.get("draft_answer", "-"))
    print(
        f"tokens:    {out['tokens_in']} in / {out['tokens_out']} out, {out['latency_s']}s"
    )


if __name__ == "__main__":
    main()
