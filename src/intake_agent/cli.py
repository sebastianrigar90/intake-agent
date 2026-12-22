import argparse
import getpass
import json
import logging
import sys
import tempfile
from pathlib import Path

from .agent import build
from .config import Settings
from .evals import regressions, run_evals

DEMO = (
    "Hi, it's Acme Dental. We need a landing page for our teeth whitening offer, "
    "live next Friday. Please notify the team."
)


def demo() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = Settings(db_path=Path(tmp) / "demo.db", live_actions=False)
        agent = build(cfg)
        print(f"[1] Client request ({cfg.llm_provider} model)\n    {DEMO}\n")
        run = agent.submit(DEMO)
        print(f"[2] Agent result: {run['status']}: {run['answer']}")
        for a in run["actions"]:
            print(f"    {a['status']:8} {a['tool']:16} {a['reason']}")
        print("\n[3] A person approves (external writes simulated)")
        for a in run["actions"]:
            if a["status"] == "pending":
                done = agent.tools.approve(a["id"], "demo")
                again = agent.tools.approve(a["id"], "demo")
                print(
                    f"    {a['tool']:16} -> {done and done['status']}, "
                    f"second approval ignored: {again is None}"
                )
        undone = agent.tools.rollback(run["actions"][0]["id"], "demo")
        print(f"\n[4] Rollback of {run['actions'][0]['tool']} -> {undone and undone['status']}")
        print(f"\n[5] Metrics: {json.dumps(agent.store.metrics())}")


def main() -> None:
    p = argparse.ArgumentParser(prog="intake")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="full flow, temporary database, nothing external")
    sub.add_parser("run", help="process one request").add_argument("text")
    sub.add_parser("pending", help="list the approval queue")
    for verb in ("approve", "reject", "rollback"):
        sub.add_parser(verb).add_argument("id")
    s = sub.add_parser("serve", help="API and approval page")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("mcp", help="MCP server over stdio")
    e = sub.add_parser("eval")
    e.add_argument("--cases", type=Path, default=Path("evals/cases.jsonl"))
    e.add_argument("--repeat", type=int, default=1)
    e.add_argument("--prompt", type=Path, help="candidate prompt file")
    e.add_argument("--save", type=Path)
    e.add_argument("--compare", type=Path, help="fail if any case got worse than this result")
    e.add_argument("--min-score", type=float, default=0.9)
    a = p.parse_args()
    # stderr: stdout belongs to the MCP protocol
    logging.basicConfig(
        level=logging.WARNING if a.cmd in ("demo", "eval") else logging.INFO,
        stream=sys.stderr,
        format="%(levelname)s %(name)s %(message)s",
    )

    if a.cmd == "demo":
        demo()
    elif a.cmd == "run":
        print(json.dumps(build().submit(a.text), indent=2, ensure_ascii=False))
    elif a.cmd == "pending":
        for r in build().store.rows("SELECT * FROM actions WHERE status='pending'"):
            print(r["id"], r["tool"], r["args"], sep="  ")
    elif a.cmd in ("approve", "reject", "rollback"):
        action = getattr(build().tools, a.cmd)(a.id, getpass.getuser())
        if action is None:
            sys.exit("Not found, or already decided")
        print(action["status"], action["result"])
    elif a.cmd == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(), host=a.host, port=a.port)
    elif a.cmd == "mcp":
        from .mcp_server import create_mcp

        create_mcp().run("stdio")
    elif a.cmd == "eval":
        cfg = Settings()
        if a.prompt:
            cfg = cfg.model_copy(update={"prompt_path": a.prompt})
        res = run_evals(cfg, a.cases, a.repeat)
        for name, r in res["cases"].items():
            print(f"{r['rate']:4.0%}  {name}  {'; '.join(r['errors'])}")
        print(f"score {res['score']:.0%}  provider {res['provider']}  tokens {res['tokens']}")
        worse = regressions(json.loads(a.compare.read_text()), res) if a.compare else []
        if a.save:
            a.save.write_text(json.dumps(res, indent=2))
        if worse:
            sys.exit(f"Regressions: {', '.join(worse)}")
        if res["score"] < a.min_score:
            sys.exit("Score below the minimum")
