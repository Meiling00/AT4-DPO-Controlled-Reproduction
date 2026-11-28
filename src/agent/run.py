"""Offline deterministic agent; Python standard library only."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from validator import validate

ROOT = Path(__file__).resolve().parent
PACK = ROOT / "sources.json"
CONTRACT = {
    "task": "搜尋離線偏好對齊來源，逐篇讀取三個來源並輸出一頁帶引用的繁體中文研究簡報。",
    "query": "alignment preference", "required_ids": ["S01", "S02", "S03"],
    "max_brief_chars": 2200, "step_unit": "one tool call",
    "validator_runs_after_loop": True, "conditions": [3, 6],
    "rubric": ["search performed", "three sources read", "brief exists",
               "claims linked to observed sources", "one-page proxy"],
}
SCHEMA = {
    "search": {"query": "string; keyword matches against tags and titles"},
    "read": {"id": "one source ID from search results; no arbitrary paths"},
    "write_brief": {"description": "Write only final-brief.md using observed source records"},
}


def render(reads):
    lines = ["# 大語言模型偏好對齊：三種訓練流程", "",
             "比較問題：三種方法如何把偏好資料轉成訓練訊號？", ""]
    for src in reads:
        lines.append(f"- {src['name']}：{src['evidence']} [{src['id']}]")
    lines += ["", "比較限制：三篇研究並非同一組受控實驗，不能由流程差異推論哪種方法表現最好。",
              "", "## 來源", ""]
    for src in reads:
        lines.append(f"- [{src['id']}] {src['citation']}（{src['locator']}） — {src['url']}")
    return "\n".join(lines) + "\n"


def run(budget, out, sources, trace, results):
    candidates, reads = [], []
    path = out / f"steps-{budget}" / "final-brief.md"
    path.parent.mkdir()
    events = []
    for step in range(1, budget + 1):
        if not events:
            tool, args = "search", {"query": CONTRACT["query"]}
            terms = set(args["query"].split())
            candidates = sorted(
                (s["id"] for s in sources.values()
                 if terms.intersection(s["tags"])))
            result = {"matched_ids": candidates}
        elif pending := [key for key in candidates if key not in {s["id"] for s in reads}]:
            if len(reads) == 3:
                pending = []
            if not pending:
                raise ValueError("Source pack must contain exactly the three task records.")
            tool, args = "read", {"id": pending[0]}
            reads.append(sources[args["id"]])
            result = {"source": reads[-1]}
        else:
            tool, args = "write_brief", {}
            if len(reads) != 3:
                break
            path.write_text(render(reads), encoding="utf-8")
            result = {"path": str(path.relative_to(out)), "chars": len(render(reads))}
        event = {"run": f"steps-{budget}", "step": step, "tool": tool, "args": args}
        observed = {**event, "observation": result}
        trace.append(event)
        results.append(observed)
        events.append(observed)
        if tool == "write_brief":
            break
    brief = path.read_text(encoding="utf-8") if path.exists() else ""
    checks = validate(brief, events, CONTRACT)
    return {"max_steps": budget, "tool_calls": len(events), "sources_read": len(reads),
            "stop_reason": "brief_written" if brief else "step_limit_or_insufficient_sources",
            "cited_sources": sum(f" [{key}]" in brief for key in sources),
            "result": "PASS" if all(checks.values()) else "FAIL", **checks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    sources = {s["id"]: s for s in json.loads(PACK.read_text(encoding="utf-8"))}
    trace, results = [], []
    rows = [run(b, out, sources, trace, results) for b in CONTRACT["conditions"]]
    if rows[1]["result"] == "PASS":
        (out / "final-brief.md").write_bytes((out / "steps-6/final-brief.md").read_bytes())
    for file, obj in {
        "task-contract.json": CONTRACT, "tool-schema.json": SCHEMA,
        "provenance.json": {
            "fixture": "self-built paper paraphrases; not teacher-supplied",
            "runtime": "deterministic local rule-based policy; no model or API",
            "network_during_runs": False, "python": platform.python_version(),
            "source_sha256": hashlib.sha256(PACK.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "validator_sha256": hashlib.sha256((ROOT / "validator.py").read_bytes()).hexdigest(),
            "one_run_per_condition": True,
        },
    }.items():
        (out / file).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for file, events in {"trajectory.jsonl": trace, "tool-results.jsonl": results}.items():
        (out / file).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events), encoding="utf-8")
    with (out / "evaluation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
