"""Validate artifact and evidence trace, independent of the step limit."""
import re


def validate(brief, events, contract):
    required = set(contract["required_ids"])
    matches = set()
    reads = {}
    for event in events:
        if event["tool"] == "search":
            matches.update(event["observation"]["matched_ids"])
        if event["tool"] == "read":
            source = event["observation"]["source"]
            if source["id"] in matches and source["id"] == event["args"]["id"]:
                reads[source["id"]] = source
    claims, _, bibliography = brief.partition("## 來源")
    claim_lines = [line for line in claims.splitlines() if line.startswith("- ")]
    expected = {f"- {s['name']}：{s['evidence']} [{sid}]" for sid, s in reads.items()}
    cited = set(re.findall(r"\[(S\d+)\]", claims))
    return {
        "search_performed": bool(required <= matches),
        "three_sources_read": set(reads) == required,
        "brief_exists": bool(brief and any(e["tool"] == "write_brief" for e in events)),
        "claims_backed": (
            cited == required and set(claim_lines) == expected and len(claim_lines) == 3
            and all(any(line.startswith(f"- [{sid}] ") and s["url"] in line
                        for line in bibliography.splitlines()) for sid, s in reads.items())
        ),
        "one_page_proxy": 0 < len(brief) <= contract["max_brief_chars"],
    }
