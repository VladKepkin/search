"""Gemini baseline: calls generateContent with Google Search grounding for the same golden fields.

Needs GEMINI_API_KEY (or GOOGLE_API_KEY) and network.
Writes eval/baselines/out/gemini.jsonl as {id, fields:{path:value}, raw}. Compare with:
    python eval/run_eval.py --golden eval/golden_v1.jsonl --baseline eval/baselines/out/gemini.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pte.ontology import specs_for  # noqa: E402
from pte.query import understand  # noqa: E402

API_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _extract_json(text: str) -> dict:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"_unparsed": text}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {"_unparsed": text}
            except json.JSONDecodeError:
                pass
        return {"_unparsed": text}


def ask(name: str, category: str, key: str, model: str = "gemini-2.5-flash") -> dict:
    specs = specs_for(category)
    fields = {f"{s.section}.{s.key}": (f"number in {s.unit}" if s.unit else s.kind) for s in specs}
    fields.update({"identity.mpn": "string", "identity.gtins": "array of strings"})
    prompt = (
        f"Product: {name}\n"
        "Use Google Search to verify official specs.\n"
        "Return ONLY a JSON object with exactly these keys (use null when unknown). "
        "Numbers only, in the stated unit, no extra text or markdown.\n"
        f"{json.dumps(fields, ensure_ascii=False)}"
    )
    url = API_TMPL.format(model=model)
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
        "generationConfig": {"temperature": 0},
    }
    r = httpx.post(
        url,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=payload,
        timeout=120,
        trust_env=True,
    )
    r.raise_for_status()
    data = r.json()
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    content = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return _extract_json(content)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(ROOT / "eval/golden_v1.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "eval/baselines/out/gemini.jsonl"))
    ap.add_argument("--model", default="gemini-2.5-flash")
    args = ap.parse_args()

    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        print("GEMINI_API_KEY / GOOGLE_API_KEY not set; nothing done", file=sys.stderr)
        return 2

    golden_path = Path(args.golden)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for line in golden_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            cat = (it.get("hints") or {}).get("category") or understand(it["name"]).category
            ans = ask(it["name"], cat, key, model=args.model)
            rec = {
                "id": it["id"],
                "fields": {k: v for k, v in ans.items() if not k.startswith("_")},
                "raw": ans,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(it["id"], "done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
