"""CLI: python -m pte "Bosch GSR 12V-35 FC" [--offline --fixtures fixtures/demo/index.json] [--json out.json]"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .connectors import ConnectorRegistry, FixtureConnector, build_live_connectors
from .extract.llm import LLMExtractor
from .fetch import Fetcher
from .pipeline import Budget, Pipeline
from .policy import DomainPolicy
from .query import detect_brand
from .serialize import to_document


def build(args) -> tuple[ConnectorRegistry, Fetcher, DomainPolicy]:
    connectors, fallbacks, local = [], [], {}
    policy = DomainPolicy.from_file(args.policy) if args.policy else DomainPolicy.default()
    fx_tiers = {}
    if args.fixtures:
        fx = FixtureConnector(Path(args.fixtures))
        connectors.append(fx)
        local = fx.local_map()
        fx_tiers = fx.domain_tiers()
    if not args.offline:
        primary, fallbacks = build_live_connectors(
            mode=args.mode,
            brand=detect_brand(args.name),
            tier_a=args.tier_a or (),
            searxng_url=args.searxng_url,
        )
        connectors.extend(primary)
    policy = policy.with_overrides(
        tiers=fx_tiers,
        tier_a=args.tier_a or (),
        tier_b=args.tier_b or (),
    )
    reg = ConnectorRegistry(connectors, fallback_connectors=fallbacks)
    fetcher = Fetcher(
        Path(args.cache),
        offline=args.offline,
        local_map=local,
        http_backend=args.http_backend,
        js_fallback=args.js_fallback,
        pdf_engine=args.pdf_engine,
    )
    return reg, fetcher, policy


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "mcp":
        from .mcp_server import main as mcp_main
        return mcp_main(raw_argv[1:])
    ap = argparse.ArgumentParser(prog="pte")
    ap.add_argument("name")
    ap.add_argument("--mode", default="standard", choices=["fast", "standard", "deep"])
    ap.add_argument("--offline", action="store_true", help="no network; fixtures + cache only")
    ap.add_argument("--fixtures", help="path to fixture index.json")
    ap.add_argument("--cache", default=os.getenv("PTE_CACHE", ".pte_cache"))
    ap.add_argument("--policy", default=os.getenv("PTE_DOMAIN_POLICY"), help="path to domain policy JSON/TOML/YAML")
    ap.add_argument("--tier-a", nargs="*", help="domains treated as manufacturer/tier A")
    ap.add_argument("--tier-b", nargs="*")
    ap.add_argument("--category")
    ap.add_argument("--json", help="write full output JSON here")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--llm-provider", help="LLM backend provider (e.g. anthropic, openai, gemini, ollama, agy-acp, claude-cli, auto-sub, none)")
    ap.add_argument("--llm-model", help="LLM model override")
    ap.add_argument("--llm-timeout", type=float, help="LLM request timeout in seconds")
    ap.add_argument("--no-llm", action="store_true", help="disable LLM extraction")
    ap.add_argument("--searxng-url", default=os.getenv("SEARXNG_URL"), help="SearXNG instance base URL")
    ap.add_argument("--http-backend", choices=["httpx", "curl_cffi", "auto"], default="httpx", help="HTTP client backend")
    ap.add_argument("--js-fallback", action="store_true", help="enable Playwright JS rendering fallback for SPA pages")
    ap.add_argument("--pdf-engine", choices=["pdfplumber", "docling", "auto"], default="pdfplumber", help="PDF extraction engine")
    ap.add_argument("--judge", action="store_true", help="adjudicate unresolved field conflicts with LLM judge")
    args = ap.parse_args(raw_argv)
    budget = {
        "fast": Budget(max_rounds=1, max_pages=20, max_seconds=8, max_llm_calls=2),
        "standard": Budget(max_llm_calls=8),
        "deep": Budget(max_rounds=8, max_pages=200, max_seconds=300, max_llm_calls=25),
    }[args.mode]
    reg, fetcher, policy = build(args)
    llm = LLMExtractor(
        provider="none" if args.no_llm else args.llm_provider,
        model=args.llm_model,
        timeout=args.llm_timeout,
    )

    async def go():
        async with fetcher, llm:
            p = Pipeline(reg, fetcher, llm=llm, budget=budget, policy=policy, enable_judge=args.judge)
            return await p.run(args.name, hints={"category": args.category} if args.category else None, mode=args.mode)

    out = asyncio.run(go())
    doc = to_document(out)
    if args.json:
        Path(args.json).write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    print_summary(out)
    if args.trace:
        print("\n--- trace ---")
        print("\n".join(out.__dict__["_trace"]))
    return 0


def print_summary(out):
    idn = out.identity
    print(f"identity: {idn['canonical_name']} [{idn['status']} {idn['confidence']:.2f}] mpn={idn['mpn'].value} gtins={idn['gtins'].value}")
    for section in ("core", "attributes"):
        for k, f in getattr(out, section).items():
            v = f"{f.value}{' ' + f.unit if f.unit and f.value is not None else ''}"
            src = f" <- {len(f.sources)} src, {f.resolution.independent_votes if f.resolution else 0} indep" if f.sources else ""
            cand = f" | candidates: {[(c.value, c.score) for c in f.candidates]}" if f.candidates else ""
            print(f"  {section}.{k:24s} {f.status:14s} {f.confidence:.2f}  {v}{src}{cand}")
    if out.unresolved:
        print("unresolved:")
        for u in out.unresolved:
            print(f"  {u.field}: {u.status}: {u.reason}")
    if out.warnings:
        print("warnings:", out.warnings)
    cost = f" cost=${out.meta.cost_usd:.4f}" if out.meta.cost_usd > 0 else ""
    print(f"meta: rounds={out.meta.rounds} pages={out.meta.pages_fetched} domains={out.meta.sources_consulted} {out.meta.duration_ms}ms{cost}")


if __name__ == "__main__":
    sys.exit(main())
