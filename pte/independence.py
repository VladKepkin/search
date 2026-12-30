"""Independence detection: pages that copied the same spec block (or share an owner) vote once."""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Mapping

from .models import Claim
from .policy import DEFAULT_OWNERS, DomainPolicy

DOMAIN_OWNERS: dict[str, str] = dict(DEFAULT_OWNERS)  # affiliates / same operator; extend via DomainPolicy

_TIER_ORDER: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "add to cart",
    "add to basket",
    "buy now",
    "in stock",
    "out of stock",
    "free shipping",
    "cookie",
    "privacy policy",
    "terms of use",
    "купити",
    "в кошик",
    "в наявності",
    "доставка",
    "оплата",
    "in den warenkorb",
)

_URL_RE = re.compile(r"https?://\S+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PRICE_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:uah|usd|eur|pln|грн|\$|€)\b|\d+(?:[.,]\d+)?\s*[\$€]", re.I)
_KV_RE = re.compile(r"^\s*[^:\n]{1,80}:\s*\S+")
_NUM_UNIT_RE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:mm|cm|m|in|kg|g|w|kw|v|a|ah|mah|nm|rpm|hz|ghz|mhz|gb|tb|mb|l|ml|db|°c|bar|psi|\"|″|%)(?![a-zA-Zа-яА-ЯіїєґІЇЄҐ])",
    re.I,
)
_WORD_RE = re.compile(r"\w+")

_MINHASH_P = (1 << 61) - 1
_MINHASH_SEED = 0x5054454D494E48  # "PTEMINH"


def _make_minhash_params(num_perm: int) -> tuple[tuple[int, int], ...]:
    rng = random.Random(_MINHASH_SEED)
    return tuple((rng.randrange(1, _MINHASH_P), rng.randrange(0, _MINHASH_P)) for _ in range(num_perm))


_MINHASH_PARAMS: tuple[tuple[int, int], ...] = _make_minhash_params(64)


def _shingles(s: str, k: int = 4) -> set[str]:
    toks = _WORD_RE.findall(s.lower())
    return {" ".join(toks[i:i + k]) for i in range(max(0, len(toks) - k + 1))}


def _jaccard(a: set | frozenset, b: set | frozenset) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def extract_spec_text(text: str) -> str:
    """Filter page text down to spec-bearing lines, stripping URLs, emails, prices, and boilerplate."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    kept: list[str] = []
    for raw_line in norm.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = _URL_RE.sub(" ", line)
        line = _EMAIL_RE.sub(" ", line)
        line = _PRICE_RE.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        low = line.lower()
        if len(line) < 80 and any(bp in low for bp in _BOILERPLATE_PHRASES):
            continue
        if _KV_RE.match(line) or _NUM_UNIT_RE.search(line):
            kept.append(line)
            continue
        if len(line) >= 25 and len(_WORD_RE.findall(line)) >= 5:
            kept.append(line)
    return "\n".join(kept)


def spec_shingles(text: str, k: int = 4, *, max_shingles: int = 2000) -> frozenset[int]:
    """Deterministic 64-bit blake2b token k-gram hashes independent of PYTHONHASHSEED."""
    if not text or k <= 0 or max_shingles <= 0:
        return frozenset()
    toks = _WORD_RE.findall(unicodedata.normalize("NFKC", text).lower())
    if len(toks) < k:
        return frozenset()
    hashes: set[int] = set()
    for i in range(len(toks) - k + 1):
        gram = " ".join(toks[i:i + k]).encode("utf-8")
        digest = hashlib.blake2b(gram, digest_size=8).digest()
        hashes.add(int.from_bytes(digest, "big"))
    if len(hashes) > max_shingles:
        return frozenset(sorted(hashes)[:max_shingles])
    return frozenset(hashes)


def minhash_signature(shingles: Iterable[int], num_perm: int = 64) -> tuple[int, ...]:
    """Compute a deterministic MinHash signature over integer shingles."""
    if num_perm <= 0:
        return ()
    params = _MINHASH_PARAMS if num_perm <= len(_MINHASH_PARAMS) else _make_minhash_params(num_perm)
    active = params[:num_perm]
    vals = list(shingles)
    if not vals:
        return tuple(_MINHASH_P for _ in range(num_perm))
    sig: list[int] = []
    p = _MINHASH_P
    for a, b in active:
        m = p
        for h in vals:
            v = (a * h + b) % p
            if v < m:
                m = v
        sig.append(m)
    return tuple(sig)


def _page_tier(claims_for_url: list[Claim], policy: DomainPolicy) -> str:
    domain = claims_for_url[0].domain
    policy_tier = policy.lookup_tier(domain)
    if policy_tier == "A":
        return "A"
    best = policy_tier or claims_for_url[0].tier
    for c in claims_for_url:
        if c.tier == "A":
            return "A"
        if _TIER_ORDER.get(c.tier, 99) < _TIER_ORDER.get(best, 99):
            best = c.tier
    return best


def assign_clusters(
    claims: list[Claim],
    threshold: float = 0.8,
    *,
    policy: DomainPolicy | None = None,
    owners: Mapping[str, str] | None = None,
    page_texts: Mapping[str, str] | None = None,
    text_threshold: float = 0.72,
    reasons_out: dict[str, set[str]] | None = None,
) -> dict[str, str]:
    """Returns url -> cluster id.

    Three independence levels:
    1) same_owner via DomainPolicy.owner_for()
    2) copied claim spec-block Jaccard >= threshold
    3) copied page spec-text Jaccard >= text_threshold (never merges Tier A pages)
    """
    if policy is not None:
        eff = policy.with_overrides(owners=owners) if owners is not None else policy
    else:
        eff = DomainPolicy(tiers={}, owners=dict(owners) if owners is not None else DOMAIN_OWNERS)

    by_url: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        by_url[c.url].append(c)
    urls = sorted(by_url)
    fp = {u: _shingles(" ; ".join(f"{c.field}={c.raw}" for c in sorted(by_url[u], key=lambda c: c.field))) for u in urls}
    parent = {u: u for u in urls}
    root_reasons: dict[str, set[str]] = defaultdict(set)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b, reason: str | None = None):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            if ra in root_reasons:
                root_reasons[rb].update(root_reasons.pop(ra))
        if reason is not None:
            root_reasons[rb].add(reason)

    # Levels 1 & 2: shared owner or copied extracted claim spec-block
    for i, a in enumerate(urls):
        for b in urls[i + 1:]:
            da, db = by_url[a][0].domain, by_url[b][0].domain
            oa, ob = eff.owner_for(da), eff.owner_for(db)
            same_owner = oa is not None and oa == ob
            copied = len(fp[a]) >= 6 and len(fp[b]) >= 6 and _jaccard(fp[a], fp[b]) >= threshold
            if same_owner:
                union(a, b, "same_owner")
            if copied:
                union(a, b, "copied_claims")

    # Level 3: copied page spec text (never merges Tier A pages)
    if page_texts is not None:
        page_tiers = {u: _page_tier(by_url[u], eff) for u in urls}
        sh: dict[str, frozenset[int]] = {}
        for u in urls:
            if page_tiers[u] == "A":
                continue
            raw_text = page_texts.get(u, "")
            if not raw_text:
                continue
            shingles = spec_shingles(extract_spec_text(raw_text))
            if len(shingles) >= 12:
                sh[u] = shingles

        use_minhash = len(urls) > 60
        sigs: dict[str, tuple[int, ...]] = {}
        if use_minhash:
            sigs = {u: minhash_signature(s) for u, s in sh.items()}

        cand_urls = sorted(sh)
        for i, a in enumerate(cand_urls):
            sa = sh[a]
            la = len(sa)
            for b in cand_urls[i + 1:]:
                if find(a) == find(b) and reasons_out is None:
                    continue
                if page_tiers[a] == "A" or page_tiers[b] == "A":
                    continue
                sb = sh[b]
                lb = len(sb)
                if min(la, lb) / max(la, lb) < text_threshold:
                    continue
                if use_minhash:
                    sig_a, sig_b = sigs[a], sigs[b]
                    est = sum(1 for x, y in zip(sig_a, sig_b) if x == y) / len(sig_a)
                    if est < text_threshold - 0.12:
                        continue
                if _jaccard(sa, sb) >= text_threshold:
                    union(a, b, "copied_text")

    roots = {}
    out = {}
    for u in urls:
        r = find(u)
        cid = roots.setdefault(r, f"c{len(roots) + 1}")
        out[u] = cid
    if reasons_out is not None:
        for r, cid in roots.items():
            if root_reasons.get(r):
                reasons_out.setdefault(cid, set()).update(root_reasons[r])
    return out
