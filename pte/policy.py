"""Domain tier & ownership policy (immutable, no global mutation)."""
from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from .models import Tier
from .ontology import BRAND_LEXICON, brand_domains

if TYPE_CHECKING:
    from .models import Page

VALID_TIERS: set[str] = {"A", "B", "C", "D", "E"}

COMPOUND_PUBLIC_SUFFIXES: set[str] = {
    "com.ua", "net.ua", "org.ua", "in.ua",
    "co.uk", "org.uk",
    "com.pl",
    "co.jp",
    "com.au",
    "com.br",
    "co.kr",
    "com.cn",
}

_COMMUNITY_HOST_RE = re.compile(r"^(?:forums?|community|discussions|club)\.|(?:^|\.)community\.")

DEFAULT_TIERS: dict[str, Tier] = {
    **{d: "A" for _brand in BRAND_LEXICON for d in brand_domains(_brand)},
    "icecat.biz": "B",
    "openicecat.org": "B",
    "wikidata.org": "B",
    "wikipedia.org": "B",
    "gsmarena.com": "B",
    "notebookcheck.net": "B",
    "digikey.com": "B",
    "mouser.com": "B",
    "tme.eu": "B",
    "openproductsfacts.org": "B",
    "openfoodfacts.org": "B",
    "c.mi.com": "D",
    "reddit.com": "D",
    "manualslib.com": "D",
    "ifixit.com": "D",
    "youtube.com": "D",
}

DEFAULT_OWNERS: dict[str, str] = {
    "rozetka.com.ua": "rozetka",
    "prom.ua": "rozetka",
    "bigl.ua": "rozetka",
    "allegro.pl": "allegro",
    "ceneo.pl": "allegro",
    "shop-a.example": "groupA",
    "shop-c.example": "groupA",
}


def normalize_domain(domain_or_url: str) -> str:
    """Extract normalized host (lowercase, no port, no trailing dot, no leading www.)."""
    s = domain_or_url.strip()
    if not s:
        return ""
    if "://" in s or "/" in s:
        parsed = urlsplit(s if "://" in s else f"//{s}")
        host = parsed.hostname or ""
    else:
        parsed = urlsplit(f"//{s}")
        host = parsed.hostname or s
    host = host.lower().rstrip(".")
    while host.startswith("www."):
        host = host[4:]
    return host


def _domain_chain(domain: str) -> Iterator[str]:
    """Yield domain and parent subdomains, stopping before public suffixes."""
    norm = normalize_domain(domain)
    if not norm:
        return
    parts = norm.split(".")
    if len(parts) < 2:
        yield norm
        return
    for i in range(len(parts) - 1):
        candidate = ".".join(parts[i:])
        if candidate in COMPOUND_PUBLIC_SUFFIXES:
            break
        yield candidate


def _validate_tier(tier: str, context: str) -> Tier:
    val = str(tier).upper()
    if val not in VALID_TIERS:
        raise ValueError(f"Invalid tier {tier!r} for {context}; expected one of {sorted(VALID_TIERS)}")
    return val  # type: ignore[return-value]


@dataclass(frozen=True)
class DomainPolicy:
    tiers: dict[str, Tier] = field(default_factory=lambda: dict(DEFAULT_TIERS))
    owners: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_OWNERS))
    default_tier: Tier = "C"

    def __post_init__(self) -> None:
        norm_default = _validate_tier(self.default_tier, "default_tier")
        norm_tiers: dict[str, Tier] = {}
        for domain, tier in self.tiers.items():
            d = normalize_domain(domain)
            if not d:
                continue
            norm_tiers[d] = _validate_tier(tier, f"domain {domain!r}")
        norm_owners: dict[str, str] = {}
        for domain, owner in self.owners.items():
            d = normalize_domain(domain)
            if not d:
                continue
            norm_owners[d] = str(owner)
        object.__setattr__(self, "default_tier", norm_default)
        object.__setattr__(self, "tiers", norm_tiers)
        object.__setattr__(self, "owners", norm_owners)

    @classmethod
    def default(cls) -> DomainPolicy:
        return cls()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, merge_defaults: bool = True) -> DomainPolicy:
        tiers: dict[str, Tier] = dict(DEFAULT_TIERS) if merge_defaults else {}
        owners: dict[str, str] = dict(DEFAULT_OWNERS) if merge_defaults else {}
        default_tier: Tier = "C"

        if "default_tier" in data and data["default_tier"] is not None:
            default_tier = _validate_tier(str(data["default_tier"]), "default_tier")

        if isinstance(data.get("tiers"), Mapping):
            for domain, tier in data["tiers"].items():
                tiers[normalize_domain(str(domain))] = _validate_tier(str(tier), f"tiers[{domain!r}]")

        for t in ("A", "B", "C", "D", "E"):
            key = f"tier_{t.lower()}"
            vals = data.get(key)
            if vals:
                for domain in vals:
                    tiers[normalize_domain(str(domain))] = t  # type: ignore[assignment]

        if isinstance(data.get("owners"), Mapping):
            for domain, owner in data["owners"].items():
                owners[normalize_domain(str(domain))] = str(owner)

        if isinstance(data.get("owner_groups"), Mapping):
            for owner, domains in data["owner_groups"].items():
                for domain in domains:
                    owners[normalize_domain(str(domain))] = str(owner)

        return cls(tiers=tiers, owners=owners, default_tier=default_tier)

    @classmethod
    def from_file(cls, path: str | Path, *, merge_defaults: bool = True) -> DomainPolicy:
        p = Path(path)
        suffix = p.suffix.lower()
        text = p.read_text(encoding="utf-8")
        if suffix == ".json":
            data = json.loads(text)
        elif suffix == ".toml":
            data = tomllib.loads(text)
        elif suffix in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError("PyYAML is required to load YAML policy files (.yaml/.yml)") from exc
            data = yaml.safe_load(text) or {}
        else:
            raise ValueError(f"Unsupported policy file format: {suffix!r} (expected .json, .toml, .yaml, .yml)")
        if not isinstance(data, Mapping):
            raise ValueError(f"Policy file {p} must contain a mapping at the top level")
        return cls.from_dict(data, merge_defaults=merge_defaults)

    def with_overrides(
        self,
        *,
        tiers: Mapping[str, Tier] | None = None,
        tier_a: Iterable[str] = (),
        tier_b: Iterable[str] = (),
        owners: Mapping[str, str] | None = None,
        default_tier: Tier | None = None,
    ) -> DomainPolicy:
        new_tiers = dict(self.tiers)
        if tiers:
            for d, t in tiers.items():
                new_tiers[normalize_domain(d)] = _validate_tier(t, f"tiers[{d!r}]")
        for d in tier_a:
            new_tiers[normalize_domain(d)] = "A"
        for d in tier_b:
            new_tiers[normalize_domain(d)] = "B"
        new_owners = dict(self.owners)
        if owners:
            for d, o in owners.items():
                new_owners[normalize_domain(d)] = str(o)
        return DomainPolicy(
            tiers=new_tiers,
            owners=new_owners,
            default_tier=default_tier if default_tier is not None else self.default_tier,
        )

    def lookup_tier(self, domain: str) -> Tier | None:
        norm_domain = normalize_domain(domain)
        if not norm_domain:
            return None
        if norm_domain in self.tiers:
            return self.tiers[norm_domain]
        for cand in _domain_chain(norm_domain):
            if cand in self.tiers:
                tier = self.tiers[cand]
                if tier == "A" and _COMMUNITY_HOST_RE.search(norm_domain):
                    return "D"
                return tier
        return None

    def tier_for(self, page_or_domain: Page | str, lead_hint: Tier | None = None) -> Tier:
        domain = page_or_domain if isinstance(page_or_domain, str) else page_or_domain.domain
        found = self.lookup_tier(domain)
        if found is not None:
            return found
        if lead_hint is not None:
            return _validate_tier(lead_hint, "lead_hint")
        return self.default_tier

    def owner_for(self, domain: str) -> str | None:
        for cand in _domain_chain(domain):
            if cand in self.owners:
                return self.owners[cand]
        return None
