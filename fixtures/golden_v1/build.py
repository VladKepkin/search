"""Builds the golden_v1 offline evaluation corpus: 14 products across all 10 leaf ontology categories.

Generates:
  - fixtures/golden_v1/pages/*.html
  - fixtures/golden_v1/pdfs/*.pdf
  - fixtures/golden_v1/index.json
  - eval/golden_v1.jsonl

All synthetic pages reproduce real-web traps: manufacturer JSON-LD, spec aggregators, retailer
copy-chains with propagated errors, sibling/variant model confusion, multi-context weights,
PDF datasheets, and warranty conflicts between retailers and community/forum sources.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PAGES_DIR = HERE / "pages"
PDFS_DIR = HERE / "pdfs"
EVAL_PATH = HERE.parents[1] / "eval" / "golden_v1.jsonl"


def ean13(body12: str) -> str:
    """Ensure a 12-digit prefix produces a checksum-valid EAN-13 string."""
    digits = [int(c) for c in body12[:12]]
    total = sum(d * (3 if i % 2 == 1 else 1) for i, d in enumerate(digits))
    check = (10 - (total % 10)) % 10
    return body12[:12] + str(check)


def make_mfr_html(
    *,
    title: str,
    h1: str,
    brand: str,
    manufacturer: str,
    mpn: str,
    gtin: str,
    desc: str,
    rows: list[tuple[str, str]],
    extra_ld: dict[str, Any] | None = None,
    extra_html: str = "",
) -> str:
    ld: dict[str, Any] = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": h1,
        "brand": {"@type": "Brand", "name": brand},
        "manufacturer": {"@type": "Organization", "name": manufacturer},
        "mpn": mpn,
        "gtin13": gtin,
        "sku": mpn,
    }
    if extra_ld:
        ld.update(extra_ld)
    tr_html = "".join(f"<tr><th>{k}</th><td>{v}</td></tr>" for k, v in rows)
    return (
        f"<html><head><meta charset='utf-8'><title>{title}</title>"
        f"<script type='application/ld+json'>{json.dumps(ld, ensure_ascii=False)}</script></head>"
        f"<body><h1>{h1}</h1><p>{desc}</p><table>{tr_html}</table>"
        f"<p>Part number: {mpn}</p>{extra_html}</body></html>"
    )


def make_agg_html(*, title: str, h1: str, brand: str, gtin: str, items: list[tuple[str, str]]) -> str:
    dl = f"<dt>Brand</dt><dd>{brand}</dd><dt>EAN</dt><dd>{gtin}</dd>" + "".join(
        f"<dt>{k}</dt><dd>{v}</dd>" for k, v in items
    )
    return f"<html><head><meta charset='utf-8'><title>{title}</title></head><body><h1>{h1}</h1><dl>{dl}</dl></body></html>"


def make_shop_html(
    *,
    domain: str,
    name: str,
    brand: str,
    price: int,
    rows: list[tuple[str, str]],
    currency: str = "UAH",
    related: str = "",
) -> str:
    ld = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": name,
        "brand": brand,
        "offers": {
            "@type": "Offer",
            "price": str(price),
            "priceCurrency": currency,
            "availability": "https://schema.org/InStock",
        },
    }
    tr_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    rel_html = f"<p>Also see: {related}</p>" if related else ""
    return (
        f"<html><head><meta charset='utf-8'><title>{name} - buy at {domain}</title>"
        f"<script type='application/ld+json'>{json.dumps(ld, ensure_ascii=False)}</script></head>"
        f"<body><h1>{name}</h1><button>Add to cart</button><table>{tr_html}</table>{rel_html}</body></html>"
    )


def make_sibling_html(*, title: str, h1: str, rows: list[tuple[str, str]]) -> str:
    tr_html = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in rows)
    return (
        f"<html><head><meta charset='utf-8'><title>{title}</title></head>"
        f"<body><h1>{h1}</h1><button>Add to cart</button><table>{tr_html}</table></body></html>"
    )


def make_forum_html(*, title: str, h1: str, body: str) -> str:
    return (
        f"<html><head><meta charset='utf-8'><title>{title}</title></head>"
        f"<body><h1>{h1}</h1><p>Posted by community_member</p><p>{body}</p></body></html>"
    )


def write_pdf(path: Path, lines: list[str]) -> None:
    from fpdf import FPDF

    doc = FPDF()
    doc.add_page()
    doc.set_font("Helvetica", size=11)
    for line in lines:
        doc.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    doc.output(str(path))


def build() -> None:
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    PDFS_DIR.mkdir(parents=True, exist_ok=True)

    leads: list[dict[str, Any]] = []
    golden: list[dict[str, Any]] = []

    def add_page(fname: str, content: str, url: str, tier: str, title: str,
                 match_any: list[str], require_all: list[str] | None = None, ids: list[str] | None = None) -> None:
        (PAGES_DIR / fname).write_text(content, encoding="utf-8")
        entry: dict[str, Any] = {
            "url": url,
            "file": f"pages/{fname}",
            "tier": tier,
            "title": title,
            "match_any": match_any,
        }
        if require_all:
            entry["require_all"] = require_all
        if ids:
            entry["ids"] = ids
        leads.append(entry)

    def add_pdf(fname: str, lines: list[str], url: str, tier: str, title: str,
                match_any: list[str], require_all: list[str] | None = None, ids: list[str] | None = None) -> None:
        write_pdf(PDFS_DIR / fname, lines)
        entry: dict[str, Any] = {
            "url": url,
            "file": f"pdfs/{fname}",
            "tier": tier,
            "title": title,
            "match_any": match_any,
        }
        if require_all:
            entry["require_all"] = require_all
        if ids:
            entry["ids"] = ids
        leads.append(entry)

    def add_item(item_id: str, name: str, expected: dict[str, Any], note: str,
                 owners: dict[str, str] | None = None, hints: dict[str, Any] | None = None) -> None:
        rec: dict[str, Any] = {
            "id": item_id,
            "name": name,
            "fixtures": "fixtures/golden_v1/index.json",
            "expected": expected,
            "note": note,
        }
        if owners:
            rec["owners"] = owners
        if hints:
            rec["hints"] = hints
        golden.append(rec)

    # ------------------------------------------------------------------
    # 1. Bosch GSR 12V-35 FC (uk) — tools/power_tools
    # ------------------------------------------------------------------
    g1 = ean13("316514087664")
    add_page(
        "p01_mfr.html",
        make_mfr_html(
            title="GSR 12V-35 FC Professional | Bosch Professional",
            h1="GSR 12V-35 FC Professional",
            brand="Bosch",
            manufacturer="Robert Bosch Power Tools GmbH",
            mpn="06019H3002",
            gtin=g1,
            desc="Cordless drill/driver, FlexiClick system. Solo version: without battery and charger.",
            rows=[
                ("Battery voltage", "12 V"),
                ("Max. torque (hard/soft)", "35 / 20 Nm"),
                ("No-load speed", "0 - 1,750 rpm"),
                ("Chuck type", "FlexiClick"),
                ("Weight excl. battery", "0.59 kg"),
                ("Motor type", "Brushless"),
            ],
            extra_ld={"weight": {"@type": "QuantitativeValue", "value": "0.59", "unitCode": "kg"}},
        ),
        "https://www.bosch-professional.example/gb/en/gsr-12v-35-fc-professional",
        "A",
        "GSR 12V-35 FC Professional | Bosch Professional",
        ["gsr12v35fc"],
        ids=["06019H3002", g1],
    )
    add_pdf(
        "p01_datasheet.pdf",
        [
            "GSR 12V-35 FC Professional",
            "Cordless Drill/Driver - Technical data",
            "Battery voltage: 12 V",
            "Max. torque (hard/soft): 35 / 20 Nm",
            "No-load speed: 0 - 1,750 rpm",
            "Chuck capacity: 1 - 10 mm",
            "Weight excl. battery: 0.59 kg",
            "Motor type: Brushless (EC)",
            "Order number: 0 601 9H3 002",
        ],
        "https://www.bosch-professional.example/media/gsr-12v-35-fc-datasheet.pdf",
        "A",
        "GSR 12V-35 FC datasheet (PDF)",
        ["datasheet", "technicaldata", "technischedaten", "specifications"],
        require_all=["gsr12v35fc"],
    )
    add_page(
        "p01_agg.html",
        make_agg_html(
            title="Bosch GSR 12V-35 FC Cordless drill - Icecat",
            h1="Bosch GSR 12V-35 FC",
            brand="Bosch",
            gtin=g1,
            items=[
                ("Weight", "590 g"),
                ("Battery voltage", "12 V"),
                ("Maximum torque", "35 Nm"),
                ("No-load speed", "1750 RPM"),
                ("Motor type", "Brushless"),
            ],
        ),
        "https://icecat.example/en/p/bosch/gsr-12v-35-fc",
        "B",
        "Bosch GSR 12V-35 FC - Icecat",
        ["gsr12v35fc"],
        ids=[g1],
    )
    p01_copy_rows = [
        ("Voltage", "12 V"),
        ("Max torque", "30 Nm"),
        ("Weight", "0.8 kg"),
        ("Warranty", "24 months"),
        ("Color", "Blue"),
        ("No-load speed", "1750 rpm"),
    ]
    for idx, (dom, price) in enumerate([("shop-p01a.example", 4999), ("shop-p01b.example", 5099), ("shop-p01c.example", 4899)]):
        add_page(
            f"p01_shop{idx}.html",
            make_shop_html(
                domain=dom,
                name="Bosch GSR 12V-35 FC Professional",
                brand="Bosch",
                price=price,
                rows=p01_copy_rows,
                related="Bosch GSR 12V-35, Bosch GSB 12V-35.",
            ),
            f"https://{dom}/p/bosch-gsr-12v-35-fc",
            "C",
            f"Bosch GSR 12V-35 FC - {dom}",
            ["gsr12v35fc"],
        )
    add_page(
        "p01_sibling.html",
        make_sibling_html(
            title="Bosch GSR 12V-35 Professional cordless drill - shop-p01d",
            h1="Bosch GSR 12V-35 Professional",
            rows=[("Voltage", "12 V"), ("Max torque", "30 Nm"), ("Weight", "0.6 kg"), ("Warranty", "12 months")],
        ),
        "https://shop-p01d.example/bosch-gsr-12v-35",
        "C",
        "Bosch GSR 12V-35 Professional",
        ["gsr12v35fc"],
    )
    add_page(
        "p01_forum.html",
        make_forum_html(
            title="GSR 12V-35 FC warranty question - Tool Forum",
            h1="GSR 12V-35 FC warranty question",
            body="I registered my Bosch GSR 12V-35 FC on the Bosch site. Warranty: 36 months after registration, otherwise 12 months.",
        ),
        "https://forum-p01.example/t/gsr-12v-35-fc-warranty",
        "D",
        "GSR 12V-35 FC warranty question",
        ["warranty", "гарантія", "garantie", "gsr12v35fc"],
        require_all=["gsr12v35fc"],
    )
    add_item(
        "t1-bosch-gsr-12v-35-fc-uk",
        "Дриль-шурупокрут Bosch GSR 12V-35 FC каркас (без акумулятора)",
        {
            "identity": {"mpn": "06019H3002", "gtins": [g1]},
            "fields": {
                "core.weight_g": 590,
                "attributes.voltage_v": 12,
                "attributes.max_torque_hard_nm": 35,
                "attributes.max_torque_soft_nm": 20,
                "attributes.no_load_speed_rpm": 1750,
                "attributes.motor_type": "brushless",
                "attributes.chuck_type": "FlexiClick",
                "attributes.chuck_capacity_mm": "1 - 10 mm",
            },
            "forbidden": {
                "attributes.max_torque_hard_nm": [30],
                "core.weight_g": [800],
                "core.warranty_months": [12],
            },
            "expected_status": {"core.warranty_months": "conflict"},
        },
        "Ukrainian query, 3-shop copy-chain (30 Nm, 800 g), sibling GSR 12V-35, warranty conflict 24 vs 36 mo, PDF datasheet",
        owners={"shop-p01a.example": "grp01", "shop-p01c.example": "grp01"},
    )

    # ------------------------------------------------------------------
    # 2. Apple iPhone 15 Pro 256 GB (EU) — electronics/smartphones
    # ------------------------------------------------------------------
    g2 = ean13("019594901843")
    add_page(
        "p02_mfr.html",
        make_mfr_html(
            title="iPhone 15 Pro 256 GB Technical Specifications | Apple",
            h1="Apple iPhone 15 Pro 256 GB",
            brand="Apple",
            manufacturer="Apple Inc.",
            mpn="MTV53QL/A",
            gtin=g2,
            desc="iPhone 15 Pro 256 GB (EU) forged in titanium with A17 Pro chip.",
            rows=[
                ("Display size", "6.1 in"),
                ("Storage", "256 GB"),
                ("RAM", "8 GB"),
                ("Chipset", "A17 Pro"),
                ("Operating system", "iOS"),
                ("Refresh rate", "120 Hz"),
                ("Weight", "187 g"),
            ],
        ),
        "https://www.apple.example/iphone-15-pro-256gb/specs",
        "A",
        "iPhone 15 Pro 256 GB | Apple",
        ["iphone15pro"],
        ids=["MTV53QL/A", g2],
    )
    add_page(
        "p02_agg.html",
        make_agg_html(
            title="Apple iPhone 15 Pro 256 GB - GSMArena",
            h1="Apple iPhone 15 Pro 256 GB",
            brand="Apple",
            gtin=g2,
            items=[
                ("Display size", "6.1 in"),
                ("Internal storage", "256 GB"),
                ("RAM", "8 GB"),
                ("Chipset", "A17 Pro"),
                ("OS", "iOS"),
                ("Refresh rate", "120 Hz"),
                ("Weight", "187 g"),
            ],
        ),
        "https://gsmarena.example/apple-iphone-15-pro-256gb",
        "B",
        "Apple iPhone 15 Pro 256 GB - GSMArena",
        ["iphone15pro"],
        ids=[g2],
    )
    add_page(
        "p02_variant_trap.html",
        make_sibling_html(
            title="Apple iPhone 15 Pro 128 GB - shop-p02v",
            h1="Apple iPhone 15 Pro 128 GB",
            rows=[("Display size", "6.1 in"), ("Storage", "128 GB"), ("RAM", "8 GB"), ("Weight", "187 g")],
        ),
        "https://shop-p02v.example/apple-iphone-15-pro-128gb",
        "C",
        "Apple iPhone 15 Pro 128 GB",
        ["iphone15pro"],
    )
    add_item(
        "t1-iphone-15-pro-256gb-eu",
        "Apple iPhone 15 Pro 256 GB (EU)",
        {
            "identity": {"mpn": "MTV53QL/A", "gtins": [g2]},
            "fields": {
                "attributes.display_in": 6.1,
                "attributes.storage_gb": 256,
                "attributes.ram_gb": 8,
                "attributes.chipset": "A17 Pro",
                "attributes.os": "ios",
                "attributes.refresh_rate_hz": 120,
                "core.weight_g": 187,
            },
            "forbidden": {"attributes.storage_gb": [128]},
        },
        "Variant trap: 128 GB page must not leak into 256 GB query",
    )

    # ------------------------------------------------------------------
    # 3. Lenovo ThinkPad X1 Carbon Gen 12 — electronics/laptops
    # ------------------------------------------------------------------
    g3 = ean13("019753142654")
    add_page(
        "p03_mfr.html",
        make_mfr_html(
            title="ThinkPad X1 Carbon Gen 12 | Lenovo PSREF",
            h1="Lenovo ThinkPad X1 Carbon Gen 12",
            brand="Lenovo",
            manufacturer="Lenovo Group Ltd.",
            mpn="21KC001RUS",
            gtin=g3,
            desc="Ultralight 14-inch business laptop with Intel Core Ultra processor.",
            rows=[
                ("Display size", "14 in"),
                ("RAM", "32 GB"),
                ("Storage", "1024 GB"),
                ("Processor", "Intel Core Ultra 7 155U"),
                ("Operating system", "Windows"),
                ("Weight", "1.09 kg"),
            ],
        ),
        "https://psref.lenovo.example/thinkpad-x1-carbon-gen-12",
        "A",
        "ThinkPad X1 Carbon Gen 12 | Lenovo PSREF",
        ["x1carbongen12"],
        ids=["21KC001RUS", g3],
    )
    add_page(
        "p03_agg.html",
        make_agg_html(
            title="Lenovo ThinkPad X1 Carbon Gen 12 - Notebookcheck",
            h1="Lenovo ThinkPad X1 Carbon Gen 12",
            brand="Lenovo",
            gtin=g3,
            items=[
                ("Screen size", "14 in"),
                ("RAM", "32 GB"),
                ("SSD", "1024 GB"),
                ("CPU", "Intel Core Ultra 7 155U"),
                ("OS", "Windows"),
                ("Weight", "1090 g"),
            ],
        ),
        "https://notebookcheck.example/thinkpad-x1-carbon-gen-12",
        "B",
        "Lenovo ThinkPad X1 Carbon Gen 12 - Notebookcheck",
        ["x1carbongen12"],
        ids=[g3],
    )
    add_page(
        "p03_sibling.html",
        make_sibling_html(
            title="Lenovo ThinkPad X1 Carbon Gen 11 - shop-p03s",
            h1="Lenovo ThinkPad X1 Carbon Gen 11",
            rows=[
                ("Display size", "14 in"),
                ("RAM", "16 GB"),
                ("Processor", "Intel Core i7-1355U"),
                ("Weight", "1.21 kg"),
            ],
        ),
        "https://shop-p03s.example/thinkpad-x1-carbon-gen-11",
        "C",
        "Lenovo ThinkPad X1 Carbon Gen 11",
        ["x1carbongen12"],
    )
    add_item(
        "t1-thinkpad-x1-carbon-gen12",
        "Lenovo ThinkPad X1 Carbon Gen 12",
        {
            "identity": {"mpn": "21KC001RUS", "gtins": [g3]},
            "fields": {
                "attributes.display_in": 14,
                "attributes.ram_gb": 32,
                "attributes.storage_gb": 1024,
                "attributes.cpu": "Intel Core Ultra 7 155U",
                "attributes.os": "windows",
                "core.weight_g": 1090,
            },
            "forbidden": {"attributes.cpu": ["Intel Core i7-1355U"], "attributes.ram_gb": [16], "core.weight_g": [1210]},
        },
        "Sibling trap: Gen 11 specs must not leak into Gen 12",
    )

    # ------------------------------------------------------------------
    # 4. Sony WH-1000XM5 Black — electronics/audio
    # ------------------------------------------------------------------
    g4 = ean13("454873613256")
    add_page(
        "p04_mfr.html",
        make_mfr_html(
            title="WH-1000XM5 Black Specifications | Sony",
            h1="Sony WH-1000XM5 Black",
            brand="Sony",
            manufacturer="Sony Corporation",
            mpn="WH1000XM5B",
            gtin=g4,
            desc="Industry-leading noise cancelling wireless over-ear headphones.",
            rows=[
                ("Headphone type", "Over-ear"),
                ("Driver size", "30 mm"),
                ("Impedance", "48 ohm"),
                ("Active noise cancellation", "Yes"),
                ("Battery life", "30 h"),
                ("Weight", "250 g"),
            ],
        ),
        "https://www.sony.example/electronics/wh-1000xm5",
        "A",
        "WH-1000XM5 | Sony",
        ["wh1000xm5"],
        ids=["WH1000XM5B", g4],
    )
    add_page(
        "p04_agg.html",
        make_agg_html(
            title="Sony WH-1000XM5 Black - Icecat",
            h1="Sony WH-1000XM5 Black",
            brand="Sony",
            gtin=g4,
            items=[
                ("MPN", "WH1000XM5B"),
                ("Headphone type", "Over-ear"),
                ("Driver diameter", "30 mm"),
                ("Impedance", "48 ohm"),
                ("ANC", "Yes"),
                ("Battery life", "30 h"),
                ("Weight", "250 g"),
            ],
        ),
        "https://icecat.example/en/p/sony/wh-1000xm5-black",
        "B",
        "Sony WH-1000XM5 Black - Icecat",
        ["wh1000xm5"],
        ids=[g4],
    )
    add_page(
        "p04_sibling.html",
        make_sibling_html(
            title="Sony WH-1000XM4 Black - shop-p04s",
            h1="Sony WH-1000XM4 Black",
            rows=[("Driver size", "40 mm"), ("Impedance", "47 ohm"), ("Weight", "254 g")],
        ),
        "https://shop-p04s.example/sony-wh-1000xm4",
        "C",
        "Sony WH-1000XM4 Black",
        ["wh1000xm5"],
    )
    add_item(
        "t1-sony-wh-1000xm5-black",
        "Sony WH-1000XM5 Black",
        {
            "identity": {"mpn": "WH1000XM5B", "gtins": [g4]},
            "fields": {
                "attributes.headphone_type": "over_ear",
                "attributes.driver_size_mm": 30,
                "attributes.impedance_ohm": 48,
                "attributes.anc": True,
                "attributes.battery_life_h": 30,
                "core.weight_g": 250,
            },
            "forbidden": {"attributes.driver_size_mm": [40]},
        },
        "Sibling trap: WH-1000XM4 40 mm driver must not leak into WH-1000XM5 (30 mm)",
    )

    # ------------------------------------------------------------------
    # 5. Bambu Lab X1C — manufacturing/3d_printers
    # ------------------------------------------------------------------
    g5 = ean13("697533703001")
    add_page(
        "p05_mfr.html",
        make_mfr_html(
            title="Bambu Lab X1C Technical Specifications | Bambu Lab",
            h1="Bambu Lab X1C",
            brand="Bambu Lab",
            manufacturer="Bambu Lab",
            mpn="PF001-P",
            gtin=g5,
            desc="High-speed CoreXY enclosed 3D printer.",
            rows=[
                ("Print technology", "FDM"),
                ("Build volume X", "256 mm"),
                ("Build volume Y", "256 mm"),
                ("Build volume Z", "256 mm"),
                ("Max nozzle temperature", "300 °C"),
                ("Max bed temperature", "110 °C"),
                ("Enclosed chamber", "Yes"),
            ],
        ),
        "https://bambulab.example/en/x1c/specs",
        "A",
        "Bambu Lab X1C | Bambu Lab",
        ["x1c"],
        ids=["PF001-P", g5],
    )
    add_page(
        "p05_agg.html",
        make_agg_html(
            title="Bambu Lab X1C - 3DPrinterDB",
            h1="Bambu Lab X1C",
            brand="Bambu Lab",
            gtin=g5,
            items=[
                ("Technology", "FDM"),
                ("Build volume X", "256 mm"),
                ("Build volume Y", "256 mm"),
                ("Build volume Z", "256 mm"),
                ("Max nozzle temperature", "300 °C"),
                ("Max bed temperature", "110 °C"),
                ("Enclosed", "Yes"),
            ],
        ),
        "https://3dprinterdb.example/bambu-lab-x1c",
        "B",
        "Bambu Lab X1C - 3DPrinterDB",
        ["x1c"],
        ids=[g5],
    )
    p05_copy_rows = [
        ("Print technology", "FDM"),
        ("Build volume X", "256 mm"),
        ("Max nozzle temperature", "350 °C"),
        ("Max bed temperature", "110 °C"),
        ("Enclosed chamber", "Yes"),
    ]
    for idx, (dom, price) in enumerate([("shop-p05a.example", 52999), ("shop-p05b.example", 53499), ("shop-p05c.example", 52499)]):
        add_page(
            f"p05_shop{idx}.html",
            make_shop_html(domain=dom, name="Bambu Lab X1C", brand="Bambu Lab", price=price, rows=p05_copy_rows),
            f"https://{dom}/p/bambu-lab-x1c",
            "C",
            f"Bambu Lab X1C - {dom}",
            ["x1c"],
        )
    add_item(
        "t1-bambu-lab-x1c",
        "Bambu Lab X1C",
        {
            "identity": {"mpn": "PF001-P", "gtins": [g5]},
            "fields": {
                "attributes.print_technology": "fdm",
                "attributes.build_volume_x_mm": 256,
                "attributes.build_volume_y_mm": 256,
                "attributes.build_volume_z_mm": 256,
                "attributes.max_nozzle_temp_c": 300,
                "attributes.max_bed_temp_c": 110,
                "attributes.enclosed_chamber": True,
            },
            "forbidden": {"attributes.max_nozzle_temp_c": [350]},
        },
        "Copy-chain across 3 retailers with wrong max_nozzle_temp_c 350 vs official 300 C",
        owners={"shop-p05a.example": "grp05", "shop-p05c.example": "grp05"},
    )

    # ------------------------------------------------------------------
    # 6. MikroTik hAP ax3 — electronics/networking
    # ------------------------------------------------------------------
    g6 = ean13("475222400790")
    add_page(
        "p06_mfr.html",
        make_mfr_html(
            title="hAP ax3 | MikroTik",
            h1="MikroTik hAP ax3",
            brand="MikroTik",
            manufacturer="Mikrotikls SIA",
            mpn="C53UiG+5HPaxD2HPaxD",
            gtin=g6,
            desc="Powerful home access point with Wi-Fi 6 and 2.5G Ethernet port.",
            rows=[
                ("Wi-Fi standard", "Wi-Fi 6"),
                ("Ethernet ports", "5"),
                ("Max speed", "1800 Mbps"),
                ("PoE support", "Yes"),
                ("Weight", "620 g"),
            ],
        ),
        "https://mikrotik.example/product/hap_ax3",
        "A",
        "hAP ax3 | MikroTik",
        ["ax3", "hapax3", "c53uig"],
        ids=["C53UiG+5HPaxD2HPaxD", g6],
    )
    add_page(
        "p06_agg.html",
        make_agg_html(
            title="MikroTik hAP ax3 - NetSpecs",
            h1="MikroTik hAP ax3",
            brand="MikroTik",
            gtin=g6,
            items=[
                ("Wireless standard", "Wi-Fi 6"),
                ("LAN ports", "5"),
                ("Throughput", "1800 Mbps"),
                ("PoE", "Yes"),
                ("Weight", "620 g"),
            ],
        ),
        "https://netspecs.example/mikrotik-hap-ax3",
        "B",
        "MikroTik hAP ax3 - NetSpecs",
        ["ax3", "hapax3"],
        ids=[g6],
    )
    add_page(
        "p06_sibling.html",
        make_sibling_html(
            title="MikroTik hAP ax2 - shop-p06s",
            h1="MikroTik hAP ax2",
            rows=[("Wi-Fi standard", "Wi-Fi 6"), ("Ethernet ports", "5"), ("Max speed", "1200 Mbps"), ("Weight", "490 g")],
        ),
        "https://shop-p06s.example/mikrotik-hap-ax2",
        "C",
        "MikroTik hAP ax2",
        ["ax3", "hapax3"],
    )
    add_item(
        "t1-mikrotik-hap-ax3",
        "MikroTik hAP ax3",
        {
            "identity": {"mpn": "C53UiG+5HPaxD2HPaxD", "gtins": [g6]},
            "fields": {
                "attributes.wifi_standard": "Wi-Fi 6",
                "attributes.ethernet_ports": 5,
                "attributes.max_throughput_mbps": 1800,
                "attributes.poe_support": True,
                "core.weight_g": 620,
            },
            "forbidden": {"attributes.max_throughput_mbps": [1200]},
        },
        "Special MPN with + and sibling hAP ax2 (1200 Mbps forbidden)",
    )

    # ------------------------------------------------------------------
    # 7. Creality Ender-3 V3 — manufacturing/3d_printers
    # ------------------------------------------------------------------
    g7 = ean13("697163640998")
    add_page(
        "p07_mfr.html",
        make_mfr_html(
            title="Ender-3 V3 | Creality Official",
            h1="Creality Ender-3 V3",
            brand="Creality",
            manufacturer="Shenzhen Creality 3D Technology Co., Ltd.",
            mpn="1001020545",
            gtin=g7,
            desc="CoreXZ 3D printer with up to 600 mm/s printing speed.",
            rows=[
                ("Print technology", "FDM"),
                ("Build volume X", "220 mm"),
                ("Build volume Y", "220 mm"),
                ("Build volume Z", "250 mm"),
                ("Max print speed", "600 mm/s"),
                ("Max nozzle temperature", "300 °C"),
                ("Max bed temperature", "110 °C"),
            ],
        ),
        "https://www.creality.example/products/ender-3-v3",
        "A",
        "Ender-3 V3 | Creality",
        ["ender3v3"],
        ids=["1001020545", g7],
    )
    add_page(
        "p07_agg.html",
        make_agg_html(
            title="Creality Ender-3 V3 - 3DPrinterDB",
            h1="Creality Ender-3 V3",
            brand="Creality",
            gtin=g7,
            items=[
                ("Technology", "FDM"),
                ("Build volume X", "220 mm"),
                ("Build volume Y", "220 mm"),
                ("Build volume Z", "250 mm"),
                ("Printing speed", "600 mm/s"),
                ("Max nozzle temperature", "300 °C"),
                ("Max bed temperature", "110 °C"),
            ],
        ),
        "https://3dprinterdb.example/creality-ender-3-v3",
        "B",
        "Creality Ender-3 V3 - 3DPrinterDB",
        ["ender3v3"],
        ids=[g7],
    )
    add_page(
        "p07_sibling.html",
        make_sibling_html(
            title="Creality Ender-3 V3 SE - shop-p07s",
            h1="Creality Ender-3 V3 SE",
            rows=[
                ("Print technology", "FDM"),
                ("Max print speed", "250 mm/s"),
                ("Max nozzle temperature", "260 °C"),
            ],
        ),
        "https://shop-p07s.example/creality-ender-3-v3-se",
        "C",
        "Creality Ender-3 V3 SE",
        ["ender3v3"],
    )
    add_item(
        "t2-creality-ender-3-v3",
        "Creality Ender-3 V3",
        {
            "identity": {"mpn": "1001020545", "gtins": [g7]},
            "fields": {
                "attributes.print_technology": "fdm",
                "attributes.build_volume_x_mm": 220,
                "attributes.build_volume_y_mm": 220,
                "attributes.build_volume_z_mm": 250,
                "attributes.max_print_speed_mms": 600,
                "attributes.max_nozzle_temp_c": 300,
                "attributes.max_bed_temp_c": 110,
            },
            "forbidden": {"attributes.max_print_speed_mms": [250]},
        },
        "Sibling superstring trap: Ender-3 V3 SE (250 mm/s forbidden) vs Ender-3 V3 (600 mm/s)",
    )

    # ------------------------------------------------------------------
    # 8. Bosch GBH 18V-26 Solo — tools/power_tools
    # ------------------------------------------------------------------
    g8 = ean13("316514082143")
    add_page(
        "p08_mfr.html",
        make_mfr_html(
            title="GBH 18V-26 Professional | Bosch Professional",
            h1="Bosch GBH 18V-26 Solo",
            brand="Bosch",
            manufacturer="Robert Bosch Power Tools GmbH",
            mpn="0611909000",
            gtin=g8,
            desc="Cordless rotary hammer. Solo version without battery. Weight: 2.6 kg (excl. battery) / 3.2 kg (with battery).",
            rows=[
                ("Battery voltage", "18 V"),
                ("No-load speed", "980 rpm"),
                ("Weight excl. battery", "2.6 kg"),
                ("Motor type", "Brushless"),
            ],
        ),
        "https://www.bosch-professional.example/gb/en/gbh-18v-26",
        "A",
        "GBH 18V-26 Professional | Bosch",
        ["gbh18v26"],
        ids=["0611909000", g8],
    )
    add_page(
        "p08_agg.html",
        make_agg_html(
            title="Bosch GBH 18V-26 Solo - Icecat",
            h1="Bosch GBH 18V-26 Solo",
            brand="Bosch",
            gtin=g8,
            items=[
                ("Battery voltage", "18 V"),
                ("No-load speed", "980 rpm"),
                ("Weight", "2600 g"),
                ("Motor type", "Brushless"),
            ],
        ),
        "https://icecat.example/en/p/bosch/gbh-18v-26",
        "B",
        "Bosch GBH 18V-26 Solo - Icecat",
        ["gbh18v26"],
        ids=[g8],
    )
    add_page(
        "p08_shop_with_bat.html",
        make_shop_html(
            domain="shop-p08.example",
            name="Bosch GBH 18V-26 (with battery)",
            brand="Bosch",
            price=11999,
            rows=[("Battery voltage", "18 V"), ("Weight", "3.2 kg"), ("No-load speed", "980 rpm")],
        ),
        "https://shop-p08.example/bosch-gbh-18v-26",
        "C",
        "Bosch GBH 18V-26 - shop-p08",
        ["gbh18v26"],
    )
    add_item(
        "t2-bosch-gbh-18v-26",
        "Rotary hammer drill Bosch GBH 18V-26 Solo",
        {
            "identity": {"mpn": "0611909000", "gtins": [g8]},
            "fields": {
                "core.weight_g": 2600,
                "attributes.voltage_v": 18,
                "attributes.no_load_speed_rpm": 980,
                "attributes.motor_type": "brushless",
            },
            "forbidden": {"core.weight_g": [3200]},
        },
        "Multi-context weight: 2.6 kg (excl. battery) vs 3.2 kg (with battery)",
    )

    # ------------------------------------------------------------------
    # 9. Samsung Odyssey G8 G80SD — electronics/monitors
    # ------------------------------------------------------------------
    g9 = ean13("880609551624")
    add_page(
        "p09_mfr.html",
        make_mfr_html(
            title="32-inch Odyssey OLED G8 G80SD Gaming Monitor | Samsung",
            h1="Samsung Odyssey G8 G80SD",
            brand="Samsung",
            manufacturer="Samsung Electronics Co., Ltd.",
            mpn="LS32DG802SUXDU",
            gtin=g9,
            desc="4K UHD 240Hz QD-OLED gaming monitor.",
            rows=[
                ("Screen size", "32 in"),
                ("Resolution", "3840x2160"),
                ("Panel type", "OLED"),
                ("Refresh rate", "240 Hz"),
                ("Response time", "0.03 ms"),
            ],
        ),
        "https://www.samsung.example/monitors/odyssey-oled-g8-g80sd",
        "A",
        "Odyssey OLED G8 G80SD | Samsung",
        ["g8g80sd", "g80sd", "odysseyg8"],
        ids=["LS32DG802SUXDU", g9],
    )
    add_page(
        "p09_agg.html",
        make_agg_html(
            title="Samsung Odyssey G8 G80SD - DisplaySpecs",
            h1="Samsung Odyssey G8 G80SD",
            brand="Samsung",
            gtin=g9,
            items=[
                ("Display size", "32 in"),
                ("Native resolution", "3840x2160"),
                ("Panel technology", "OLED"),
                ("Refresh rate", "240 Hz"),
                ("GTG response time", "0.03 ms"),
            ],
        ),
        "https://displayspecs.example/samsung-g80sd",
        "B",
        "Samsung Odyssey G8 G80SD - DisplaySpecs",
        ["g8g80sd", "g80sd"],
        ids=[g9],
    )
    add_page(
        "p09_sibling.html",
        make_sibling_html(
            title="Samsung Odyssey Neo G8 - shop-p09s",
            h1="Samsung Odyssey Neo G8",
            rows=[("Screen size", "32 in"), ("Resolution", "3840x2160"), ("Panel type", "VA"), ("Refresh rate", "240 Hz")],
        ),
        "https://shop-p09s.example/samsung-odyssey-neo-g8",
        "C",
        "Samsung Odyssey Neo G8",
        ["g8g80sd", "g80sd"],
    )
    add_item(
        "t2-samsung-odyssey-oled-g8",
        "Gaming monitor Samsung Odyssey G8 G80SD",
        {
            "identity": {"mpn": "LS32DG802SUXDU", "gtins": [g9]},
            "fields": {
                "attributes.display_in": 32,
                "attributes.resolution": "3840x2160",
                "attributes.panel_type": "oled",
                "attributes.refresh_rate_hz": 240,
                "attributes.response_time_ms": 0.03,
            },
            "forbidden": {"attributes.panel_type": ["va", "mini_led"]},
        },
        "Sibling trap: Odyssey Neo G8 (VA / Mini-LED) vs Odyssey OLED G8 G80SD (OLED)",
    )

    # ------------------------------------------------------------------
    # 10. Makita DDF484Z (uk) — tools/power_tools
    # ------------------------------------------------------------------
    g10 = ean13("008838182681")
    add_page(
        "p10_mfr.html",
        make_mfr_html(
            title="DDF484Z 18V LXT Brushless Driver-Drill | Makita",
            h1="Makita DDF484Z",
            brand="Makita",
            manufacturer="Makita Corporation",
            mpn="DDF484Z",
            gtin=g10,
            desc="Compact 18V LXT brushless drill-driver, body only (каркас).",
            rows=[
                ("Battery voltage", "18 V"),
                ("Max. torque (hard)", "54 Nm"),
                ("Max. torque (soft)", "30 Nm"),
                ("No-load speed", "2000 rpm"),
                ("Motor type", "Brushless"),
                ("Weight", "1.2 kg"),
            ],
        ),
        "https://www.makita.example/product/ddf484z",
        "A",
        "DDF484Z | Makita",
        ["ddf484z"],
        ids=["DDF484Z", g10],
    )
    add_page(
        "p10_agg.html",
        make_agg_html(
            title="Makita DDF484Z - Icecat",
            h1="Makita DDF484Z",
            brand="Makita",
            gtin=g10,
            items=[
                ("Battery voltage", "18 V"),
                ("Max torque hard", "54 Nm"),
                ("Max torque soft", "30 Nm"),
                ("No-load speed", "2000 rpm"),
                ("Motor type", "Brushless"),
                ("Weight", "1200 g"),
            ],
        ),
        "https://icecat.example/en/p/makita/ddf484z",
        "B",
        "Makita DDF484Z - Icecat",
        ["ddf484z"],
        ids=[g10],
    )
    add_page(
        "p10_sibling.html",
        make_sibling_html(
            title="Makita DDF485Z - shop-p10s",
            h1="Makita DDF485Z",
            rows=[("Battery voltage", "18 V"), ("Max torque", "50 Nm"), ("No-load speed", "1900 rpm"), ("Weight", "1.4 kg")],
        ),
        "https://shop-p10s.example/makita-ddf485z",
        "C",
        "Makita DDF485Z",
        ["ddf484z"],
    )
    add_item(
        "t2-makita-ddf484z-uk",
        "Дриль-шурупокрут Makita DDF484Z каркас",
        {
            "identity": {"mpn": "DDF484Z", "gtins": [g10]},
            "fields": {
                "attributes.voltage_v": 18,
                "attributes.max_torque_hard_nm": 54,
                "attributes.max_torque_soft_nm": 30,
                "attributes.no_load_speed_rpm": 2000,
                "attributes.motor_type": "brushless",
                "core.weight_g": 1200,
            },
            "forbidden": {"attributes.max_torque_hard_nm": [50]},
        },
        "Ukrainian query, sibling DDF485Z (50 Nm forbidden vs 54 Nm)",
    )

    # ------------------------------------------------------------------
    # 11. Fujifilm X-T5 Black — electronics/cameras
    # ------------------------------------------------------------------
    g11 = ean13("454741048595")
    add_page(
        "p11_mfr.html",
        make_mfr_html(
            title="FUJIFILM X-T5 Black Specifications | Fujifilm",
            h1="Fujifilm X-T5 Black",
            brand="Fujifilm",
            manufacturer="FUJIFILM Corporation",
            mpn="16782342",
            gtin=g11,
            desc="40.2MP APS-C mirrorless camera with 5-axis IBIS.",
            rows=[
                ("Sensor format", "APS-C"),
                ("Effective pixels", "40.2 MP"),
                ("Lens mount", "Fujifilm X"),
                ("IBIS", "Yes"),
                ("Weight", "557 g"),
            ],
        ),
        "https://fujifilm-x.example/products/cameras/x-t5",
        "A",
        "Fujifilm X-T5 | Fujifilm",
        ["t5", "xt5"],
        ids=["16782342", g11],
    )
    add_page(
        "p11_agg.html",
        make_agg_html(
            title="Fujifilm X-T5 Black - CameraSpecs",
            h1="Fujifilm X-T5 Black",
            brand="Fujifilm",
            gtin=g11,
            items=[
                ("Sensor format", "APS-C"),
                ("Megapixels", "40.2 MP"),
                ("Lens mount", "Fujifilm X"),
                ("In-body stabilization", "Yes"),
                ("Weight", "557 g"),
            ],
        ),
        "https://cameraspecs.example/fujifilm-x-t5",
        "B",
        "Fujifilm X-T5 Black - CameraSpecs",
        ["t5", "xt5"],
        ids=[g11],
    )
    add_page(
        "p11_sibling.html",
        make_sibling_html(
            title="Fujifilm X-T4 Black - shop-p11s",
            h1="Fujifilm X-T4 Black",
            rows=[("Sensor format", "APS-C"), ("Effective pixels", "26.1 MP"), ("Weight", "607 g")],
        ),
        "https://shop-p11s.example/fujifilm-x-t4",
        "C",
        "Fujifilm X-T4 Black",
        ["t5", "xt5"],
    )
    add_item(
        "t2-fujifilm-x-t5-black",
        "Mirrorless camera Fujifilm X-T5 Black",
        {
            "identity": {"mpn": "16782342", "gtins": [g11]},
            "fields": {
                "attributes.sensor_format": "aps_c",
                "attributes.sensor_mp": 40.2,
                "attributes.lens_mount": "Fujifilm X",
                "attributes.ibis": True,
                "core.weight_g": 557,
            },
            "forbidden": {"attributes.sensor_mp": [26.1]},
        },
        "Sibling trap: X-T4 (26.1 MP forbidden vs 40.2 MP)",
    )

    # ------------------------------------------------------------------
    # 12. Dyson V15 Detect — home/appliances
    # ------------------------------------------------------------------
    g12 = ean13("502515507943")
    add_page(
        "p12_mfr.html",
        make_mfr_html(
            title="Dyson V15 Detect Cordless Vacuum | Dyson",
            h1="Dyson V15 Detect",
            brand="Dyson",
            manufacturer="Dyson Ltd.",
            mpn="446986-01",
            gtin=g12,
            desc="Powerful cordless vacuum cleaner with piezo sensor.",
            rows=[
                ("Rated power", "660 W"),
                ("Capacity", "0.77 L"),
                ("Noise level", "77 dB"),
                ("Cordless", "Yes"),
                ("Weight", "3.1 kg"),
            ],
        ),
        "https://www.dyson.example/vacuum-cleaners/v15-detect",
        "A",
        "Dyson V15 Detect | Dyson",
        ["v15detect"],
        ids=["446986-01", g12],
    )
    add_page(
        "p12_agg.html",
        make_agg_html(
            title="Dyson V15 Detect - HomeSpecs",
            h1="Dyson V15 Detect",
            brand="Dyson",
            gtin=g12,
            items=[
                ("Power consumption", "660 W"),
                ("Volume", "0.77 L"),
                ("Sound level", "77 dB"),
                ("Cordless", "Yes"),
                ("Weight", "3100 g"),
            ],
        ),
        "https://homespecs.example/dyson-v15-detect",
        "B",
        "Dyson V15 Detect - HomeSpecs",
        ["v15detect"],
        ids=[g12],
    )
    add_page(
        "p12_sibling.html",
        make_sibling_html(
            title="Dyson V12 Detect Slim - shop-p12s",
            h1="Dyson V12 Detect Slim",
            rows=[("Rated power", "545 W"), ("Capacity", "0.35 L"), ("Weight", "2.2 kg")],
        ),
        "https://shop-p12s.example/dyson-v12-detect",
        "C",
        "Dyson V12 Detect Slim",
        ["v15detect"],
    )
    add_item(
        "t2-dyson-v15-detect",
        "Vacuum cleaner Dyson V15 Detect",
        {
            "identity": {"mpn": "446986-01", "gtins": [g12]},
            "fields": {
                "attributes.power_consumption_w": 660,
                "attributes.capacity_l": 0.77,
                "attributes.noise_level_db": 77,
                "attributes.cordless": True,
                "core.weight_g": 3100,
            },
            "forbidden": {"attributes.power_consumption_w": [545], "attributes.capacity_l": [0.35]},
        },
        "Sibling trap: V12 Detect (545 W / 0.35 L forbidden vs 660 W / 0.77 L)",
    )

    # ------------------------------------------------------------------
    # 13. Siemens 6ES7214-1AG40-0XB0 — industrial/components
    # ------------------------------------------------------------------
    g13 = ean13("404762340398")
    add_page(
        "p13_mfr.html",
        make_mfr_html(
            title="SIMATIC S7-1200 CPU 1214C DC/DC/DC 6ES7214-1AG40-0XB0 | Siemens",
            h1="Siemens 6ES7214-1AG40-0XB0",
            brand="Siemens",
            manufacturer="Siemens AG",
            mpn="6ES7214-1AG40-0XB0",
            gtin=g13,
            desc="Compact PLC controller, DC/DC/DC, 24 V DC supply voltage.",
            rows=[
                ("Supply voltage", "24 V"),
                ("Degree of protection", "IP20"),
                ("Power loss", "12 W"),
                ("Min operating temperature", "-20 °C"),
                ("Max operating temperature", "60 °C"),
            ],
        ),
        "https://mall.industry.siemens.example/6es7214-1ag40-0xb0",
        "A",
        "Siemens 6ES7214-1AG40-0XB0",
        ["6es72141ag400xb0"],
        ids=["6ES7214-1AG40-0XB0", g13],
    )
    add_pdf(
        "p13_datasheet.pdf",
        [
            "SIMATIC S7-1200 CPU 1214C - 6ES7214-1AG40-0XB0",
            "Technical Datasheet",
            "Supply voltage: 24 V DC",
            "Degree of protection: IP20",
            "Power loss: 12 W",
            "Min operating temperature: -20 C",
            "Max operating temperature: 60 C",
        ],
        "https://support.industry.siemens.example/media/6es7214-1ag40-0xb0-datasheet.pdf",
        "A",
        "Siemens 6ES7214-1AG40-0XB0 datasheet (PDF)",
        ["datasheet", "technicaldata", "specifications"],
        require_all=["6es72141ag400xb0"],
    )
    add_page(
        "p13_agg.html",
        make_agg_html(
            title="Siemens 6ES7214-1AG40-0XB0 - TME",
            h1="Siemens 6ES7214-1AG40-0XB0",
            brand="Siemens",
            gtin=g13,
            items=[
                ("Supply voltage", "24 V"),
                ("IP rating", "IP20"),
                ("Power loss", "12 W"),
                ("Min operating temperature", "-20 °C"),
                ("Max operating temperature", "60 °C"),
            ],
        ),
        "https://tme.example/siemens/6es7214-1ag40-0xb0",
        "B",
        "Siemens 6ES7214-1AG40-0XB0 - TME",
        ["6es72141ag400xb0"],
        ids=[g13],
    )
    add_page(
        "p13_sibling.html",
        make_sibling_html(
            title="Siemens 6ES7214-1BG40-0XB0 AC/DC/Relay - shop-p13s",
            h1="Siemens 6ES7214-1BG40-0XB0",
            rows=[("Supply voltage", "230 V"), ("IP rating", "IP20"), ("Power loss", "14 W")],
        ),
        "https://shop-p13s.example/siemens-6es7214-1bg40-0xb0",
        "C",
        "Siemens 6ES7214-1BG40-0XB0",
        ["6es72141ag400xb0"],
    )
    add_item(
        "t3-siemens-6es7214-1ag40-0xb0",
        "PLC контролер Siemens 6ES7214-1AG40-0XB0",
        {
            "identity": {"mpn": "6ES7214-1AG40-0XB0", "gtins": [g13]},
            "fields": {
                "attributes.supply_voltage_v": 24,
                "attributes.ip_rating": "IP20",
                "attributes.power_consumption_w": 12,
                "attributes.operating_temp_min_c": -20,
                "attributes.operating_temp_max_c": 60,
            },
            "forbidden": {"attributes.supply_voltage_v": [230]},
        },
        "PDF datasheet + sibling 6ES7214-1BG40-0XB0 (230 V forbidden vs 24 V)",
    )

    # ------------------------------------------------------------------
    # 14. Schneider Electric LC1D09P7 — industrial/components
    # ------------------------------------------------------------------
    g14 = ean13("338911034890")
    add_page(
        "p14_mfr.html",
        make_mfr_html(
            title="TeSys Deca contactor LC1D09P7 | Schneider Electric",
            h1="Schneider Electric LC1D09P7",
            brand="Schneider",
            manufacturer="Schneider Electric SE",
            mpn="LC1D09P7",
            gtin=g14,
            desc="3-pole IEC contactor, 9 A, 230 V AC coil.",
            rows=[
                ("Supply voltage", "230 V"),
                ("IP rating", "IP20"),
                ("Min operating temperature", "-5 °C"),
                ("Max operating temperature", "60 °C"),
                ("Weight", "320 g"),
            ],
        ),
        "https://www.se.example/product/LC1D09P7",
        "A",
        "Schneider LC1D09P7",
        ["lc1d09p7"],
        ids=["LC1D09P7", g14],
    )
    add_page(
        "p14_agg.html",
        make_agg_html(
            title="Schneider Electric LC1D09P7 - DigiKey",
            h1="Schneider Electric LC1D09P7",
            brand="Schneider",
            gtin=g14,
            items=[
                ("Supply voltage", "230 V"),
                ("Degree of protection", "IP20"),
                ("Min operating temperature", "-5 °C"),
                ("Max operating temperature", "60 °C"),
                ("Weight", "320 g"),
            ],
        ),
        "https://digikey.example/schneider/lc1d09p7",
        "B",
        "Schneider Electric LC1D09P7 - DigiKey",
        ["lc1d09p7"],
        ids=[g14],
    )
    add_page(
        "p14_shop_w12.html",
        make_shop_html(
            domain="shop-p14a.example",
            name="Schneider Electric LC1D09P7",
            brand="Schneider",
            price=1450,
            rows=[("Supply voltage", "230 V"), ("Warranty", "12 months"), ("Weight", "320 g")],
        ),
        "https://shop-p14a.example/lc1d09p7",
        "C",
        "Schneider Electric LC1D09P7 - shop-p14a",
        ["lc1d09p7"],
    )
    add_page(
        "p14_shop_w18.html",
        make_shop_html(
            domain="shop-p14b.example",
            name="Schneider Electric LC1D09P7",
            brand="Schneider",
            price=1490,
            rows=[("Supply voltage", "230 V"), ("Warranty", "18 months"), ("Weight", "320 g")],
        ),
        "https://shop-p14b.example/lc1d09p7",
        "C",
        "Schneider Electric LC1D09P7 - shop-p14b",
        ["lc1d09p7"],
    )
    add_page(
        "p14_sibling.html",
        make_sibling_html(
            title="Schneider Electric LC1D09B7 - shop-p14s",
            h1="Schneider Electric LC1D09B7",
            rows=[("Supply voltage", "24 V"), ("IP rating", "IP20"), ("Weight", "320 g")],
        ),
        "https://shop-p14s.example/lc1d09b7",
        "C",
        "Schneider Electric LC1D09B7",
        ["lc1d09p7"],
    )
    add_item(
        "t3-schneider-lc1d09p7",
        "Schneider Electric contactor LC1D09P7",
        {
            "identity": {"mpn": "LC1D09P7", "gtins": [g14]},
            "fields": {
                "attributes.supply_voltage_v": 230,
                "attributes.ip_rating": "IP20",
                "attributes.operating_temp_min_c": -5,
                "attributes.operating_temp_max_c": 60,
                "core.weight_g": 320,
            },
            "forbidden": {"attributes.supply_voltage_v": [24]},
            "expected_status": {"core.warranty_months": "conflict"},
        },
        "Sibling LC1D09B7 (24 V forbidden vs 230 V) + warranty conflict 12 vs 18 mo",
    )

    (HERE / "index.json").write_text(json.dumps({"leads": leads}, ensure_ascii=False, indent=2), encoding="utf-8")
    EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_PATH.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in golden) + "\n", encoding="utf-8")
    print(f"built {len(leads)} leads across {len(golden)} golden items -> {HERE / 'index.json'} & {EVAL_PATH}")


if __name__ == "__main__":
    build()
