"""Deterministic synthetic corpus + 200-query benchmark.

Why synthetic: a benchmark needs *known* ground truth. Here every fact is generated, so
every gold span, answer and image value is exact, adversarial cases are constructed on
purpose, and anyone can regenerate the identical benchmark with the same seed.
Bring your own corpus by writing a ``benchmark.jsonl`` in the same schema (see
``evaluation/benchmark.py``).

Query mix (200):
  factoid_text 40 | exact_id 20 | table_lookup 20 | multi_doc 25 | visual_chart 25
  visual_screenshot 20 | adversarial_version 15 | ambiguous 15 | unanswerable 20
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from documind.evaluation.benchmark import Query, save_benchmark

FILLER = [
    "Requests are submitted through the internal portal and routed to the line manager for review.",
    "Exceptions must be documented and approved before they take effect.",
    "The owner of this document reviews it on a regular schedule and publishes any changes to the intranet.",
    "Employees are expected to keep their records accurate and up to date at all times.",
    "Questions about this section should be directed to the relevant support team.",
    "Audit teams may sample these records to confirm that the process is being followed.",
    "Where a local regulation is stricter, the stricter rule applies.",
    "Managers are responsible for communicating these expectations to new team members.",
    "Training materials covering this topic are available in the learning library.",
    "Any deviation from the standard process should be reported as soon as it is noticed.",
    "Changes take effect on the first working day after publication unless stated otherwise.",
    "Contractors and temporary staff follow the same process as permanent employees.",
    "Supporting forms and templates are stored alongside the main documentation.",
    "Failure to follow the process may lead to follow-up from the compliance team.",
    "The responsible team keeps a log of decisions so that they can be explained later.",
    "Teams should plan ahead and avoid last-minute requests wherever possible.",
    "Feedback on the process is welcome and is reviewed during each planning cycle.",
    "Sensitive information must be handled according to the data classification guidelines.",
    "This guidance applies across all regions unless a regional addendum says otherwise.",
    "Escalations follow the standard chain of command and are tracked until resolved.",
]

SERIES = {
    "Aurora": ["X200", "S60", "M10"],
    "Borealis": ["S50", "T75", "M20"],
    "Cinder": ["X200", "T80", "M30"],
    "Drift": ["S50", "S90", "M40"],
}
AMBIGUOUS_CODES = ["X200", "S50"]  # each shared by two series
SPEC_HEADER = "| Model | Battery (h) | Weight (kg) | Price (USD) | Warranty (months) |"
ATTRS = {
    "battery": ("Battery (h)", ["What is the battery life of the {p}?", "How many hours does the {p} last on a full charge?", "{p} battery runtime in hours?"]),
    "weight": ("Weight (kg)", ["How heavy is the {p}, in kilograms?", "What does the {p} weigh?"]),
    "price": ("Price (USD)", ["How much does the {p} cost in USD?", "What is the list price of the {p}?"]),
    "warranty": ("Warranty (months)", ["How long is the warranty on the {p}, in months?", "For how many months is the {p} covered under warranty?"]),
}
AMB_PHRASE = {"battery": "battery life", "weight": "weight", "price": "price", "warranty": "warranty period in months"}

POLICIES = [
    ("remote_work", "Remote Work Policy", "Employees may work remotely up to {v} days per week.", (2, 3),
     ["What is the current limit on remote work days per week?", "Under the latest policy, how many days a week can staff work remotely?", "How many remote days per week are allowed as of 2025?"]),
    ("meal_expense", "Travel Meal Expense Policy", "The daily meal allowance during business travel is {v} USD.", (55, 70),
     ["What is the current daily meal allowance for business travel, in USD?", "Under the latest travel expense policy, how much can an employee claim for meals per day?", "How many US dollars per day is the meal allowance on business trips as of 2025?"]),
    ("device_refresh", "Device Refresh Policy", "Company laptops are replaced every {v} months.", (48, 36),
     ["How often are company laptops replaced under the current device policy, in months?", "What is the latest laptop replacement cycle in months?", "As of 2025, after how many months does a laptop get replaced?"]),
    ("pto_carryover", "Paid Time Off Policy", "Employees may carry over up to {v} unused vacation days into the next year.", (5, 10),
     ["How many unused vacation days can currently be carried over into the next year?", "Under the latest time off policy, what is the carryover limit in days?", "As of 2025, how many vacation days may an employee roll over?"]),
    ("oncall", "On-Call Compensation Policy", "Engineers receive an on-call stipend of {v} USD per week of duty.", (150, 200),
     ["What is the current weekly on-call stipend in USD?", "Under the latest compensation policy, how much do engineers receive per on-call week?", "As of 2025, how many dollars is the stipend for a week of on-call duty?"]),
]

SYSTEMS = ["billing", "inventory", "analytics", "payroll", "ticketing", "logging", "search", "mailer"]
FAMILIES = [
    ("Backups", "{Sys} data is backed up every {n} hours.", (2, 12),
     ["How frequently is the {sys} system backed up, in hours?", "How often does the {sys} backup job run, in hours?"]),
    ("Access reviews", "Access to {Sys} is reviewed by the system owner every {n} days.", (30, 120),
     ["How often is access to {sys} reviewed, in days?", "Every how many days do owners audit permissions on {sys}?"]),
    ("Support", "Critical tickets for {Sys} receive a first response within {n} minutes.", (10, 60),
     ["How quickly must critical {sys} tickets receive a first response, in minutes?", "What is the initial response time target in minutes for urgent {sys} issues?"]),
    ("Retention", "Logs from {Sys} are retained for {n} months before deletion.", (3, 24),
     ["How long are {sys} logs kept, in months?", "After how many months are {sys} logs purged?"]),
    ("Credentials", "API keys for {Sys} must be rotated every {n} days.", (30, 180),
     ["How often do {sys} API keys need to be rotated, in days?", "What is the rotation period in days for {sys} credentials?"]),
]

RUNBOOKS = ["gateway", "ingest", "billing", "search"]
ERR_TITLES = ["upstream timeout", "queue overflow", "stale cache", "certificate expired", "disk pressure",
              "connection reset", "schema mismatch", "rate limit exceeded", "lock contention", "replica lag"]
SVC_ROLES = ["ingest-worker", "cache-node", "api-proxy", "scheduler", "indexer", "mailer-relay", "auth-broker"]

REGIONS = ["NA", "EMEA", "APAC", "LATAM"]
CHART_QUARTERS = ["Q1 FY25", "Q2 FY25", "Q3 FY25", "Q4 FY25", "Q4 FY24"]
SCREENS = ["gateway", "scheduler", "notifier", "vault", "exporter"]
SCREEN_LABELS = [
    ("Request timeout (s)", "request timeout, in seconds", lambda r: str(r.choice([15, 30, 45, 60, 90, 120]))),
    ("Max retries", "maximum number of retries", lambda r: str(r.choice([2, 3, 4, 5, 6, 8]))),
    ("Region", "configured region", lambda r: r.choice(["eu-west-2", "us-east-1", "ap-south-1", "eu-central-1", "us-west-2"])),
    ("Log level", "log level", lambda r: r.choice(["DEBUG", "INFO", "WARN", "ERROR"])),
]


# ------------------------------------------------------------------------------ helpers
def _para(rng: random.Random, key: str | None = None) -> str:
    before = rng.sample(FILLER, rng.randint(1, 2))
    after = rng.sample(FILLER, rng.randint(1, 2))
    parts = before + ([key] if key else []) + after
    return " ".join(parts)


def _font(size: int):
    return ImageFont.load_default(size=size)


def _render_chart(path: Path, title: str, values: dict[str, float], desc: str = "bar chart of revenue by region") -> None:
    W, H = 900, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 24), title, fill="black", font=_font(30))
    base_y, top_y = H - 90, 110
    mx = max(values.values())
    n = len(values)
    bw, gap = 140, (W - 80 - 140 * n) // max(n - 1, 1)
    for i, (r, v) in enumerate(values.items()):
        x = 40 + i * (bw + gap)
        h = int((base_y - top_y) * v / mx)
        d.rectangle([x, base_y - h, x + bw, base_y], fill=(40, 90, 180))
        d.text((x + 10, base_y - h - 40), f"{v:.1f}", fill="black", font=_font(30))
        d.text((x + 10, base_y + 14), r, fill="black", font=_font(30))
    d.line([30, base_y, W - 30, base_y], fill="black", width=3)
    img.save(path)
    Path(str(path) + ".desc.txt").write_text(desc, encoding="utf-8")


def _render_screen(path: Path, title: str, rows: list[tuple[str, str]]) -> None:
    W, H = 960, 140 + 80 * len(rows)
    img = Image.new("RGB", (W, H), (245, 245, 245))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 70], fill=(30, 40, 60))
    d.text((30, 18), title, fill="white", font=_font(32))
    for i, (label, value) in enumerate(rows):
        y = 100 + i * 80
        d.text((40, y + 8), label, fill="black", font=_font(30))
        d.rectangle([600, y, 920, y + 56], fill="white", outline=(90, 90, 90), width=3)
        d.text((616, y + 8), value, fill="black", font=_font(30))
    img.save(path)
    Path(str(path) + ".desc.txt").write_text("software settings screen with fields", encoding="utf-8")


def _num_answer(x) -> list[list[str]]:
    if isinstance(x, float):
        s = f"{x:.1f}"
        return [[s, s[:-2]]] if s.endswith(".0") else [[s]]
    return [[str(x)]]


class _Builder:
    def __init__(self, out: Path, seed: int):
        self.root = out / "corpus"
        self.rng = random.Random(seed)
        self.queries: list[Query] = []
        for sub in ("catalogs", "policies", "services", "runbooks", "reports", "guides", "notes", "figures"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def write(self, rel: str, lines: list[str]) -> None:
        (self.root / rel).write_text("\n\n".join(lines) + "\n", encoding="utf-8")

    def add(self, type_: str, question: str, evidence: list[dict], answer: dict | None, meta: dict | None = None) -> None:
        self.queries.append(Query(f"q{len(self.queries) + 1:04d}", type_, question, bool(evidence), evidence, answer, meta=meta or {}))


# ------------------------------------------------------------------------------ generation
def generate(out_dir: str | Path, seed: int = 7, n_notes: int = 40) -> dict:
    out = Path(out_dir)
    b = _Builder(out, seed)
    rng = b.rng

    # ---- catalogs (table_lookup, multi_doc, ambiguous, unanswerable) ---------------------
    products: list[dict] = []
    for series, codes in SERIES.items():
        rows, doc = [], f"catalogs/catalog_{series.lower()}.md"
        for code in codes:
            while True:
                p = dict(series=series, code=code, name=f"{series} {code}", doc=doc,
                         battery=rng.randint(8, 40), weight=round(rng.uniform(0.8, 3.5), 1),
                         price=rng.randint(199, 1299), warranty=rng.choice([12, 24, 36]))
                # products sharing a model code must differ on every attribute, otherwise the
                # "ambiguous" queries about them would be vacuous
                twins = [q for q in products if q["code"] == code]
                if not any(p[a] == q[a] for q in twins for a in ATTRS):
                    break
            p["row"] = f"| {p['name']} | {p['battery']} | {p['weight']:.1f} | {p['price']} | {p['warranty']} |"
            products.append(p)
            rows.append(p["row"])
        table = "\n".join([SPEC_HEADER, "|---|---|---|---|---|"] + rows)
        b.write(doc, [
            f"# {series} Series Catalog",
            _para(rng),
            "## Specifications",
            table,
            "## Compatibility",
            _para(rng),
            "## Support",
            _para(rng),
        ])

    def item(p):
        return {"doc": p["doc"], "kind": "text", "quotes": [SPEC_HEADER, p["row"]]}

    def val(p, attr):
        return p[attr]

    # table_lookup (20)
    combos = [(p, a) for p in products for a in ATTRS]
    rng.shuffle(combos)
    for p, a in combos[:20]:
        q = rng.choice(ATTRS[a][1]).format(p=p["name"])
        b.add("table_lookup", q, [item(p)], {"kind": "groups", "groups": _num_answer(val(p, a))}, {"product": p["name"], "attr": a})

    # multi_doc (25): 7 price_sum, 6 battery_diff, 6 weight_sum, 6 warranty_diff
    def pair():
        while True:
            a, c = rng.sample(products, 2)
            if a["series"] != c["series"]:
                return a, c

    used = set()
    plan = [("price_sum", 7), ("battery_diff", 6), ("weight_sum", 6), ("warranty_diff", 6)]
    for kind, n in plan:
        k = 0
        while k < n:
            a, c = pair()
            if (kind, a["name"], c["name"]) in used or (kind, c["name"], a["name"]) in used:
                continue
            if kind == "battery_diff" and a["battery"] == c["battery"]:
                continue
            if kind == "warranty_diff" and a["warranty"] == c["warranty"]:
                continue
            if kind == "battery_diff" and a["battery"] < c["battery"]:
                a, c = c, a
            if kind == "warranty_diff" and a["warranty"] < c["warranty"]:
                a, c = c, a
            used.add((kind, a["name"], c["name"]))
            if kind == "price_sum":
                q, ans = f"What is the combined price of the {a['name']} and the {c['name']}, in USD?", a["price"] + c["price"]
            elif kind == "battery_diff":
                q, ans = f"How many more hours of battery does the {a['name']} have than the {c['name']}?", a["battery"] - c["battery"]
            elif kind == "weight_sum":
                q, ans = f"What is the combined weight of the {a['name']} and the {c['name']} in kilograms?", round(a["weight"] + c["weight"], 1)
            else:
                q, ans = f"How many more months of warranty does the {a['name']} have than the {c['name']}?", a["warranty"] - c["warranty"]
            b.add("multi_doc", q, [item(a), item(c)], {"kind": "groups", "groups": _num_answer(ans), "computed": True})
            k += 1

    # ambiguous (15)
    amb = []
    for code in AMBIGUOUS_CODES:
        pair_ = [p for p in products if p["code"] == code]
        for attr in ATTRS:
            for t in range(2):
                amb.append((code, attr, pair_, t))
    rng.shuffle(amb)
    for code, attr, pair_, t in amb[:15]:
        phrase = AMB_PHRASE[attr]
        q = [f"What is the {phrase} of the {code}?", f"Tell me the {phrase} for the {code} model."][t]
        cands = [{"name": p["name"], "groups": _num_answer(val(p, attr))} for p in pair_]
        b.add("ambiguous", q, [item(p) for p in pair_], {"kind": "ambiguous", "candidates": cands})

    # unanswerable near-miss on products (5) + far (5)
    missing = ["IP rating", "screen size", "operating temperature range", "processor model", "number of USB ports"]
    for attr_name, p in zip(missing, rng.sample(products, 5)):
        b.add("unanswerable", f"What is the {attr_name} of the {p['name']}?", [], None)
    for nm, attr in zip(["Eclipse Z900", "Nimbus Q15", "Vertex R77", "Zephyr L12", "Quartz P33"], ["battery", "price", "weight", "warranty", "battery"]):
        b.add("unanswerable", rng.choice(ATTRS[attr][1]).format(p=nm), [], None)

    # ---- policies (adversarial_version 15) ------------------------------------------------
    for slug, title, tmpl, (v1, v2), qs in POLICIES:
        for ver, v in ((1, v1), (2, v2)):
            key = tmpl.format(v=v)
            when = ("This version took effect in January 2023." if ver == 1
                    else "This version took effect in March 2025 and supersedes Version 1.")
            doc = f"policies/{slug}_v{ver}.md"
            b.write(doc, [
                f"# {title} (Version {ver})", when,
                "## Overview", _para(rng),
                "## Rules", _para(rng, key),
                "## Exceptions", _para(rng),
                "## Review process", _para(rng),
            ])
            if ver == 2:
                for q in qs:
                    b.add("adversarial_version", q, [{"doc": doc, "kind": "text", "quotes": [key]}],
                          {"kind": "groups", "groups": _num_answer(v)}, {"slug": slug})
    for topic in ["sabbatical leave", "parental leave", "relocation assistance"]:
        b.add("unanswerable", f"What is the company policy on {topic}?", [], None)

    # ---- service guides (factoid_text 40) ---------------------------------------------------
    for sys_ in SYSTEMS:
        doc = f"services/{sys_}_operations.md"
        lines = [f"# {sys_.capitalize()} Service Operations Guide", _para(rng)]
        for fam, tmpl, (lo, hi), qs in FAMILIES:
            n = rng.randint(lo, hi)
            key = tmpl.format(Sys=sys_.capitalize(), n=n)
            lines += [f"## {fam}", _para(rng, key)]
            b.add("factoid_text", rng.choice(qs).format(sys=sys_), [{"doc": doc, "kind": "text", "quotes": [key]}],
                  {"kind": "groups", "groups": _num_answer(n)}, {"family": fam, "sys": sys_})
        b.write(doc, lines)

    # ---- runbooks (exact_id 20) --------------------------------------------------------------
    codes = rng.sample(range(4401, 4480), 20)
    svc_used: set[str] = set()
    all_codes: list[tuple[str, str]] = []
    ci = 0
    for rb in RUNBOOKS:
        doc = f"runbooks/runbook_{rb}.md"
        lines = [f"# {rb.capitalize()} Runbook", _para(rng)]
        for _ in range(5):
            code = f"ERR-{codes[ci]}"
            ci += 1
            while True:
                svc = f"{rng.choice(SVC_ROLES)}-{rng.randint(2, 19)}"
                if svc not in svc_used:
                    svc_used.add(svc)
                    break
            queue = f"q-{rng.randint(20, 99)}"
            key = f"Action: restart the {svc} service and clear queue {queue}."
            lines += [f"## {code} {rng.choice(ERR_TITLES)}",
                      f"Symptom: operators see repeated failures on the {rb} path. {key} Escalate to the platform team if the error persists."]
            q = rng.choice([f"Which service needs to be restarted to resolve {code}?", f"What is the fix for {code}?", f"How do I resolve error {code}?"])
            b.add("exact_id", q, [{"doc": doc, "kind": "text", "quotes": [key]}], {"kind": "groups", "groups": [[svc]]})
            all_codes.append((code, doc))
        b.write(doc, lines)
    for code in ["ERR-4912", "ERR-4955", "ERR-4987", "ERR-4930"]:
        b.add("unanswerable", rng.choice([f"What is the fix for {code}?", f"How do I resolve error {code}?"]), [], None)

    # ---- quarterly reports with charts (visual_chart 25) -----------------------------------
    for qtr in CHART_QUARTERS:
        slug = qtr.lower().replace(" ", "_")
        img_name = f"revenue_{slug}.png"
        vals = {r: round(rng.uniform(2.0, 20.0), 1) for r in REGIONS}
        while len(set(vals.values())) < len(vals):
            vals = {r: round(rng.uniform(2.0, 20.0), 1) for r in REGIONS}
        _render_chart(b.root / "figures" / img_name, f"Revenue by Region - {qtr} (USD M)", vals)
        doc = f"reports/qbr_{slug}.md"
        b.write(doc, [
            f"# Quarterly Business Review {qtr}",
            "## Executive summary",
            "Revenue performance varied across regions during the quarter, and leadership asked each region to share its outlook. " + rng.choice(FILLER),
            "## Revenue by region",
            f"![Figure 1. Revenue by region, {qtr}](../figures/{img_name})",
            "## Risks and outlook", _para(rng),
        ])
        ev = lambda needs: [{"doc": doc, "kind": "image", "image": img_name, "needs": needs}]
        allv = [[r, f"{v:.1f}"] for r, v in vals.items()]  # label/value pairs must stay associated
        hi = max(vals, key=vals.get)
        lo = min(vals, key=vals.get)
        b.add("visual_chart", f"Which region had the highest revenue in {qtr}?", ev(allv), {"kind": "groups", "groups": [[hi]]})
        b.add("visual_chart", f"Which region had the lowest revenue in {qtr}?", ev(allv), {"kind": "groups", "groups": [[lo]]})
        for r in rng.sample(REGIONS, 3):
            b.add("visual_chart", rng.choice([f"What was {r} revenue in {qtr}, in USD millions?", f"How much revenue did {r} generate in {qtr}?"]),
                  ev([[r, f"{vals[r]:.1f}"]]), {"kind": "groups", "groups": _num_answer(vals[r])})
    for region, qtr in zip(["Antarctica", "Oceania", "Greenland"], ["Q2 FY25", "Q3 FY25", "Q4 FY24"]):
        b.add("unanswerable", f"What was {region} revenue in {qtr}?", [], None)

    # ---- settings screenshots (visual_screenshot 20) ------------------------------------------
    for sc in SCREENS:
        img_name = f"ui_{sc}_settings.png"
        rows = [(lab, gen(rng)) for lab, _, gen in SCREEN_LABELS]
        rows.append(("Enable TLS", "ON"))
        _render_screen(b.root / "figures" / img_name, f"{sc.capitalize()} Settings", rows)
        doc = f"guides/setup_{sc}.md"
        b.write(doc, [
            f"# {sc.capitalize()} Setup Guide", _para(rng),
            "## Configuration", f"Open the settings page of the {sc} service to review its configuration. " + rng.choice(FILLER),
            f"![Screenshot of the {sc.capitalize()} settings page](../figures/{img_name})",
            "## Next steps", _para(rng),
        ])
        for (lab, qlab, _), (_, value) in zip(SCREEN_LABELS, rows):
            b.add("visual_screenshot", f"In the {sc.capitalize()} settings screenshot, what is the {qlab}?",
                  [{"doc": doc, "kind": "image", "image": img_name, "needs": [[lab.split(" (")[0], value]]}],
                  {"kind": "groups", "groups": [[value]]})

    # ---- distractor notes: mention real entities, contain no answers ----------------------------
    names = [p["name"] for p in products]
    templates = [
        "The team reviewed the launch plan for the {p} and agreed to revisit packaging next month.",
        "Several people asked whether the {pol} will be updated; no decision was recorded.",
        "The {s} service was discussed briefly and an owner was assigned to follow up.",
        "{c} appeared again in staging and a ticket was opened for the platform team.",
        "Sales raised a question about the {p} and the {p2}; marketing will prepare a comparison.",
        "The {s} dashboard needs a refresh and the analytics group will schedule time for it.",
        "Nobody had updates on the {pol} this week.",
        "Leadership asked for a summary of regional performance, to be shared at the next review.",
    ]
    pol_names = [t.lower() for _, t, *_ in POLICIES]
    for i in range(n_notes):
        lines = [f"# Meeting Notes {i + 1:02d}"]
        for _ in range(rng.randint(3, 5)):
            t = rng.choice(templates)
            lines.append(t.format(p=rng.choice(names), p2=rng.choice(names), pol=rng.choice(pol_names),
                                  s=rng.choice(SYSTEMS), c=rng.choice(all_codes)[0]))
        b.write(f"notes/meeting_notes_{i + 1:02d}.md", lines)

    # ---- splits + save -------------------------------------------------------------------------
    by_type: dict[str, list[Query]] = {}
    for q in b.queries:
        by_type.setdefault(q.type, []).append(q)
    for qs in by_type.values():
        rng.shuffle(qs)
        for i, q in enumerate(qs):
            q.split = "dev" if i < round(0.4 * len(qs)) else "test"
    save_benchmark(b.queries, out / "benchmark.jsonl")
    meta = {"seed": seed, "n_queries": len(b.queries), "n_docs": sum(1 for _ in b.root.rglob("*.md")), "n_images": sum(1 for _ in b.root.glob("figures/*.png"))}
    (out / "synth_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
