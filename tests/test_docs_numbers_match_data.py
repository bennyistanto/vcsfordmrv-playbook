"""Drift guard: numbers written into the prose must match the data they describe.

Bundle sizes, layer counts, test counts and stress-test check counts are typed
into README.md, METHODOLOGY_TRADEOFFS.md, AGENTS.md, data/README.md and the
Quarto pages by hand. Every new layer, test or check changes them, and nothing
used to notice when they went stale. Each test below derives the true value
from the source of record and fails, listing file:line, for every stale copy.

Sources of record:
- bundle sizes and layer counts: data/manifest.json and data/aois/*/manifest.json
- test count: the ``def test_*`` functions under tests/ (counted with ``ast``)
- stress-test checks: the twin-track envelopes committed under docs/data/

HANDOFF.md and AUDIT_REPORT.md are dated records, not live claims, so they are
not scanned. Text inside ``${...}`` OJS expressions is computed, so it is safe.
"""

from __future__ import annotations

import ast
import glob
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

PROSE_FILES = sorted(
    [REPO_ROOT / name for name in ("README.md", "METHODOLOGY_TRADEOFFS.md", "AGENTS.md")]
    + [REPO_ROOT / "data" / "README.md"]
    + [
        p
        for p in (REPO_ROOT / "docs").rglob("*.qmd")
        if not any(part.startswith("_") for part in p.relative_to(REPO_ROOT / "docs").parts)
    ]
)

# Words that tie a line to one AOI bundle.
AOI_KEYWORDS = {
    "jambi": ("Jambi", "Muaro", "Batanghari"),
    "kalteng": ("Kalteng", "Pulang Pisau", "Central Kalimantan", "Block C"),
    "kaltim": ("Kaltim", "Berau", "East Kalimantan"),
    "kenya": ("Kenya", "Kwale", "Gazi"),
}
MANIFESTS = {
    "jambi": REPO_ROOT / "data" / "manifest.json",
    "kalteng": REPO_ROOT / "data" / "aois" / "kalteng_wrc_ccb" / "manifest.json",
    "kaltim": REPO_ROOT / "data" / "aois" / "kaltim_jnr_vm0048" / "manifest.json",
    "kenya": REPO_ROOT / "data" / "aois" / "kenya_vm0033_ccb" / "manifest.json",
}

NUM = r"(\d+(?:\.\d+)?)"
MB_RANGE_RE = re.compile(NUM + r"`?\s*[-\u2013]\s*`?" + NUM + r"`?\s?MB\b")
MB_SINGLE_RE = re.compile(r"(?<![\d.\-\u2013])" + NUM + r"`?\s?MB\b")
MB_KEY_RE = re.compile(r"\bmb:\s*" + NUM)  # OJS literals such as {aoi: "Jambi", mb: 31.92}
AOI_PAREN_RE = re.compile(r"\b(Jambi|Kalteng|Kaltim|Kenya)\s*\(" + NUM + r"\)")
LAYER_RE = re.compile(
    r"(?<![\w.,-])`?(\d{1,3})`?\s+(?:[\w`'/,-]+\s+){0,3}?(?:layers|datasets|assets)\b",
    re.IGNORECASE,
)
TEST_COUNT_RE = re.compile(
    r"(?<![\w.-])`?(\d{1,4})`?\s+(?:`?pytest`?\s*)(?:[\w,`-]+\s+){0,8}?tests\b"
    r"|(?<![\w.-])`?(\d{1,4})`?\s+(?:offline\s+|unit\s+|automated\s+)?tests\b"
)


def _manifests() -> dict[str, dict]:
    return {aoi: json.loads(path.read_text(encoding="utf-8")) for aoi, path in MANIFESTS.items()}


def _strip_ojs(line: str) -> str:
    """Drop computed ${...} expressions; their numbers come from data at render time."""
    return re.sub(r"\$\{[^}]*\}", "", line)


def _lines():
    for path in PROSE_FILES:
        if not path.exists():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            yield rel, lineno, _strip_ojs(raw)


def _aois_named(line: str) -> set[str]:
    return {aoi for aoi, words in AOI_KEYWORDS.items() if any(w in line for w in words)}


def _matches_at_shown_precision(shown: str, truth: float) -> bool:
    decimals = len(shown.split(".")[1]) if "." in shown else 0
    return round(truth, decimals) == float(shown)


def _offence(rel: str, lineno: int, shown: str, expected: str, line: str) -> str:
    return f"{rel}:{lineno}: shows {shown}, data says {expected} | {line.strip()[:140]}"


def test_bundle_sizes_in_prose_match_manifests() -> None:
    manifests = _manifests()
    sizes = {aoi: m["total_size_mb"] for aoi, m in manifests.items()}
    total = sum(sizes.values())
    budget = manifests["jambi"]["size_budget_mb"]
    file_sizes = {aoi: [f["size_mb"] for f in m["files"]] for aoi, m in manifests.items()}
    every_file = [s for fs in file_sizes.values() for s in fs]
    lo, hi = min(sizes.values()), max(sizes.values())

    offences: list[str] = []
    for rel, lineno, line in _lines():
        named = _aois_named(line)
        range_spans = []
        for m in MB_RANGE_RE.finditer(line):
            range_spans.append(m.span())
            a, b = float(m.group(1)), float(m.group(2))
            if not (a <= lo and hi <= b):
                offences.append(
                    _offence(rel, lineno, f"{m.group(1)}-{m.group(2)} MB",
                             f"AOI bundles span {lo:.2f}-{hi:.2f} MB", line)
                )

        singles = [
            m for m in MB_SINGLE_RE.finditer(line)
            if not any(s <= m.start() < e for s, e in range_spans)
        ]
        keyed = list(MB_KEY_RE.finditer(line))
        for m in singles + keyed:
            shown = m.group(1)
            if len(named) == 1:
                (aoi,) = named
                allowed = [sizes[aoi], total, budget, *file_sizes[aoi]]
                expected = f"{sizes[aoi]} MB for {aoi} (or total {total:.4f}, budget {budget})"
            else:
                allowed = [*sizes.values(), total, budget, *every_file]
                expected = f"one of the AOI sizes {sorted(sizes.values())}, total {total:.4f} or budget {budget}"
            if not any(_matches_at_shown_precision(shown, v) for v in allowed):
                offences.append(_offence(rel, lineno, f"{shown} MB", expected, line))

        for m in AOI_PAREN_RE.finditer(line):
            aoi, shown = m.group(1).lower(), m.group(2)
            if not _matches_at_shown_precision(shown, sizes[aoi]):
                offences.append(_offence(rel, lineno, f"{m.group(1)} ({shown})", f"{sizes[aoi]} MB", line))

    assert not offences, "Bundle sizes in prose drifted from the manifests:\n" + "\n".join(offences)


# Module 05 states how many inputs it hashes; that is its own count, checked
# against the committed audit manifest rather than the bundle total.
MODULE05_INPUTS_RE = re.compile(
    r"fuses `?(\d+)`? bundled Jambi layers, `?(\d+)`? upstream output files and `?(\d+)`? upstream module reports"
)


def test_layer_counts_in_prose_match_manifests() -> None:
    counts = {aoi: len(m["files"]) for aoi, m in _manifests().items()}
    total = sum(counts.values())
    audit = json.loads((REPO_ROOT / "docs" / "data" / "summary.json").read_text(encoding="utf-8"))["audit_manifest"]
    m05 = (
        sum(d["source_mode"] == "bundled" for d in audit["direct_inputs"]),
        sum(d["source_mode"] == "upstream_output" for d in audit["direct_inputs"]),
        len(audit["upstream_modules"]["report_checksums"]),
    )
    offences: list[str] = []
    for rel, lineno, line in _lines():
        named = _aois_named(line)
        m05_spans = []
        for m in MODULE05_INPUTS_RE.finditer(line):
            m05_spans.append(m.span())
            shown = tuple(int(g) for g in m.groups())
            if shown != m05:
                offences.append(_offence(rel, lineno, str(shown), f"audit manifest {m05} (bundled, upstream outputs, reports)", line))
        for m in LAYER_RE.finditer(line):
            if any(s <= m.start() < e for s, e in m05_spans):
                continue
            shown = int(m.group(1))
            if len(named) == 1:
                (aoi,) = named
                allowed = {counts[aoi], total}
                expected = f"{counts[aoi]} for {aoi} (or {total} across all AOIs)"
            else:
                allowed = {*counts.values(), total}
                expected = f"one of {sorted(counts.values())} per AOI or {total} in total"
            if shown not in allowed:
                offences.append(_offence(rel, lineno, m.group(0).strip(), expected, line))
    assert not offences, "Layer counts in prose drifted from the manifests:\n" + "\n".join(offences)


def _count_test_functions() -> int:
    n = 0
    for path in sorted((REPO_ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                n += 1
    return n


def test_test_count_in_prose_matches_suite() -> None:
    truth = _count_test_functions()
    offences: list[str] = []
    for rel, lineno, line in _lines():
        for m in TEST_COUNT_RE.finditer(line):
            shown = int(m.group(1) or m.group(2))
            if shown != truth:
                offences.append(_offence(rel, lineno, m.group(0).strip(), f"{truth} test functions", line))
    assert not offences, "Test counts in prose drifted from tests/:\n" + "\n".join(offences)


def _stress_test_runs() -> dict[str, list[dict]]:
    """Every executed check list, keyed by run, from the committed site data."""
    summary = json.loads((REPO_ROOT / "docs" / "data" / "summary.json").read_text(encoding="utf-8"))
    runs = {k: v["stress_test"]["checks"] for k, v in summary["modules"].items()}
    for p in sorted(glob.glob(str(REPO_ROOT / "docs" / "data" / "*" / "*summary.json"))):
        envelope = json.loads(Path(p).read_text(encoding="utf-8"))["twin_track"]
        runs[Path(p).parent.name] = envelope["stress_test"]["checks"]
    return runs


def test_check_counts_in_prose_match_stress_test_reports() -> None:
    runs = _stress_test_runs()
    executed = sum(len(c) for c in runs.values())
    ids_by_module: dict[str, set[str]] = {}
    for checks in runs.values():
        for c in checks:
            module = c["check_id"].split("-")[1]  # ST-02-... -> "02"
            ids_by_module.setdefault(module, set()).add(c["check_id"])
    definitions = sum(len(v) for v in ids_by_module.values())
    per_run = {
        "Kenya": len(runs["kenya_vm0033_ccb"]),
        "Jambi Gate 0": len(runs["jambi_vm0033_gate"]),
    }

    offences: list[str] = []
    for rel, lineno, line in _lines():
        for m in re.finditer(r"`?(\d+)`?\s+check definitions", line):
            if int(m.group(1)) != definitions:
                offences.append(_offence(rel, lineno, m.group(0), f"{definitions} distinct check ids", line))
        for m in re.finditer(r"`?(\d+)`?\s+checks executed", line):
            if int(m.group(1)) != executed:
                offences.append(_offence(rel, lineno, m.group(0), f"{executed} executed checks", line))
        for name, n in per_run.items():
            for m in re.finditer(re.escape(name) + r"\s+runs\s+`?(\d+)", line):
                if int(m.group(1)) != n:
                    offences.append(_offence(rel, lineno, m.group(0), f"{n} checks in that run", line))
        # README module table rows: "| **[02 EO Biophysical](...)** | ... | 13 checks: ..."
        row = re.match(r"\|\s*\*\*\[(0[1-8])\b", line)
        if row:
            module = row.group(1)
            for m in re.finditer(r"(?<![\w-])(\d+) checks\b", line):
                truth = len(ids_by_module.get(module, ()))
                if int(m.group(1)) != truth:
                    offences.append(_offence(rel, lineno, m.group(0), f"{truth} check ids for module {module}", line))

    assert not offences, "Check counts in prose drifted from the stress-test reports:\n" + "\n".join(offences)
