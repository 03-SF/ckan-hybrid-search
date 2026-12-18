"""Assignment 4 Q1(b): build the NEW test set (30 cases) for the semantic search module.

None of these queries appears in data/queries.json (Assignment 3). They were written
on 18 Dec 2026 BEFORE V2 existed and before any A4 run. Correct answers come from the
corpus generator: a record is relevant (label 2) when its concept is an accepted
concept of the case and it is public, active and passes the case's filters; label 1
for related concepts (same rule as A3). No-answer cases have no relevant record.

    python data/a4_make_test_set.py      -> data/a4_test_set.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
from generate_corpus import CONCEPTS, eligible_public, matches_filter  # noqa: E402

# (id, category, query, accepted concepts, filters, source / why this answer)
CASES = [
    (
        "A4-C01",
        "common",
        "smoke pollution readings",
        ["air_quality"],
        {},
        "lay wording for particulate monitoring",
    ),
    ("A4-C02", "common", "particle levels in the air", ["air_quality"], {}, "paraphrase of PM2.5/PM10"),
    ("A4-C03", "common", "beach bacteria tests", ["beach_water"], {}, "lay wording for enterococci sampling"),
    ("A4-C04", "common", "bore hole water depth", ["groundwater"], {}, "lay wording for observation bores"),
    ("A4-C05", "common", "river discharge measurements", ["streamflow"], {}, "catalogue term 'discharge'"),
    ("A4-C06", "common", "traffic noise decibels", ["noise"], {}, "mix of catalogue and lay terms"),
    (
        "A4-C07",
        "common",
        "council rubbish collection tonnes",
        ["waste"],
        {},
        "lay wording for kerbside tonnages",
    ),
    (
        "A4-C08",
        "common",
        "carbon dioxide emissions by industry",
        ["ghg"],
        {},
        "paraphrase of CO2-e inventory",
    ),
    ("A4-C09", "common", "wildfire burnt areas", ["bushfire"], {}, "catalogue term 'burnt area'"),
    ("A4-C10", "common", "native plants map", ["vegetation"], {}, "lay wording for EVC mapping"),
    ("A4-C11", "common", "endangered species records", ["species"], {}, "paraphrase of threatened taxa"),
    ("A4-C12", "common", "salt in farm soil", ["soil_salinity"], {}, "lay wording for dryland salinity"),
    ("A4-C13", "common", "daily rain totals", ["rainfall"], {}, "paraphrase of daily precipitation"),
    ("A4-C14", "common", "street tree shade cover", ["canopy"], {}, "lay wording for canopy cover"),
    (
        "A4-C15",
        "common",
        "electricity use statistics",
        ["energy"],
        {},
        "paraphrase of consumption statistics",
    ),
    ("A4-R01", "rare", "airborne grass pollen", ["pollen"], {}, "rare concept, 3 records"),
    ("A4-R02", "rare", "allergy season counts", ["pollen"], {}, "rare concept, indirect wording"),
    ("A4-R03", "rare", "foul odours from industrial premises", ["odour"], {}, "rare concept, 3 records"),
    ("A4-R04", "rare", "smell complaints", ["odour"], {}, "rare concept, lay wording"),
    ("A4-R05", "rare", "plastic particles in estuary mud", ["litter_micro"], {}, "rare concept, 2 records"),
    (
        "A4-R06",
        "rare",
        "litter caught in stormwater traps",
        ["litter_micro"],
        {},
        "rare concept, gross pollutant traps",
    ),
    ("A4-R07", "rare", "ramsar listed wetlands", ["wetlands"], {}, "rare technical term"),
    ("A4-R08", "rare", "pfas contaminated sites", ["contaminated_land"], {}, "rare acronym"),
    (
        "A4-R09",
        "rare",
        "toxic algae in drinking water reservoirs",
        ["algal_bloom"],
        {"organization": "mwu"},
        "filter narrows to one organisation",
    ),
    (
        "A4-R10",
        "rare",
        "shoreline retreat measurements",
        ["coastal_erosion"],
        {"format": "SHP"},
        "filter narrows to one format",
    ),
    (
        "A4-D01",
        "difficult",
        "port phillip bay swimming",
        ["beach_water"],
        {},
        "place-name trap: many non-beach records are titled Port Phillip Bay (A3 error type 1)",
    ),
    (
        "A4-D02",
        "difficult",
        "green energy",
        ["energy", "ghg"],
        {},
        "misleading word 'green' (algae, vegetation); energy or emissions accepted",
    ),
    (
        "A4-D03",
        "difficult",
        "house prices in melbourne",
        [],
        {},
        "no answer; 'Melbourne' appears in many titles (A3 error type 5)",
    ),
    ("A4-D04", "difficult", "volcanic ash fallout", [], {}, "no answer; close to air-quality vocabulary"),
    ("A4-D05", "difficult", "fish stock surveys", [], {}, "no answer; close to water vocabulary"),
]


def qrels(records, concepts, flt):
    related = {r for c in concepts for r in CONCEPTS[c]["related"]} - set(concepts)
    out = {}
    for rec in records:
        if not eligible_public(rec) or (flt and not matches_filter(rec, flt)):
            continue
        if rec["_concept"] in concepts:
            out[rec["id"]] = 2
        elif rec["_concept"] in related:
            out[rec["id"]] = 1
    return out


def main() -> None:
    records = json.loads((ROOT / "data/corpus.json").read_text())
    a3 = {q["text"].lower() for q in json.loads((ROOT / "data/queries.json").read_text())}
    cases = []
    for cid, cat, text, concepts, flt, why in CASES:
        assert text.lower() not in a3, f"{cid} reuses an A3 query"
        cases.append(
            {
                "case_id": cid,
                "category": cat,
                "query": text,
                "accepted_concepts": concepts,
                "filters": flt,
                "source": why,
                "qrels": qrels(records, concepts, flt),
            }
        )
    (ROOT / "data/a4_test_set.json").write_text(json.dumps(cases, indent=1))
    print(len(cases), {c: sum(x["category"] == c for x in cases) for c in ("common", "rare", "difficult")})


if __name__ == "__main__":
    main()
