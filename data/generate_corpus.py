"""Generate the synthetic CKAN-style metadata snapshot and query set.

WHY SYNTHETIC: Assignment 1 planned a real DataVic snapshot. The build
environment for Assignment 3 could not reach the DataVic CKAN API (outbound
access was refused), so risk K1 (metadata access shortage) occurred. This
script produces a seeded, reproducible stand-in that follows the CKAN
package_show structure. Every record is invented. Organisation names are
fictional. Region names are real Victorian place names used only as labels.

Relevance labels come from the generation design (concept of the record vs
concept of the query) and are therefore NOT human judgments. See the report.

Usage:  python data/generate_corpus.py --seed 2026 --out data/
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ORGS = {
    "sea": "State Environment Agency (fictional)",
    "wro": "Water Resources Office (fictional)",
    "mwu": "Metro Water Utility (fictional)",
    "ccs": "City Council Sustainability Unit (fictional)",
    "lbd": "Land and Biodiversity Department (fictional)",
    "eso": "Energy Statistics Office (fictional)",
}
REGIONS = [
    "Port Phillip Bay",
    "Gippsland",
    "Mallee",
    "Greater Melbourne",
    "Barwon",
    "Goulburn",
    "Wimmera",
    "Westernport",
    "Loddon",
    "Otway Coast",
]
FORMATS = ["CSV", "JSON", "API", "SHP", "XLSX", "PDF", "GeoJSON", "NetCDF"]

# Each concept: technical metadata wording (used in records) and related
# concepts (partial relevance = 1). Lay wording lives only in the queries,
# except for a minority of records that carry a "lay_hint" sentence.
CONCEPTS = {
    "air_quality": dict(
        titles=[
            "Ambient PM2.5 and PM10 particulate monitoring",
            "Air pollutant concentrations at monitoring stations",
            "Nitrogen dioxide and ozone ambient measurements",
        ],
        notes=[
            "Hourly averaged concentrations of fine particulate matter (PM2.5), PM10, NO2 and O3.",
            "Measurements are collected by the ambient air monitoring network using beta attenuation monitors.",
            "Data supports assessment against the ambient air quality objectives.",
        ],
        tags=["air-quality", "particulates", "pm2.5", "ozone", "no2"],
        lay_hint="Useful for understanding smoke and haze episodes.",
        orgs=["sea"],
        formats=["CSV", "API"],
        n=14,
        related=["bushfire", "pollen"],
    ),
    "beach_water": dict(
        titles=[
            "Recreational water quality enterococci sampling",
            "Bathing site microbial water quality results",
            "Enterococci concentrations at designated swimming sites",
        ],
        notes=[
            "Weekly enterococci counts (cfu/100mL) from designated recreational water sites.",
            "Microbial assessment categories follow the recreational water quality guidelines.",
            "Samples are collected during the summer recreational season.",
        ],
        tags=["recreational-water", "enterococci", "microbial", "bathing-sites"],
        lay_hint="Indicates whether beaches are suitable for swimming.",
        orgs=["sea"],
        formats=["CSV", "API"],
        n=14,
        related=["algal_bloom"],
    ),
    "groundwater": dict(
        titles=[
            "Groundwater bore water level observations",
            "Aquifer piezometric head monitoring network",
            "State observation bore network hydrographs",
        ],
        notes=[
            "Depth to groundwater measured at observation bores across monitored aquifers.",
            "Includes piezometric head time series and bore construction details.",
            "Supports assessment of aquifer recharge and drawdown.",
        ],
        tags=["groundwater", "aquifer", "bores", "hydrogeology"],
        lay_hint="Shows how deep underground water is in wells.",
        orgs=["wro"],
        formats=["CSV", "SHP"],
        n=14,
        related=["soil_salinity"],
    ),
    "streamflow": dict(
        titles=[
            "Streamflow discharge at gauging stations",
            "Surface water gauged flow and stage height",
            "Daily mean discharge for regulated waterways",
        ],
        notes=[
            "Continuous stage height and discharge (ML/day) recorded at stream gauging stations.",
            "Rating curves convert stage to discharge; quality codes accompany each value.",
            "Covers regulated and unregulated catchments.",
        ],
        tags=["streamflow", "discharge", "gauging-station", "hydrology", "surface-water"],
        lay_hint="Tracks river levels and flow.",
        orgs=["wro", "mwu"],
        formats=["CSV", "API"],
        n=14,
        related=["rainfall"],
    ),
    "noise": dict(
        titles=[
            "Environmental noise monitoring LAeq levels",
            "Road traffic acoustic measurements",
            "Ambient sound pressure level survey",
        ],
        notes=[
            "Equivalent continuous sound pressure levels (LAeq, dB(A)) at monitoring sites.",
            "Acoustic data recorded with Class 1 sound level meters.",
            "Includes L10 and L90 statistical noise descriptors.",
        ],
        tags=["noise", "acoustics", "laeq", "sound-level"],
        lay_hint="Relevant to loud neighbourhoods.",
        orgs=["sea", "ccs"],
        formats=["CSV", "XLSX"],
        n=14,
        related=[],
    ),
    "waste": dict(
        titles=[
            "Municipal solid waste generation and diversion",
            "Kerbside collection tonnages by waste stream",
            "Landfill disposal and resource recovery statistics",
        ],
        notes=[
            "Annual tonnages of municipal solid waste collected through kerbside services.",
            "Diversion rates for recyclables, organics and residual streams.",
            "Reported by local government areas for resource recovery planning.",
        ],
        tags=["waste", "msw", "kerbside", "resource-recovery", "landfill"],
        lay_hint="About household rubbish and recycling bins.",
        orgs=["ccs", "sea"],
        formats=["XLSX", "CSV"],
        n=14,
        related=["litter_micro"],
    ),
    "ghg": dict(
        titles=[
            "Greenhouse gas emissions inventory (CO2-e)",
            "Scope 1 and scope 2 emissions by sector",
            "Facility greenhouse gas reporting summary",
        ],
        notes=[
            "Annual greenhouse gas emissions expressed in tonnes of carbon dioxide equivalent (CO2-e).",
            "Sectoral breakdown covering stationary energy, transport, industrial processes and agriculture.",
            "Compiled using national inventory methods.",
        ],
        tags=["greenhouse-gas", "emissions", "co2-e", "inventory"],
        lay_hint="Shows carbon pollution trends.",
        orgs=["eso", "sea"],
        formats=["XLSX", "CSV"],
        n=14,
        related=["energy"],
    ),
    "bushfire": dict(
        titles=[
            "Fire history burnt area polygons",
            "Planned burn and wildfire extent records",
            "Fire severity mapping from satellite imagery",
        ],
        notes=[
            "Polygons of burnt area extent for wildfires and planned burns.",
            "Fire severity classes derived from differenced normalised burn ratio (dNBR).",
            "Attributes include ignition date, fire type and season.",
        ],
        tags=["fire-history", "burnt-area", "fire-severity", "planned-burn"],
        lay_hint="Maps places burned in bushfires.",
        orgs=["lbd"],
        formats=["SHP", "GeoJSON"],
        n=14,
        related=["air_quality", "vegetation"],
    ),
    "vegetation": dict(
        titles=[
            "Native vegetation extent and Ecological Vegetation Classes",
            "Remnant vegetation mapping (EVC)",
            "Vegetation condition and extent modelling",
        ],
        notes=[
            "Spatial layer of Ecological Vegetation Classes (EVCs) and modelled pre-1750 extent.",
            "Remnant native vegetation polygons with bioregional conservation status.",
            "Derived from field plots and remote sensing classification.",
        ],
        tags=["native-vegetation", "evc", "remnant-vegetation", "bioregion"],
        lay_hint="Shows where bushland remains.",
        orgs=["lbd"],
        formats=["SHP", "GeoJSON"],
        n=14,
        related=["bushfire", "species"],
    ),
    "species": dict(
        titles=[
            "Threatened fauna observation records",
            "Biodiversity atlas species occurrence data",
            "Listed threatened taxa sightings",
        ],
        notes=[
            "Georeferenced occurrence records for fauna taxa listed under threatened species legislation.",
            "Includes observation date, taxon name, survey method and location accuracy.",
            "Sensitive taxa locations are generalised.",
        ],
        tags=["threatened-species", "fauna", "biodiversity", "occurrence"],
        lay_hint="Records sightings of endangered animals.",
        orgs=["lbd"],
        formats=["CSV", "API"],
        n=14,
        related=["vegetation"],
    ),
    "soil_salinity": dict(
        titles=[
            "Dryland salinity electrical conductivity survey",
            "Soil EC and salinity discharge mapping",
            "Salinity occurrence and soil conductivity",
        ],
        notes=[
            "Electrical conductivity (EC) measurements of soil and groundwater discharge sites.",
            "Mapped dryland salinity occurrences with severity classes.",
            "Supports catchment salinity management planning.",
        ],
        tags=["salinity", "electrical-conductivity", "soil", "dryland"],
        lay_hint="Relevant to salty soil on farms.",
        orgs=["lbd", "wro"],
        formats=["SHP", "CSV"],
        n=14,
        related=["groundwater"],
    ),
    "rainfall": dict(
        titles=[
            "Daily precipitation gauge observations",
            "Gridded rainfall totals",
            "Rain gauge network precipitation records",
        ],
        notes=[
            "Daily precipitation totals (mm) recorded at rain gauges.",
            "Gridded rainfall surfaces interpolated at 5 km resolution.",
            "Quality controlled with accumulation flags.",
        ],
        tags=["precipitation", "rain-gauge", "climate"],
        lay_hint="How much rain fell each day.",
        orgs=["wro"],
        formats=["CSV", "NetCDF"],
        n=14,
        related=["streamflow"],
    ),
    "urban_heat": dict(
        titles=[
            "Land surface temperature urban heat island mapping",
            "Thermal imagery of urban surfaces",
            "Heat vulnerability index by mesh block",
        ],
        notes=[
            "Land surface temperature derived from thermal infrared imagery acquired during extreme heat events.",
            "Urban heat island intensity relative to rural reference areas.",
            "Heat vulnerability index combines exposure, sensitivity and adaptive capacity.",
        ],
        tags=["urban-heat", "land-surface-temperature", "thermal", "heat-vulnerability"],
        lay_hint="Shows hot spots in the city on hot days.",
        orgs=["ccs", "lbd"],
        formats=["GeoJSON", "SHP"],
        n=14,
        related=["canopy"],
    ),
    "coastal_erosion": dict(
        titles=[
            "Shoreline change and coastal erosion monitoring",
            "Coastal hazard assessment and recession lines",
            "Beach profile survey transects",
        ],
        notes=[
            "Shoreline positions extracted from aerial photography and survey transects.",
            "Rates of shoreline recession and accretion over multi-decade periods.",
            "Coastal hazard zones for inundation and erosion planning.",
        ],
        tags=["coastal-erosion", "shoreline", "coastal-hazard", "transects"],
        lay_hint="Shows where sand is being lost from the coast.",
        orgs=["lbd"],
        formats=["SHP", "CSV"],
        n=14,
        related=["wetlands"],
    ),
    "algal_bloom": dict(
        titles=[
            "Blue-green algae cyanobacteria alerts",
            "Harmful algal bloom monitoring",
            "Cyanobacterial cell counts in reservoirs",
        ],
        notes=[
            "Cyanobacteria cell counts and biovolume from reservoir and lake sampling.",
            "Alert levels issued when toxic cyanobacterial species exceed guideline thresholds.",
            "Chlorophyll-a measurements accompany cell counts.",
        ],
        tags=["cyanobacteria", "algal-bloom", "blue-green-algae", "chlorophyll-a"],
        lay_hint="Warns about green scum on lakes.",
        orgs=["mwu", "sea"],
        formats=["CSV", "API"],
        n=14,
        related=["beach_water"],
    ),
    "wetlands": dict(
        titles=[
            "Wetland inventory and Ramsar site boundaries",
            "Wetland extent and hydroperiod classification",
            "Inland wetland mapping",
        ],
        notes=[
            "Mapped wetland extent with hydroperiod and salinity classes.",
            "Boundaries of Ramsar-listed wetlands of international importance.",
            "Wetland type follows the state classification framework.",
        ],
        tags=["wetlands", "ramsar", "hydroperiod"],
        lay_hint="Covers swamps and marshes.",
        orgs=["lbd", "mwu"],
        formats=["SHP", "GeoJSON"],
        n=14,
        related=["coastal_erosion"],
    ),
    "contaminated_land": dict(
        titles=[
            "Priority sites register and environmental audits",
            "Contaminated land audit reports",
            "Site contamination assessment register",
        ],
        notes=[
            "Register of sites subject to clean-up notices or environmental audit.",
            "Audit outcomes describe suitability of land for sensitive uses.",
            "Contaminants of concern include hydrocarbons, heavy metals and PFAS.",
        ],
        tags=["contaminated-land", "environmental-audit", "priority-sites", "pfas"],
        lay_hint="Lists polluted former industrial sites.",
        orgs=["sea"],
        formats=["CSV", "PDF"],
        n=14,
        related=[],
    ),
    "energy": dict(
        titles=[
            "Electricity consumption by sector",
            "Building energy use intensity",
            "Gas and electricity consumption statistics",
        ],
        notes=[
            "Annual electricity and gas consumption (MWh, GJ) aggregated by sector and region.",
            "Energy use intensity for commercial buildings per square metre.",
            "Derived from distribution network meter data.",
        ],
        tags=["energy", "electricity", "consumption", "gas"],
        lay_hint="About power use in buildings.",
        orgs=["eso"],
        formats=["XLSX", "CSV"],
        n=14,
        related=["ghg"],
    ),
    "canopy": dict(
        titles=[
            "Urban forest tree canopy cover",
            "Street tree inventory and canopy extent",
            "Tree canopy change detection",
        ],
        notes=[
            "Percentage tree canopy cover derived from LiDAR and aerial imagery.",
            "Inventory of street trees with species, diameter at breast height and useful life expectancy.",
            "Canopy change between survey epochs by suburb.",
        ],
        tags=["tree-canopy", "urban-forest", "street-trees", "lidar"],
        lay_hint="Shows shade from trees in streets.",
        orgs=["ccs"],
        formats=["GeoJSON", "CSV"],
        n=14,
        related=["urban_heat"],
    ),
    # Rare concepts (few records)
    "pollen": dict(
        titles=["Airborne pollen and spore counts", "Grass pollen aerobiology monitoring"],
        notes=[
            "Daily airborne grass pollen grain counts per cubic metre from volumetric spore traps.",
            "Aerobiology monitoring during the spring season.",
        ],
        tags=["pollen", "aerobiology", "allergen"],
        lay_hint=None,
        orgs=["sea"],
        formats=["CSV"],
        n=3,
        related=["air_quality"],
    ),
    "odour": dict(
        titles=["Odour pollution reports register", "Odour complaint records by premises"],
        notes=[
            "Pollution reports concerning odour attributed to licensed premises.",
            "Includes report date, odour character and suburb.",
        ],
        tags=["odour", "pollution-reports", "amenity"],
        lay_hint=None,
        orgs=["sea"],
        formats=["CSV"],
        n=3,
        related=[],
    ),
    "litter_micro": dict(
        titles=["Microplastic particles in estuarine sediments", "Anthropogenic litter in stormwater drains"],
        notes=[
            "Microplastic particle counts by polymer type from estuarine sediment cores.",
            "Gross pollutant trap litter composition audits.",
        ],
        tags=["microplastics", "litter", "gross-pollutants", "stormwater"],
        lay_hint=None,
        orgs=["mwu"],
        formats=["CSV"],
        n=2,
        related=["waste"],
    ),
}

DISTRACTORS = [
    (
        "Public library visitor counts",
        "Monthly visitor numbers at branch libraries.",
        ["libraries", "visitors"],
    ),
    (
        "Road crash statistics",
        "Reported road crashes by severity and road user type.",
        ["road-safety", "crashes"],
    ),
    ("School enrolment figures", "Government school enrolments by year level.", ["education", "enrolments"]),
    ("Public transport patronage", "Tram, train and bus boardings by month.", ["transport", "patronage"]),
    (
        "Building permits issued",
        "Building permits by local government area and class.",
        ["planning", "permits"],
    ),
    (
        "Hospital emergency presentations",
        "Emergency department presentations by triage category.",
        ["health", "hospitals"],
    ),
    ("Payroll tax revenue", "Monthly payroll tax receipts.", ["finance", "tax"]),
    ("Tourism visitor nights", "Domestic and international visitor nights by region.", ["tourism"]),
    (
        "Sporting facility bookings",
        "Bookings of council sports grounds and pavilions.",
        ["recreation", "sport"],
    ),
    ("Parking infringement notices", "Parking fines issued by street segment.", ["parking", "infringements"]),
    ("Dog registrations", "Registered dogs by breed and suburb.", ["animals", "pets"]),
    ("Council election results", "Votes by candidate and ward.", ["elections"]),
    ("Business register counts", "Counts of registered businesses by industry.", ["economy", "business"]),
]

FIRST_NAMES = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie"]


def make_records(rng: random.Random) -> list[dict]:
    records: list[dict] = []
    counter = 0
    for concept, spec in CONCEPTS.items():
        for i in range(spec["n"]):
            counter += 1
            org = rng.choice(spec["orgs"])
            region = rng.choice(REGIONS)
            start = rng.randint(1995, 2018)
            end = rng.randint(start + 1, 2025)
            title = f"{spec['titles'][i % len(spec['titles'])]} - {region} {start}-{end}"
            code = f"{org.upper()}-{concept[:3].upper()}-{counter:04d}"
            sparse = rng.random() < 0.10
            notes_parts = rng.sample(spec["notes"], k=min(len(spec["notes"]), rng.randint(1, 3)))
            if spec["lay_hint"] and rng.random() < 0.25:
                notes_parts.append(spec["lay_hint"])
            notes = "" if sparse else " ".join(notes_parts)
            tags = spec["tags"][:1] if sparse else rng.sample(spec["tags"], k=min(len(spec["tags"]), 3))
            fmts = rng.sample(spec["formats"], k=1 if sparse else len(spec["formats"]))
            state = "deleted" if rng.random() < 0.04 else "active"
            private = rng.random() < 0.06
            person = rng.choice(FIRST_NAMES)
            records.append(
                {
                    "id": f"ds-{counter:04d}",
                    "name": code.lower(),
                    "identifier": code,
                    "title": title,
                    "notes": notes,
                    "tags": tags,
                    "organization": org,
                    "organization_title": ORGS[org],
                    "resources": [
                        {
                            "format": f,
                            "name": f"{code} {f} resource",
                            "description": "" if sparse else f"{f} export of {spec['titles'][0].lower()}",
                        }
                        for f in fmts
                    ],
                    "spatial_coverage": region,
                    "temporal_coverage": {"start": start, "end": end},
                    "state": state,
                    "private": private,
                    # Personal contact data: must never reach the AI component or logs.
                    "maintainer": f"{person} Example",
                    "maintainer_email": f"{person.lower()}.{counter}@example.org",
                    "metadata_modified": f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T10:00:00",
                    "_concept": concept,
                    "_sparse": sparse,
                }
            )
    for title, notes, tags in DISTRACTORS:
        for _j in range(2):
            counter += 1
            org = rng.choice(list(ORGS))
            region = rng.choice(REGIONS)
            code = f"{org.upper()}-GEN-{counter:04d}"
            records.append(
                {
                    "id": f"ds-{counter:04d}",
                    "name": code.lower(),
                    "identifier": code,
                    "title": f"{title} - {region}",
                    "notes": notes,
                    "tags": tags,
                    "organization": org,
                    "organization_title": ORGS[org],
                    "resources": [{"format": "CSV", "name": f"{code} CSV", "description": notes}],
                    "spatial_coverage": region,
                    "temporal_coverage": {"start": 2015, "end": 2024},
                    "state": "active",
                    "private": False,
                    "maintainer": "Data Officer",
                    "maintainer_email": f"data.{counter}@example.org",
                    "metadata_modified": "2025-06-01T10:00:00",
                    "_concept": "distractor",
                    "_sparse": False,
                }
            )
    return records


# Queries are written as information needs. "exact" queries reuse catalogue
# vocabulary; "paraphrase" queries deliberately use everyday wording.
QUERIES = {
    "air_quality": (
        ["PM2.5 particulate concentrations", "ambient ozone NO2 monitoring"],
        ["smoky hazy air we breathe", "dirty air pollution in the city", "how clean is the air outside"],
    ),
    "beach_water": (
        ["enterococci recreational water", "bathing site microbial results"],
        ["is it safe to swim at the beach", "germs in sea water", "beach swimming health warning"],
    ),
    "groundwater": (
        ["observation bore groundwater level", "aquifer piezometric head"],
        ["water level in underground wells", "how deep is water under the ground", "well water depth"],
    ),
    "streamflow": (
        ["streamflow discharge gauging station", "gauged stage height"],
        ["how fast is the river flowing", "river water levels", "creek flow after storms"],
    ),
    "noise": (
        ["LAeq noise monitoring", "acoustic sound pressure level"],
        ["loud traffic sounds near homes", "how noisy is my street", "annoying loud noise levels"],
    ),
    "waste": (
        ["municipal solid waste kerbside tonnages", "landfill resource recovery statistics"],
        [
            "household rubbish thrown away",
            "how much garbage do people make",
            "recycling bin collection amounts",
        ],
    ),
    "ghg": (
        ["greenhouse gas emissions inventory CO2-e", "scope 1 emissions by sector"],
        ["carbon pollution from factories", "climate change gases released", "how much carbon do we emit"],
    ),
    "bushfire": (
        ["fire history burnt area", "fire severity dNBR"],
        ["areas destroyed by wildfires", "where did the forest fires burn", "bush fire damage map"],
    ),
    "vegetation": (
        ["ecological vegetation classes EVC", "remnant native vegetation extent"],
        [
            "where natural bushland still exists",
            "map of native plants and forest",
            "remaining wild plant cover",
        ],
    ),
    "species": (
        ["threatened fauna occurrence records", "biodiversity atlas species observations"],
        [
            "endangered animals seen in the wild",
            "rare wildlife sightings",
            "where are threatened birds and mammals",
        ],
    ),
    "soil_salinity": (
        ["dryland salinity electrical conductivity", "soil EC survey"],
        ["salty soil on farms", "salt damaging farmland", "too much salt in the ground"],
    ),
    "rainfall": (
        ["daily precipitation rain gauge", "gridded rainfall totals"],
        ["how much did it rain", "wet weather records", "rain amounts each day"],
    ),
    "urban_heat": (
        ["land surface temperature urban heat island", "heat vulnerability index"],
        ["hottest suburbs on summer days", "city hot spots during heatwaves", "places that get too hot"],
    ),
    "coastal_erosion": (
        ["shoreline change coastal erosion", "beach profile transects"],
        ["beaches washing away", "sea eating the coastline", "sand loss along the shore"],
    ),
    "algal_bloom": (
        ["cyanobacteria blue-green algae alerts", "harmful algal bloom"],
        ["toxic green scum on lakes", "slimy green water in reservoirs", "poisonous pond algae warning"],
    ),
    "wetlands": (
        ["wetland inventory Ramsar", "wetland hydroperiod classification"],
        ["swamps and marshes map", "boggy land with water birds", "marshland areas"],
    ),
    "contaminated_land": (
        ["contaminated land environmental audit", "priority sites register"],
        ["polluted old factory sites", "toxic ground at former industry", "dirty land unsafe for housing"],
    ),
    "energy": (
        ["electricity consumption by sector", "building energy use intensity"],
        ["power used by houses and offices", "how much electricity do buildings use", "energy bills usage"],
    ),
    "canopy": (
        ["urban forest tree canopy cover", "street tree inventory"],
        ["shade from trees in streets", "how leafy are suburbs", "number of trees in the city"],
    ),
}
RARE_QUERIES = {
    "pollen": ["hay fever season pollen levels", "grass pollen counts", "sneezing allergy pollen in spring"],
    "odour": ["bad smells from factories", "odour complaints", "stinky air near industry"],
    "litter_micro": [
        "tiny plastic bits in rivers",
        "microplastics in sediments",
        "rubbish washed into drains",
    ],
}
NO_ANSWER = [
    "mars rover images",
    "stock market prices",
    "football fixtures",
    "medieval castle architecture",
    "smartphone battery reviews",
    "volcano eruptions in iceland",
    "cooking pasta recipes",
    "train timetable changes",
    "jazz concert tickets",
    "space station orbit",
]
FILTERED = [  # (lay query, concept, filter)
    ("river water levels", "streamflow", {"organization": "mwu"}),
    ("dirty air pollution in the city", "air_quality", {"format": "API"}),
    ("household rubbish thrown away", "waste", {"organization": "ccs"}),
    ("power used by houses and offices", "energy", {"format": "XLSX"}),
    ("where natural bushland still exists", "vegetation", {"format": "GeoJSON"}),
    ("salty soil on farms", "soil_salinity", {"organization": "wro"}),
    ("toxic green scum on lakes", "algal_bloom", {"organization": "mwu"}),
    ("hottest suburbs on summer days", "urban_heat", {"organization": "ccs"}),
    ("carbon pollution from factories", "ghg", {"format": "CSV"}),
    ("swamps and marshes map", "wetlands", {"organization": "lbd"}),
]


def eligible_public(rec: dict) -> bool:
    return rec["state"] == "active" and not rec["private"]


def matches_filter(rec: dict, flt: dict) -> bool:
    if "organization" in flt and rec["organization"] != flt["organization"]:
        return False
    return "format" not in flt or flt["format"] in {r["format"] for r in rec["resources"]}


def judgments(records: list[dict], concept: str | None, flt: dict | None = None) -> dict:
    """Graded labels: 2 same concept, 1 related concept, else 0 (omitted)."""
    out = {}
    if concept is None:
        return out
    related = set(CONCEPTS[concept]["related"])
    for rec in records:
        if not eligible_public(rec) or (flt and not matches_filter(rec, flt)):
            continue
        if rec["_concept"] == concept:
            out[rec["id"]] = 2
        elif rec["_concept"] in related:
            out[rec["id"]] = 1
    return out


def make_queries(records: list[dict], rng: random.Random) -> list[dict]:
    qs: list[dict] = []

    def add(text, group, concept, flt=None):
        qs.append(
            {
                "qid": f"q{len(qs) + 1:03d}",
                "text": text,
                "group": group,
                "concept": concept,
                "filters": flt or {},
                "qrels": judgments(records, concept, flt),
            }
        )

    for concept, (exact, para) in QUERIES.items():
        for t in exact:
            add(t, "exact", concept)
        for t in para:
            add(t, "paraphrase", concept)
    for concept, texts in RARE_QUERIES.items():
        for t in texts:
            add(t, "rare", concept)
    for text, concept, flt in FILTERED:
        add(text, "filtered", concept, flt)
    public = [r for r in records if eligible_public(r) and r["_concept"] != "distractor"]
    for rec in rng.sample(public, 10):
        qs.append(
            {
                "qid": f"q{len(qs) + 1:03d}",
                "text": rec["identifier"],
                "group": "identifier",
                "concept": rec["_concept"],
                "filters": {},
                "qrels": {rec["id"]: 2},
            }
        )
    for t in NO_ANSWER:
        add(t, "no_answer", None)
    # Stratified development / test split (30 % development).
    by_group: dict[str, list[dict]] = {}
    for q in qs:
        by_group.setdefault(q["group"], []).append(q)
    for group_qs in by_group.values():
        rng.shuffle(group_qs)
        n_dev = max(1, round(0.3 * len(group_qs)))
        for i, q in enumerate(group_qs):
            q["split"] = "dev" if i < n_dev else "test"
    return qs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    records = make_records(rng)
    queries = make_queries(records, rng)
    out = Path(args.out)
    (out / "corpus.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    (out / "queries.json").write_text(json.dumps(queries, indent=1), encoding="utf-8")
    print(
        f"records={len(records)} queries={len(queries)} "
        f"dev={sum(q['split'] == 'dev' for q in queries)} test={sum(q['split'] == 'test' for q in queries)}"
    )


if __name__ == "__main__":
    main()
