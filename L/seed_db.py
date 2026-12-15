"""Normalize karnataka_schemes.json and seed verified records + structured eligibility rules into SQLite."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from L.db import DB_PATH, init_db, get_connection

ROOT_DIR = Path(__file__).resolve().parent.parent
SOURCE_JSON = ROOT_DIR / "karnataka_schemes" / "karnataka_schemes.json"
DATE_FETCHED = "2026-11-27"
KARNATAKA_HELPLINE = (
    "Karnataka Citizen Helpline: 1902 | Grievance Portal: https://ipgrs.karnataka.gov.in"
)

# Verified official portal URLs and structured eligibility / application metadata for all 22 schemes.
SCHEME_METADATA: dict[str, dict[str, Any]] = {
    "airavata": {
        "category": "Self-Employment & Transport",
        "official_url": "https://sevasindhu.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 21,
            "max_annual_income": 500000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC", "ST"],
            "occupations": ["Driver", "Unemployed", "Self-Employed", "Daily Wage Worker"],
            "notes": "For SC/ST youth in Karnataka with a valid driving license and cab badge.",
        },
        "extra_form_fields": ["Driving License Number", "Cab Badge Number", "Caste Certificate RD Number", "Bank Account / IFSC"],
    },
    "bys": {
        "category": "Girl Child & Family Welfare",
        "official_url": "https://blakshmi.kar.nic.in/",
        "eligibility_rules": {
            "max_age": 18,
            "max_annual_income": 150000,
            "sex": ["Female"],
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "requires_bpl": True,
            "notes": "For girl children (up to 2 per BPL family) born after 31 March 2006.",
        },
        "extra_form_fields": ["BPL Ration Card Number", "Child Birth Certificate Number", "Parent/Guardian Name", "Bank Account / IFSC"],
    },
    "dlbe": {
        "category": "Business & Entrepreneurship",
        "official_url": "https://kmdconline.karnataka.gov.in/Portal/home",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 55,
            "max_annual_income": 1500000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["Minority"],
            "occupations": ["Self-Employed", "Business", "Entrepreneur", "Unemployed"],
            "notes": "For Karnataka State Religious Minority Communities (Muslim, Christian, Sikh, Buddhist, Jain); property mortgage required.",
        },
        "extra_form_fields": ["Minority / Caste Certificate RD Number", "Business Project Report Details", "Property Document / RTC Number", "Bank Account / IFSC"],
    },
    "gks": {
        "category": "Agriculture & Irrigation",
        "official_url": "https://kmdconline.karnataka.gov.in/Portal/home",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 55,
            "max_annual_income": 96000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["Minority"],
            "occupations": ["Farmer"],
            "notes": "For small/marginal farmers from Karnataka religious minority communities owning 1 to 5 acres of dry land.",
        },
        "extra_form_fields": ["RTC / Pahani Survey Number", "Small/Marginal Farmer Certificate", "Minority Certificate RD Number", "Bank Account / IFSC"],
    },
    "idcm": {
        "category": "Marriage & Social Welfare",
        "official_url": "https://sw.kar.nic.in/swincentive/dvds/DVDSRegistrationForm.aspx",
        "eligibility_rules": {
            "min_age": 18,
            "max_annual_income": 500000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC"],
            "notes": "For SC community couples where a spouse is a Devadasi child; apply within 18 months of marriage.",
        },
        "extra_form_fields": ["Caste Certificate RD Number", "Income Certificate RD Number", "Marriage Registration Number", "Devadasi Registration Certificate"],
    },
    "iscwr": {
        "category": "Marriage & Social Welfare",
        "official_url": "https://sw.kar.nic.in/swincentive/WRM/WRMRegistrationForm.aspx",
        "eligibility_rules": {
            "min_age": 18,
            "sex": ["Female"],
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC"],
            "notes": "No income limit; for remarried SC widows in Karnataka applying within 1 year of marriage.",
        },
        "extra_form_fields": ["Caste Certificate RD Number", "Marriage Registration Certificate", "Previous Spouse Death Certificate", "Bank Account / IFSC"],
    },
    "iftsm": {
        "category": "Marriage & Social Welfare",
        "official_url": "https://sw.kar.nic.in/swincentive/dvds/DVDSRegistrationForm.aspx",
        "eligibility_rules": {
            "min_age": 18,
            "max_annual_income": 200000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC"],
            "notes": "For SC couples opting for a simple marriage; apply within 1 year of marriage.",
        },
        "extra_form_fields": ["Caste Certificate RD Number", "Income Certificate RD Number", "Marriage Registration Certificate", "Joint Bank Account / IFSC"],
    },
    "karpy": {
        "category": "Agriculture & Forestry",
        "official_url": "https://landrecords.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 18,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "occupations": ["Farmer"],
            "notes": "Open to farmers across all communities in Karnataka holding Pahani (RTC) land records; apply offline at nearest Range Forest Office before May.",
        },
        "extra_form_fields": ["Pahani / RTC Land Record Number", "Seedling Species & Quantity", "Nearest Range Forest Office", "Bank Account / IFSC"],
    },
    "kapy": {
        "category": "Agriculture & Forestry",
        "official_url": "https://landrecords.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 18,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "occupations": ["Farmer"],
            "notes": "Open to Karnataka farmers of all communities with Pahani (RTC) land records; Rs. 125 incentive per surviving seedling over 3 years.",
        },
        "extra_form_fields": ["Pahani / RTC Land Record Number", "Seedling Species & Quantity", "Nearest Range Forest Office", "Bank Account / IFSC"],
    },
    "madilu": {
        "category": "Skill Development & Rural Livelihoods",
        "official_url": "https://rdpr.karnataka.gov.in/",
        "eligibility_rules": {
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "occupations": ["Farmer", "Self-Employed", "Daily Wage Worker", "Unemployed", "Homemaker", "Artisan"],
            "notes": "For rural residents seeking skill development, training, and micro-enterprise support.",
        },
        "extra_form_fields": ["Rural Residence / Ration Card Proof", "Skill / Enterprise Area of Interest", "Nearest Rural Development Office"],
    },
    "nsy": {
        "category": "Weaver & Artisan Support",
        "official_url": "https://sevasindhu.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 18,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "occupations": ["Weaver", "Artisan", "Self-Employed"],
            "notes": "For Karnataka handloom/powerloom weavers and textile workers registered via Seva Sindhu.",
        },
        "extra_form_fields": ["Weaver / Loom Registration Details", "Ration Card Number", "Residence Certificate", "Bank Account / IFSC"],
    },
    "pdos": {
        "category": "Education & Scholarship",
        "official_url": "https://sw.kar.nic.in/foreignstudies/WebPages/newScheme.aspx",
        "eligibility_rules": {
            "max_age": 35,
            "max_annual_income": 1500000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC", "ST"],
            "requires_non_working": True,
            "occupations": ["Student", "Unemployed", "Not Working"],
            "study_levels": ["12th / PUC", "Graduate", "Postgraduate"],
            "notes": "For SC/ST students from Karnataka admitted to full-time UG (age <= 21) or PG/PhD (age <= 35) programs abroad.",
        },
        "extra_form_fields": ["Passport Number", "Caste Certificate RD Number", "University Offer Letter", "GRE/GMAT/TOEFL/IELTS Score"],
    },
    "prerana": {
        "category": "Women Empowerment & Micro-Credit",
        "official_url": "https://adcl.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 21,
            "max_annual_income": 200000,
            "sex": ["Female"],
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC", "ST"],
            "occupations": ["Self-Employed", "Homemaker", "Unemployed", "Daily Wage Worker", "Artisan"],
            "notes": "For SC/ST women members of a Self Help Group (SHG) in Karnataka; income <= 1.5L (rural) or <= 2L (urban).",
        },
        "extra_form_fields": ["Self Help Group (SHG) Name", "Caste Certificate RD Number", "Income Certificate RD Number", "SHG Joint Bank Account"],
    },
    "samruddhischeme": {
        "category": "Business & Entrepreneurship",
        "official_url": "https://sw.kar.nic.in/",
        "eligibility_rules": {
            "min_age": 21,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC"],
            "study_levels": ["10th / High School", "12th / PUC", "Graduate", "Postgraduate"],
            "occupations": ["Self-Employed", "Business", "Entrepreneur", "Unemployed", "Daily Wage Worker"],
            "notes": "For SC community youth in Karnataka who have passed SSLC (10th) to start retail/franchise outlets with up to Rs. 10 lakh subsidy.",
        },
        "extra_form_fields": ["SSLC Marks Card / Roll Number", "Caste Certificate RD Number", "Preferred Franchise / Business Sector", "Shop / Rental Agreement"],
    },
    "ses": {
        "category": "Business & Self-Employment",
        "official_url": "https://kmdconline.karnataka.gov.in/Portal/home",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 55,
            "max_annual_income": 103000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["Minority"],
            "occupations": ["Self-Employed", "Business", "Artisan", "Unemployed"],
            "notes": "For Karnataka religious minority entrepreneurs; family income <= Rs. 81,000 (rural) or <= Rs. 1,03,000 (urban).",
        },
        "extra_form_fields": ["Minority / Caste Certificate RD Number", "Income Certificate RD Number", "Industry / Service Project Report", "Bank Account / IFSC"],
    },
    "sss": {
        "category": "Artisan & Skill Loan",
        "official_url": "https://kmdconline.karnataka.gov.in/Portal/home",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 55,
            "max_annual_income": 350000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["Minority"],
            "occupations": ["Artisan", "Self-Employed", "Daily Wage Worker", "Unemployed"],
            "notes": "For Karnataka religious minority artisans/entrepreneurs; Rs. 50,000 loan at 4% interest with 50% back-end subsidy.",
        },
        "extra_form_fields": ["Minority / Caste Certificate RD Number", "Income Certificate RD Number", "Artisan / Trade Skill Details", "Bank Account / IFSC"],
    },
    "slg": {
        "category": "Education & Legal Practice",
        "official_url": "https://sw.kar.nic.in/swincentive/LAW/LAWHome.aspx",
        "eligibility_rules": {
            "min_age": 21,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC", "ST"],
            "study_levels": ["Graduate", "Postgraduate"],
            "occupations": ["Student", "Unemployed", "Not Working", "Self-Employed"],
            "notes": "For SC/ST law graduates in Karnataka training under senior advocates.",
        },
        "extra_form_fields": ["LLB Degree Certificate", "Bar Council Enrollment Number", "Caste Certificate RD Number", "Senior Advocate Certificate"],
    },
    "subsidy-scheme-for-taxi": {
        "category": "Self-Employment & Transport",
        "official_url": "https://kmdconline.karnataka.gov.in/Portal/home",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 55,
            "max_annual_income": 450000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["Minority"],
            "occupations": ["Driver", "Unemployed", "Self-Employed"],
            "notes": "For Karnataka religious minority applicants with valid driving license; 33% vehicle subsidy up to Rs. 2.5 lakh.",
        },
        "extra_form_fields": ["Driving License Number", "Vehicle Quotation Details", "Minority / Caste Certificate RD Number", "Bank Account / IFSC"],
    },
    "thayi-bhagya": {
        "category": "Maternal & Child Health",
        "official_url": "https://hfw.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 49,
            "max_annual_income": 150000,
            "sex": ["Female"],
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "requires_bpl": True,
            "notes": "Cashless institutional delivery for pregnant women from BPL families (first 2 live deliveries) in covered districts.",
        },
        "extra_form_fields": ["ANC Registration Number", "BPL Ration Card Number", "Domicile / Residence Proof", "Delivery Number (1st or 2nd)"],
    },
    "us": {
        "category": "Women Empowerment & Business",
        "official_url": "https://kswdc.karnataka.gov.in/",
        "eligibility_rules": {
            "min_age": 18,
            "max_age": 55,
            "max_annual_income": 200000,
            "sex": ["Female"],
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "occupations": ["Self-Employed", "Business", "Homemaker", "Unemployed", "Artisan"],
            "notes": "For women entrepreneurs in Karnataka (loan up to Rs. 3 lakh with 30%-50% subsidy; no income cap for widows/disabled).",
        },
        "extra_form_fields": ["Business Activity / Project Report", "Income Certificate RD Number", "Machinery / Equipment Quotation", "Bank Account / IFSC"],
    },
    "unnati": {
        "category": "Startups & Innovation",
        "official_url": "https://sw.kar.nic.in/",
        "eligibility_rules": {
            "min_age": 18,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["SC", "ST"],
            "occupations": ["Self-Employed", "Business", "Entrepreneur", "Student", "Unemployed"],
            "notes": "Seed funding up to Rs. 50 lakh for SC/ST-led startups or social-impact tech startups registered in Karnataka.",
        },
        "extra_form_fields": ["Startup Registration / Incorporation Number", "Caste Certificate (for SC/ST founder)", "Pitch Deck / Innovation Summary", "Company PAN"],
    },
    "vfas": {
        "category": "Education & Scholarship",
        "official_url": "https://ssp.postmatric.karnataka.gov.in/",
        "eligibility_rules": {
            "max_age": 35,
            "max_annual_income": 250000,
            "states": ["Karnataka"],
            "nationality": ["Indian"],
            "categories": ["OBC", "Backward Classes"],
            "requires_non_working": True,
            "occupations": ["Student", "Not Working", "Unemployed"],
            "study_levels": ["12th / PUC", "Graduate", "Postgraduate"],
            "notes": "Rs. 1,500/month food & accommodation stipend (10 months) for Backward Classes post-matric students not in govt hostels.",
        },
        "extra_form_fields": ["SSP Student ID", "College / Course Name", "Previous Year Marks %", "Caste & Income Certificate RD Number", "Bank Account / IFSC"],
    },
}

MOJIBAKE_MAP = {
    "\ufeff": "",
    "ï»¿": "",
    "\u200b": "",
    "â€‹": "",
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€": '"',
    "â€“": "-",
    "â€”": "-",
    "â‚¹": "Rs. ",
    "â— ": "• ",
    "â—": "• ",
}


def clean_text(text: str) -> str:
    """Fix PDF extraction mojibake and excess whitespace."""
    if not text:
        return ""
    for bad, good in MOJIBAKE_MAP.items():
        text = text.replace(bad, good)
    # Restore spacing where headings/sentences were concatenated in PDF text
    text = re.sub(r"([a-z0-9\)])(Step\s*\d+\s*[:.])", r"\1\n\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_steps(app_process: str, fallback_text: str, official_url: str) -> list[str]:
    """Turn raw application_process prose into numbered citizen-friendly steps."""
    source = app_process or fallback_text
    source = clean_text(source)
    # Remove leading "OnlineOffline" / "Online" / "Offline" tags
    source = re.sub(r"^(OnlineOffline|OfflineOnline|Online|Offline)\s*", "", source, flags=re.I)
    source = re.sub(r"^Application\s*Process\s*", "", source, flags=re.I)

    parts = re.split(r"(?:Step\s*0?\d+\s*[:.]?\s*)", source, flags=re.I)
    steps = [p.strip(" .-:") for p in parts if len(p.strip(" .-:")) > 10]
    if not steps and source:
        steps = [s.strip() for s in re.split(r"(?<=[.!?])\s+", source) if len(s.strip()) > 12][:6]

    if not steps:
        steps = [
            f"Visit the official portal ({official_url}) or your nearest Karnataka Gram One / Seva Sindhu center.",
            "Keep your Aadhaar, residence proof, income/caste certificates, and bank passbook ready.",
            "Fill in the application form carefully, upload supporting documents, and save the acknowledgement receipt.",
        ]
    return steps[:8]


def extract_documents(docs_raw: str, full_text: str) -> list[str]:
    """Parse documents list cleanly without garbled concatenation."""
    raw = docs_raw or ""
    if not raw and "Documents Required" in full_text:
        raw = full_text.split("Documents Required", 1)[1].split("Frequently Asked", 1)[0]
    for bad, good in MOJIBAKE_MAP.items():
        raw = raw.replace(bad, good)
    raw = re.sub(r"^List of (?:the )?required documents\s*", "", raw, flags=re.I)
    raw = re.sub(r"^Documents Required(?: While Applying)?\s*", "", raw, flags=re.I)
    raw = raw.split("Frequently Asked Questions")[0]
    # Split on newlines, numbered bullets, or CamelCase transitions
    raw = re.sub(r"(?<=[a-z\)])(?=[A-Z])", "\n", raw)
    raw = re.sub(r"\d+\)\s*", "\n", raw)
    chunks = [re.sub(r"\s+", " ", c).strip(" .•-,") for c in re.split(r"[\n;]+", raw)]
    docs = [c for c in chunks if 3 <= len(c) <= 120]
    if not docs:
        docs = [
            "Aadhaar Card (Address / Identity Proof)",
            "Karnataka Residence / Domicile Proof",
            "Income Certificate",
            "Caste / Category Certificate (if applicable)",
            "Bank Passbook Copy",
            "Passport-size Photograph",
        ]
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for d in docs:
        key = d.lower()
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique[:12]


def _clean_record(raw: dict[str, Any]) -> dict[str, Any]:
    slug = raw["slug"]
    meta = SCHEME_METADATA[slug]
    official_url = meta["official_url"]
    fallback_url = f"https://www.myscheme.gov.in/schemes/{slug}"

    details = clean_text(raw.get("details", ""))
    benefits = clean_text(raw.get("benefits", ""))
    eligibility = clean_text(raw.get("eligibility", ""))
    exclusions = clean_text(raw.get("exclusions", ""))
    app_process = clean_text(raw.get("application_process", ""))
    docs_required = clean_text(raw.get("documents_required", ""))
    faqs = clean_text(raw.get("frequently_asked_questions", ""))

    # Repair records where PDF parser merged Application Process into Exclusions
    if not app_process and "Application Process" in exclusions:
        before, after = exclusions.split("Application Process", 1)
        exclusions = before.strip()
        app_process = after.strip()

    # Repair records where FAQ was merged into Documents Required
    if not faqs and "Frequently Asked Questions" in docs_required:
        before, after = docs_required.split("Frequently Asked Questions", 1)
        docs_required = before.strip()
        faqs = after.strip()

    # Repair prerana where Documents Required was inside Application Process
    if not docs_required and "Documents Required" in app_process:
        before, after = app_process.split("Documents Required", 1)
        app_process = before.strip()
        docs_required = after.strip()

    steps = extract_steps(app_process, details, official_url)
    docs_list = extract_documents(raw.get("documents_required", "") or docs_required, raw.get("full_text", ""))

    base_fields = [
        "Full Name",
        "Age",
        "Sex",
        "Nationality",
        "State",
        "Address / District",
        "Annual Family Income",
        "Occupation",
    ]
    if meta["eligibility_rules"].get("requires_non_working"):
        base_fields.append("Level of Study")
    required_form_fields = base_fields + meta.get("extra_form_fields", [])

    return {
        "slug": slug,
        "scheme_name": clean_text(raw["scheme_name"]),
        "state": raw.get("state", "Karnataka"),
        "tags": clean_text(raw.get("tags", "")),
        "category": meta["category"],
        "details": details,
        "benefits": benefits,
        "eligibility_text": eligibility,
        "exclusions": exclusions,
        "application_process": app_process,
        "documents_required": docs_required,
        "frequently_asked_questions": faqs,
        "steps": steps,
        "documents": docs_list,
        "eligibility_rules": meta["eligibility_rules"],
        "required_form_fields": required_form_fields,
        "official_url": official_url,
        "fallback_url": fallback_url,
        "helpline": KARNATAKA_HELPLINE,
        "date_fetched": DATE_FETCHED,
        "source_file": raw.get("source_file", ""),
        "local_pdf": raw.get("local_pdf", ""),
    }


def seed_database(db_path: Path | None = None, source_json: Path | None = None) -> int:
    """Load karnataka_schemes.json, normalize all 22 records, and seed SQLite."""
    target_db = db_path or DB_PATH
    init_db(target_db)
    src = source_json or SOURCE_JSON
    raw_items = json.loads(src.read_text(encoding="utf-8"))

    cleaned = [_clean_record(item) for item in raw_items]
    conn = get_connection(target_db)
    try:
        conn.execute("DELETE FROM schemes")
        for rec in cleaned:
            conn.execute(
                """
                INSERT INTO schemes (
                    slug, scheme_name, state, tags, category,
                    details, benefits, eligibility_text, exclusions,
                    application_process, documents_required, frequently_asked_questions,
                    steps_json, documents_json, eligibility_rules_json, required_form_fields_json,
                    official_url, fallback_url, helpline, date_fetched, source_file, local_pdf
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["slug"],
                    rec["scheme_name"],
                    rec["state"],
                    rec["tags"],
                    rec["category"],
                    rec["details"],
                    rec["benefits"],
                    rec["eligibility_text"],
                    rec["exclusions"],
                    rec["application_process"],
                    rec["documents_required"],
                    rec["frequently_asked_questions"],
                    json.dumps(rec["steps"], ensure_ascii=False),
                    json.dumps(rec["documents"], ensure_ascii=False),
                    json.dumps(rec["eligibility_rules"], ensure_ascii=False),
                    json.dumps(rec["required_form_fields"], ensure_ascii=False),
                    rec["official_url"],
                    rec["fallback_url"],
                    rec["helpline"],
                    rec["date_fetched"],
                    rec["source_file"],
                    rec["local_pdf"],
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return len(cleaned)


if __name__ == "__main__":
    count = seed_database()
    print(f"Seeded {count} verified Karnataka schemes into {DB_PATH}")
