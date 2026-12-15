"""Rule-based eligibility engine (FR-06) evaluating citizen profiles against verified scheme rules."""

from __future__ import annotations

from typing import Any

NON_WORKING_OCCUPATIONS = {"student", "not working", "unemployed", "homemaker", "retired"}


def _to_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(str(val).replace(",", "").strip()))
    except (ValueError, TypeError):
        return None


def is_non_working(occupation: str | None) -> bool:
    if not occupation:
        return False
    occ = occupation.strip().lower()
    return occ in NON_WORKING_OCCUPATIONS or "student" in occ or "not working" in occ or "unemployed" in occ


def evaluate_scheme(profile: dict[str, Any], scheme: dict[str, Any]) -> dict[str, Any]:
    """Check one citizen profile against a scheme's structured JSON rules."""
    rules: dict[str, Any] = scheme.get("eligibility_rules") or {}
    reasons_pass: list[str] = []
    reasons_fail: list[str] = []
    conditions_to_verify: list[str] = []

    nationality = (profile.get("nationality") or "").strip()
    state = (profile.get("state") or "").strip()
    age = _to_int(profile.get("age"))
    income = _to_int(profile.get("income"))
    sex = (profile.get("sex") or "").strip()
    occupation = (profile.get("occupation") or "").strip()
    study_level = (profile.get("study_level") or "").strip()
    category = (profile.get("category") or "").strip()

    # 1. Nationality rule
    req_nat = rules.get("nationality") or []
    if nationality and req_nat:
        if nationality.lower() in [n.lower() for n in req_nat]:
            reasons_pass.append("Nationality matches (Indian citizen).")
        else:
            reasons_fail.append(f"Only {', '.join(req_nat)} citizens are eligible.")

    # 2. State rule
    req_states = rules.get("states") or []
    if state and req_states:
        if any(s.lower() in state.lower() or state.lower() in s.lower() for s in req_states):
            reasons_pass.append("Resident of Karnataka.")
        else:
            reasons_fail.append(f"This scheme is for residents of {', '.join(req_states)}.")

    # 3. Age rule
    min_age = rules.get("min_age")
    max_age = rules.get("max_age")
    if age is not None:
        if min_age is not None and age < min_age:
            reasons_fail.append(f"Minimum age required is {min_age} years (your age: {age}).")
        elif max_age is not None and age > max_age:
            reasons_fail.append(f"Maximum age allowed is {max_age} years (your age: {age}).")
        elif min_age is not None or max_age is not None:
            reasons_pass.append(f"Age ({age} years) meets the scheme age requirement.")

    # 4. Income rule
    max_income = rules.get("max_annual_income")
    if income is not None and max_income is not None:
        if income <= max_income:
            reasons_pass.append(f"Annual family income (Rs. {income:,}) is within the limit (Rs. {max_income:,}).")
        else:
            reasons_fail.append(f"Annual income limit is Rs. {max_income:,} (entered: Rs. {income:,}).")

    # 5. Sex rule
    req_sex = rules.get("sex") or []
    if sex and req_sex:
        if sex.lower() in [s.lower() for s in req_sex]:
            reasons_pass.append(f"Matches gender criteria ({', '.join(req_sex)}).")
        else:
            reasons_fail.append(f"This scheme is specifically for {', '.join(req_sex)} beneficiaries.")

    # 6. Occupation & Study Level rules
    req_occs = rules.get("occupations") or []
    if occupation and req_occs:
        if any(o.lower() in occupation.lower() or occupation.lower() in o.lower() for o in req_occs):
            reasons_pass.append(f"Matches target occupation ({occupation}).")
        else:
            conditions_to_verify.append(f"Typically meant for: {', '.join(req_occs)}.")

    req_studies = rules.get("study_levels") or []
    if req_studies:
        if study_level:
            if any(st.lower() in study_level.lower() or study_level.lower() in st.lower() for st in req_studies):
                reasons_pass.append(f"Education level ({study_level}) matches.")
            else:
                conditions_to_verify.append(f"Requires study level: {', '.join(req_studies)}.")
        elif rules.get("requires_non_working") and occupation and not is_non_working(occupation):
            reasons_fail.append("This scheme is meant for non-working students / trainees.")

    # 7. Additional community / BPL checks (only verified if user stated it or marked for portal verification)
    req_cats = rules.get("categories") or []
    if req_cats:
        if category and any(c.lower() == category.lower() for c in req_cats):
            reasons_pass.append(f"Category ({category}) matches.")
        elif category:
            reasons_fail.append(f"Restricted to {', '.join(req_cats)} category.")
        else:
            conditions_to_verify.append(f"Requires {'/'.join(req_cats)} community certificate.")

    if rules.get("requires_bpl"):
        if profile.get("is_bpl") is True:
            reasons_pass.append("BPL family status matches.")
        else:
            conditions_to_verify.append("Requires a valid BPL Ration Card.")

    if reasons_fail:
        status = "not_eligible"
        score = 0
    elif conditions_to_verify:
        status = "check_conditions"
        score = 70 + len(reasons_pass) * 5
    else:
        status = "eligible"
        score = 95 + len(reasons_pass) * 2

    return {
        "slug": scheme["slug"],
        "scheme_name": scheme["scheme_name"],
        "status": status,  # "eligible" | "check_conditions" | "not_eligible"
        "match_score": min(100, score),
        "reasons_pass": reasons_pass,
        "reasons_fail": reasons_fail,
        "conditions_to_verify": conditions_to_verify,
        "notes": rules.get("notes", ""),
    }


def rank_schemes_for_profile(
    profile: dict[str, Any],
    schemes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all schemes and return eligible/conditional schemes first."""
    results: list[dict[str, Any]] = []
    for scheme in schemes:
        ev = evaluate_scheme(profile, scheme)
        enriched = dict(scheme)
        enriched["eligibility_result"] = ev
        results.append(enriched)

    order_map = {"eligible": 0, "check_conditions": 1, "not_eligible": 2}
    results.sort(
        key=lambda x: (
            order_map.get(x["eligibility_result"]["status"], 9),
            -x["eligibility_result"]["match_score"],
            x["scheme_name"],
        )
    )
    return results
