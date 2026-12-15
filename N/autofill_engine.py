"""Automatic scheme application form-filling mapper."""

from __future__ import annotations

from typing import Any


def build_autofilled_form(profile: dict[str, Any], scheme: dict[str, Any]) -> dict[str, Any]:
    """Map remembered citizen details into the selected scheme's form structure."""
    occ = (profile.get("occupation") or "").strip()
    non_working = occ.lower() in {"student", "not working", "unemployed", "homemaker", "retired"}

    profile_map = {
        "Full Name": profile.get("name", ""),
        "Age": str(profile.get("age", "")) if profile.get("age") not in (None, "") else "",
        "Sex": profile.get("sex", ""),
        "Nationality": profile.get("nationality", ""),
        "State": profile.get("state", ""),
        "Address / District": profile.get("address", ""),
        "Annual Family Income": (
            f"Rs. {int(float(profile['income'])):,}"
            if profile.get("income") not in (None, "")
            else ""
        ),
        "Occupation": occ,
        "Level of Study": profile.get("study_level", "") if non_working else "Not Applicable (Working)",
    }

    required_fields: list[str] = scheme.get("required_form_fields") or list(profile_map.keys())
    fields: list[dict[str, Any]] = []
    auto_filled_count = 0

    for label in required_fields:
        val = profile_map.get(label, "")
        is_auto = bool(val)
        if is_auto:
            auto_filled_count += 1
        fields.append(
            {
                "field_name": label,
                "value": val,
                "auto_filled": is_auto,
                "required": True,
            }
        )

    return {
        "scheme_slug": scheme["slug"],
        "scheme_name": scheme["scheme_name"],
        "official_url": scheme["official_url"],
        "fallback_url": scheme["fallback_url"],
        "documents": scheme.get("documents", []),
        "steps": scheme.get("steps", []),
        "fields": fields,
        "auto_filled_count": auto_filled_count,
        "total_fields": len(fields),
    }
