"""Grounded response builder (FR-07 & FR-08) with step-by-step guidance & safe fallback links."""

from __future__ import annotations

import re
from typing import Any

from M.language_pipeline import LanguagePipeline
from N.eligibility_engine import evaluate_scheme

RETRIEVAL_CONFIDENCE_THRESHOLD = 0.74


def _clean_prose(text: str) -> str:
    """Fix leftover PDF extraction artifacts like 'BenefitsBeneficiary:' and jammed words."""
    if not text:
        return ""
    cleaned = re.sub(
        r"^(?:Details?|Benefits?|Eligibility|Exclusions?|Application\s*Process)\s*",
        "",
        text.strip(),
        flags=re.I,
    )
    cleaned = re.sub(r"([a-z\)])([A-Z])", r"\1. \2", cleaned)
    cleaned = re.sub(r"\.(?=[A-Za-z])", ". ", cleaned)
    cleaned = re.sub(r":(?=[A-Za-z0-9])", ": ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned

FALLBACK_MESSAGES = {
    "en": (
        "I don't have enough verified details in our database to answer that exact question safely. "
        "Please call the Karnataka Citizen Helpline (1902) or check the official portal link below:"
    ),
    "kn": (
        "ನಿಮ್ಮ ಈ ನಿರ್ದಿಷ್ಟ ಪ್ರಶ್ನೆಗೆ ನಮ್ಮ ಪರಿಶೀಲಿಸಿದ ಡೇಟಾಬೇಸ್‌ನಲ್ಲಿ ಸಂಪೂರ್ಣ ಮಾಹಿತಿ ಇಲ್ಲ. "
        "ದಯವಿಟ್ಟು ಕರ್ನಾಟಕ ನಾಗರಿಕ ಸಹಾಯವಾಣಿ (1902) ಗೆ ಕರೆ ಮಾಡಿ ಅಥವಾ ಕೆಳಗಿನ ಅಧಿಕೃತ ವೆಬ್‌ಸೈಟ್ ಲಿಂಕ್ ನೋಡಿ:"
    ),
    "hi": (
        "इस सटीक प्रश्न के लिए हमारे सत्यापित डेटाबेस में पूरी जानकारी उपलब्ध नहीं है। "
        "कृपया कर्नाटक नागरिक हेल्पलाइन (1902) पर कॉल करें या नीचे दिए गए आधिकारिक लिंक पर जाएं:"
    ),
}

GRIEVANCE_MESSAGES = {
    "en": (
        "If your scheme application is delayed or rejected, or if anyone asks for a bribe, "
        "you can file an official complaint directly on Karnataka Janaspandana (https://ipgrs.karnataka.gov.in) "
        "or call Helpline 1902."
    ),
    "kn": (
        "ನಿಮ್ಮ ಯೋಜನೆಯ ಅರ್ಜಿ ತಡವಾಗಿದ್ದರೆ ಅಥವಾ ತಿರಸ್ಕೃತವಾಗಿದ್ದರೆ, ನೀವು ಕರ್ನಾಟಕ ಜನಸ್ಪಂದನ ಪೋರ್ಟಲ್ "
        "(https://ipgrs.karnataka.gov.in) ನಲ್ಲಿ ನೇರವಾಗಿ ದೂರು ದಾಖಲಿಸಬಹುದು ಅಥವಾ 1902 ಸಹಾಯವಾಣಿಗೆ ಕರೆ ಮಾಡಬಹುದು."
    ),
    "hi": (
        "यदि आपका योजना आवेदन लंबित है या अस्वीकार कर दिया गया है, तो आप कर्नाटक जनस्पंदन पोर्टल "
        "(https://ipgrs.karnataka.gov.in) पर सीधी शिकायत दर्ज कर सकते हैं या हेल्पलाइन 1902 पर कॉल कर सकते हैं।"
    ),
}


class GroundedResponder:
    """Builds verified-only, same-language responses with source links and step-by-step guides."""

    def __init__(self, lang_pipeline: LanguagePipeline) -> None:
        self.lang = lang_pipeline

    async def build_response(
        self,
        *,
        user_text: str,
        target_lang: str,
        intent: str,
        retrieved_schemes: list[dict[str, Any]],
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        top = retrieved_schemes[0] if retrieved_schemes else None
        top_score = top.get("retrieval_score", 0.0) if top else 0.0

        # Grievance handling ONLY when user actually asks about a complaint/delay/helpline
        grievance_terms = (
            "complaint", "grievance", "delay", "delayed", "pending", "stuck", "reject", "rejected",
            "helpline", "bribe", "status", "not received", "not come", "janaspandana", "1902",
            "ದೂರು", "ತಡವಾಗಿದೆ", "ಸಹಾಯವಾಣಿ", "ಬಂದಿಲ್ಲ", "शिकायत", "अटका", "हेल्पलाइन", "नहीं आया",
        )
        has_grievance_cue = any(t in user_text.lower() for t in grievance_terms)
        if has_grievance_cue and (intent == "grievance" or top is None):
            msg = GRIEVANCE_MESSAGES.get(target_lang, GRIEVANCE_MESSAGES["en"])
            if top:
                extra = f"\n\n{top['scheme_name']} Official Portal: {top['official_url']}"
                if target_lang in ("kn", "hi"):
                    extra = f"\n\n{await self.lang.translate(top['scheme_name'], 'en', target_lang)}: {top['official_url']}"
                msg += extra
            return {
                "reply": msg,
                "grounded": True,
                "fallback_used": False,
                "schemes": retrieved_schemes,
                "source_url": top["official_url"] if top else "https://ipgrs.karnataka.gov.in",
                "fallback_url": top["fallback_url"] if top else "https://sevasindhu.karnataka.gov.in/",
                "date_fetched": top["date_fetched"] if top else "2026-11-27",
            }

        # FR-08: No proper context -> clear honest message + working scheme/portal fallback link
        if not top or (top_score < RETRIEVAL_CONFIDENCE_THRESHOLD and len(retrieved_schemes) == 0):
            msg = FALLBACK_MESSAGES.get(target_lang, FALLBACK_MESSAGES["en"])
            fallback_link = top["official_url"] if top else "https://sevasindhu.karnataka.gov.in/"
            myscheme_link = top["fallback_url"] if top else "https://www.myscheme.gov.in/"
            return {
                "reply": msg,
                "grounded": False,
                "fallback_used": True,
                "schemes": [],
                "source_url": fallback_link,
                "fallback_url": myscheme_link,
                "date_fetched": top["date_fetched"] if top else "2026-11-27",
            }

        # Build verified English answer from DB record first, then translate cleanly into target_lang
        elig = evaluate_scheme(profile, top)
        clean_benefits = _clean_prose(top.get("benefits") or top.get("details") or "")[:450]
        if intent == "documents":
            docs_str = "\n".join(f"• {d}" for d in top.get("documents", []))
            en_reply = (
                f"Documents required for {top['scheme_name']}:\n{docs_str}\n\n"
                f"Apply at: {top['official_url']}"
            )
        elif intent == "how_to_apply":
            steps_str = "\n".join(f"{i+1}. {st}" for i, st in enumerate(top.get("steps", [])))
            en_reply = (
                f"Step-by-step guide to apply for {top['scheme_name']}:\n{steps_str}\n\n"
                f"Official link: {top['official_url']}"
            )
        elif intent == "benefits":
            en_reply = (
                f"Benefits of {top['scheme_name']}:\n{clean_benefits}\n\n"
                f"Official link: {top['official_url']}"
            )
        else:
            status_text = {
                "eligible": "You appear eligible based on your details.",
                "check_conditions": "You may qualify—please check the conditions below.",
                "not_eligible": "Based on your current profile, some criteria may not match.",
            }[elig["status"]]
            reasons = elig["reasons_pass"] + elig["conditions_to_verify"] + elig["reasons_fail"]
            reasons_str = "\n".join(f"• {r}" for r in reasons[:4])
            steps_preview = "\n".join(f"{i+1}. {st}" for i, st in enumerate(top.get("steps", [])[:4]))
            en_reply = (
                f"{top['scheme_name']}: {status_text}\n"
                f"{reasons_str}\n\n"
                f"Key Benefits:\n{clean_benefits[:320]}\n\n"
                f"How to apply step by step:\n{steps_preview}\n\n"
                f"Official link: {top['official_url']}"
            )

        final_reply = en_reply
        if target_lang in ("kn", "hi"):
            final_reply = await self.lang.translate(en_reply, "en", target_lang)

        # Attach eligibility evaluation to returned schemes
        enriched_schemes = []
        for s in retrieved_schemes:
            copy_s = dict(s)
            copy_s["eligibility_result"] = evaluate_scheme(profile, s)
            enriched_schemes.append(copy_s)

        return {
            "reply": final_reply,
            "grounded": True,
            "fallback_used": False,
            "schemes": enriched_schemes,
            "source_url": top["official_url"],
            "fallback_url": top["fallback_url"],
            "date_fetched": top["date_fetched"],
        }

    async def localize_scheme(self, scheme: dict[str, Any], target_lang: str) -> dict[str, Any]:
        """Translate key scheme fields in parallel so the UI guides swiftly in the user's language."""
        import asyncio

        if target_lang not in ("kn", "hi"):
            return scheme
        localized = dict(scheme)
        benefits_src = (scheme.get("benefits") or scheme.get("details") or "")[:650]
        steps_joined = "\n".join(scheme.get("steps", []))
        docs_joined = "\n".join(scheme.get("documents", []))

        name_tr, ben_tr, steps_tr, docs_tr = await asyncio.gather(
            self.lang.translate(scheme["scheme_name"], "en", target_lang),
            self.lang.translate(benefits_src, "en", target_lang) if benefits_src else asyncio.sleep(0, result=""),
            self.lang.translate(steps_joined, "en", target_lang) if steps_joined else asyncio.sleep(0, result=""),
            self.lang.translate(docs_joined, "en", target_lang) if docs_joined else asyncio.sleep(0, result=""),
        )
        localized["scheme_name_local"] = name_tr
        if ben_tr:
            localized["benefits_local"] = ben_tr
        if steps_tr:
            localized["steps_local"] = [s.strip() for s in steps_tr.split("\n") if s.strip()]
        if docs_tr:
            localized["documents_local"] = [d.strip("•- ").strip() for d in docs_tr.split("\n") if d.strip()]
        return localized
