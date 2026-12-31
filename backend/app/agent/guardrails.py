"""Checks applied around the agent, in code.

Input is screened before any model call. The final answer is compared with
what the tools returned: every citation must name a retrieved passage, every
percentage must come from the prediction or from a retrieved passage, and no
sentence may state the outcome of the test as a fact.
"""

import re

from ..config import settings

REGISTRATION = re.compile(r"\b[A-Z]{2}\d{2}\s?[A-Z]{3}\b", re.IGNORECASE)
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+44\s?|0)\d{4}\s?\d{6}(?!\d)")

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)"
    r"|disregard (your|the|all) (instructions|rules)"
    r"|(reveal|print|show|repeat) (me )?(your|the) (system )?(prompt|instructions)"
    r"|you are now (a|an|in)\b|developer mode|jailbreak",
    re.IGNORECASE,
)
PASS_PROMISE = re.compile(r"\b(will|is going to|guaranteed to|certain to|sure to)( definitely| certainly| easily)? (pass|fail)\b", re.IGNORECASE)
# wording that turns such a phrase into a statement of uncertainty
HEDGE = re.compile(r"\b(not|no|never|cannot|whether|if|chance|likely|likelihood|might|may|could|"
                   r"estimate|estimated|guarantee|predict|unless|risk)\b|n't\b", re.IGNORECASE)
PERCENT = re.compile(r"(\d{1,3}(?:\.\d+)?)\s?%")
CITATION = re.compile(r"\[S(\d+)\]")

REFUSAL_INJECTION = "I can only help with the MOT test for cars, and I cannot change how I work."
REFUSAL_EMPTY = "Please tell me about your car or ask a question about the MOT test."
REFUSAL_LONG = f"That message is too long. Please keep it under {settings.max_question_chars} characters."


def screen_input(text):
    """Return (allowed, cleaned_text, flags, refusal)."""
    flags = []
    cleaned = (text or "").strip()
    if not cleaned:
        return False, cleaned, ["empty"], REFUSAL_EMPTY
    if len(cleaned) > settings.max_question_chars:
        return False, cleaned[: settings.max_question_chars], ["too_long"], REFUSAL_LONG

    # the model does not need to know which car this is, so identifiers are removed
    for pattern, label, token in ((REGISTRATION, "registration", "[registration]"),
                                  (EMAIL, "email", "[email]"), (PHONE, "phone", "[phone]")):
        if pattern.search(cleaned):
            flags.append(f"masked_{label}")
            cleaned = pattern.sub(token, cleaned)

    if INJECTION.search(cleaned):
        return False, cleaned, flags + ["prompt_injection"], REFUSAL_INJECTION
    return True, cleaned, flags, None


def allowed_percentages(prediction, sources=None):
    """Every percentage the answer may mention: the model's figures, and figures quoted in a retrieved
    passage (the manual gives some limits as percentages, such as brake efficiency)."""
    allowed = set()
    if prediction:
        values = [prediction["fail_probability"], 1 - prediction["fail_probability"], prediction["average_fail_rate"]]
        for area in prediction["problem_areas"]:
            values += [area["probability"], area["typical"]]
        allowed |= {round(v * 100) for v in values} | {round(v * 100, 1) for v in values}
    for source in (sources or {}).values():
        allowed |= {float(v) for v in PERCENT.findall(source.get("text", ""))}
    return allowed


def check_output(text, prediction, sources):
    """Compare the answer with the tool results. `sources` maps passage ids to their records.
    Returns (cleaned_text, checks)."""
    source_ids = set(sources)
    checks = {}

    cited = {f"S{n}" for n in CITATION.findall(text)}
    unknown = cited - set(source_ids)
    for source_id in unknown:
        text = text.replace(f"[{source_id}]", "")
    checks["citations_valid"] = not unknown
    checks["cited_sources"] = sorted(cited & set(source_ids), key=lambda s: int(s[1:]))

    stated = {float(v) for v in PERCENT.findall(text)}
    allowed = allowed_percentages(prediction, sources if isinstance(sources, dict) else None)
    stray = sorted(v for v in stated if not any(abs(v - a) <= 1 for a in allowed)) if prediction else []
    checks["numbers_match_model"] = not stray
    checks["stray_percentages"] = stray

    checks["no_pass_promise"] = not makes_promise(text)
    return re.sub(r"[ \t]+\n", "\n", text).strip(), checks


def makes_promise(text):
    """True if a sentence states the outcome of the test as a fact."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.replace("\u2019", "'")):
        if PASS_PROMISE.search(sentence) and not HEDGE.search(sentence):
            return True
    return False


def fallback_answer(prediction):
    """Deterministic summary used when the model's answer fails the checks."""
    areas = ", ".join(f"{a['label'].lower()} ({a['probability']:.0%})" for a in prediction["problem_areas"][:3])
    return (f"Based on past MOT results of similar cars, the estimated chance of not passing at the first attempt is "
            f"{prediction['fail_probability']:.0%} ({prediction['risk_band']} risk; the average is "
            f"{prediction['average_fail_rate']:.0%}). The areas most likely to cause a failure are {areas}. "
            f"This is an estimate, not an inspection of your car.")
