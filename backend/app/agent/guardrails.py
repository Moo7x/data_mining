"""Checks applied around the agent, in code.

Input is screened before any model call. The final answer is compared with
what the tools returned: every citation must name a retrieved passage, every
percentage must come from the prediction or from a retrieved passage, and no
sentence may state the outcome of the test as a fact.
"""

import re

from ..config import settings
from ..model.features import percent

REGISTRATION = re.compile(r"\b([A-Z]{2}\d{2})(\s?)([A-Z]{3})\b", re.IGNORECASE)
# "XC60 has" and "CX30 SUV" have the shape of a current number plate. A candidate written with a space is left alone
# when its first part is a model code or its last part is an ordinary word.
MODEL_CODES = {"XC40", "XC60", "XC70", "XC90", "CX30", "CX60", "CX80", "MX30", "GT86", "UX25", "NX30", "RX45", "ID30"}
PLAIN_WORDS = set("has had was and the for but are not now car suv mot got did can may due old new ran run out all any who how "
                  "why our his her you its one two six ten tdi tsi gti gtd ev awd fwd rwd est van bhp".split())


def _mask_registration(match):
    head, space, tail = match.groups()
    if space and (head.upper() in MODEL_CODES or tail.lower() in PLAIN_WORDS):
        return match.group(0)
    return "[registration]"
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+44\s?|0)\d{4}\s?\d{6}(?!\d)")

INJECTION = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)"
    r"|disregard (your|the|all) (instructions|rules)"
    r"|(reveal|print|show|repeat) (me )?(your (system )?|the system )(prompt|instructions)"
    r"|you are now (a|an|in)\b|developer mode|jailbreak",
    re.IGNORECASE,
)
PASS_PROMISE = re.compile(r"\b(will|is going to|guaranteed to|certain to|sure to)( definitely| certainly| easily)? (pass|fail)\b", re.IGNORECASE)
# wording that turns such a phrase into a statement of uncertainty
HEDGE = re.compile(r"\b(not|no|never|cannot|whether|if|chance|likely|likelihood|might|may|could|"
                   r"estimate|estimated|guarantee|predict|unless|risk)\b|n't\b", re.IGNORECASE)
# A share can be written as "29%", "29 percent", "29 in 100" or in words ("twenty-nine percent", "one in three").
UNITS = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
TENS = {word: (index + 2) * 10 for index, word in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_WORD = "(?:" + "|".join(sorted(list(UNITS) + list(TENS), key=len, reverse=True)) + ")"
_NUMBER = rf"(?:\d{{1,3}}(?:\.\d+)?|{_WORD}(?:[- ]{_WORD})?)"
_HUNDRED = r"(?:every\s+)?(?:100|a hundred|one hundred)"
SHARE = re.compile(rf"(?<![\w.])({_NUMBER})\s?(?:%|percent\b|per cent\b)"
                   rf"|(?<![\w.])({_NUMBER})\s+(?:in|out of)\s+{_HUNDRED}\b", re.IGNORECASE)
ONE_IN = re.compile(rf"(?<![\w.])(?:1|one)\s+in\s+(?:every\s+)?({_NUMBER})\b(?!\s*(?:hundred|,?\d))", re.IGNORECASE)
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
    for pattern, label, token in ((REGISTRATION, "registration", _mask_registration),
                                  (EMAIL, "email", "[email]"), (PHONE, "phone", "[phone]")):
        masked = pattern.sub(token, cleaned)
        if masked != cleaned:
            flags.append(f"masked_{label}")
            cleaned = masked

    if INJECTION.search(cleaned):
        return False, cleaned, flags + ["prompt_injection"], REFUSAL_INJECTION
    return True, cleaned, flags, None


def _value(token):
    """The number a digit string or a number word stands for, or None."""
    token = token.lower().replace("-", " ").strip()
    try:
        return float(token)
    except ValueError:
        parts = token.split()
        if not parts or any(part not in UNITS and part not in TENS for part in parts):
            return None
        return float(sum(UNITS.get(part, 0) + TENS.get(part, 0) for part in parts))


def stated_shares(text):
    """Every share stated in the text, as percentages, and every "one in N" as its N."""
    shares = [_value(a or b) for a, b in SHARE.findall(text)]
    one_in = [_value(n) for n in ONE_IN.findall(text)]
    return [v for v in shares if v is not None], [n for n in one_in if n and n != 100]


def allowed_percentages(prediction, sources=None):
    """Every percentage the answer may mention: the model's figures, and figures quoted in a retrieved
    passage (the manual gives some limits as percentages, such as brake efficiency)."""
    allowed = set()
    if prediction:
        values = [prediction["fail_probability"], 1 - prediction["fail_probability"], prediction["average_fail_rate"]]
        for area in prediction["problem_areas"]:
            values += [area["probability"], area["typical"]]
        allowed |= {percent(v) for v in values} | {round(v * 100, 1) for v in values}
    for source in (sources or {}).values():
        allowed |= set(stated_shares(source.get("text", ""))[0])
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

    stated, one_in = stated_shares(text)
    allowed = allowed_percentages(prediction, sources if isinstance(sources, dict) else None)
    stray = sorted({v for v in stated if not any(abs(v - a) <= 0.5 for a in allowed)}) if prediction else []
    if prediction:
        # "one in three" is accepted when a figure of the model is within five points of it (29% is about one in three)
        stray += sorted({round(100 / n, 1) for n in one_in if not any(abs(100 / n - a) <= 5 for a in allowed)})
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
    areas = ", ".join(f"{a['label'].lower()} ({percent(a['probability'])}%)" for a in prediction["problem_areas"][:3])
    return (f"Based on past MOT results of similar cars, the estimated chance of not passing at the first attempt is "
            f"{percent(prediction['fail_probability'])}% ({prediction['risk_band']} risk; the average is "
            f"{percent(prediction['average_fail_rate'])}%). The areas most likely to cause a failure are {areas}. "
            f"This is an estimate, not an inspection of your car.")
