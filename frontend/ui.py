"""Display pieces of the page that Streamlit has no widget for: header, risk scale, area bars.

Each function returns one line of HTML for st.markdown. Everything that comes from the
user or the API is escaped before it is placed in the markup.
"""

from html import escape

SCALE_MAX = 0.70          # right end of the risk scale; very few cars are estimated above it
LOW_BELOW, HIGH_FROM = 0.15, 0.40
DISPLAY_FONT = "Bahnschrift, 'DIN Alternate', 'Roboto Condensed', 'Arial Narrow', sans-serif"

TOOL_STEPS = {
    "predict_mot_risk": "Estimated the risk with the prediction model",
    "search_mot_manual": "Searched the MOT inspection manual",
    "save_case": "Saved the case",
    "create_checklist_pdf": "Created the checklist PDF",
    "create_mot_reminder": "Created the calendar reminder",
}
CHECKS = {
    "citations_valid": "Every citation points to a passage that was retrieved",
    "numbers_match_model": "Every percentage matches the model's output",
    "no_pass_promise": "No promise that the car will pass or fail",
}

CSS = f"""<style>
.stMainBlockContainer {{padding-top:2.2rem;padding-bottom:3rem;max-width:1180px}}
[data-testid="stSidebarHeader"] {{height:1.2rem;min-height:0;padding:0}}
.mot-head {{background:#0A3A7E;color:#fff;border-radius:8px;border-bottom:6px solid #F7CD2E;padding:18px 24px 14px;
  display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;margin-bottom:6px}}
.mot-word {{font-family:{DISPLAY_FONT};font-size:2.1rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;line-height:1}}
.mot-sub {{font-size:.95rem;opacity:.88;margin-top:7px}}
.mot-status {{font-size:.8rem;display:flex;gap:16px;flex-wrap:wrap;opacity:.95}}
.mot-dot {{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px;background:#5BD08F}}
.mot-dot.off {{background:#FF8A80}}
.mot-plate {{display:inline-block;background:#F7CD2E;color:#111;border:2px solid #111;border-radius:5px;padding:3px 14px;
  font-family:{DISPLAY_FONT};font-weight:700;font-size:1.2rem;letter-spacing:.08em;text-transform:uppercase}}
.mot-car {{display:flex;align-items:center;gap:6px 12px;flex-wrap:wrap}}
.mot-carline {{color:#52606D;font-size:.9rem}}
.mot-risk {{display:flex;align-items:baseline;gap:14px;margin:14px 0 2px;flex-wrap:wrap}}
.mot-pct {{font-family:{DISPLAY_FONT};font-size:3.3rem;font-weight:700;line-height:1;color:#14202B}}
.mot-pctlabel {{color:#52606D;font-size:.9rem}}
.mot-tag {{font-family:{DISPLAY_FONT};font-weight:700;letter-spacing:.08em;text-transform:uppercase;font-size:.85rem;
  padding:3px 10px;border-radius:4px;color:#fff}}
.mot-tag.low {{background:#1E7B4C}} .mot-tag.medium {{background:#B56A00}} .mot-tag.high {{background:#B3261E}}
.mot-scale {{position:relative;margin:34px 0 30px}}
.mot-bands {{font-size:.76rem;color:#52606D;margin-bottom:6px}}
.mot-track {{display:flex;height:24px;border-radius:5px;overflow:hidden}}
.mot-seg {{font-size:.68rem;font-weight:600;letter-spacing:.04em;line-height:24px;padding-left:8px;white-space:nowrap;overflow:hidden}}
.mot-seg.low {{background:#BFE3CF;color:#12563A}} .mot-seg.medium {{background:#F6DDB0;color:#7A4A00}} .mot-seg.high {{background:#F2C1BD;color:#7D1A14}}
.mot-marker {{position:absolute;top:-7px;width:4px;height:38px;margin-left:-2px;background:#14202B;border-radius:2px;animation:mot-slide .7s ease-out}}
.mot-marker span {{position:absolute;top:-21px;left:50%;transform:translateX(-50%);font-size:.78rem;font-weight:700;white-space:nowrap}}
.mot-avg {{position:absolute;top:24px;height:9px;border-left:2px dashed #52606D}}
.mot-avg span {{position:absolute;top:10px;left:50%;transform:translateX(-50%);font-size:.74rem;color:#52606D;white-space:nowrap}}
@keyframes mot-slide {{from {{left:0}}}}
@media (prefers-reduced-motion: reduce) {{.mot-marker {{animation:none}}}}
.mot-h {{font-weight:700;margin:14px 0 4px}}
.mot-areas {{margin:4px 0 6px}}
.mot-area {{display:grid;grid-template-columns:minmax(0,1.25fr) minmax(70px,1.6fr) 84px;align-items:center;gap:10px;padding:5px 0;font-size:.9rem}}
.mot-area.top .mot-aname {{font-weight:700}}
.mot-abar {{position:relative;height:12px;background:#E6EAEF;border-radius:3px}}
.mot-abar i {{display:block;height:12px;border-radius:3px;background:#1257B0}}
.mot-abar b {{position:absolute;top:-3px;width:2px;height:18px;background:#14202B}}
.mot-aval {{text-align:right;font-variant-numeric:tabular-nums}}
.mot-aval small {{color:#6B7783}}
.mot-legend {{font-size:.76rem;color:#52606D;margin-top:2px}}
.mot-legend i {{display:inline-block;width:18px;height:8px;background:#1257B0;border-radius:2px;margin-right:5px}}
.mot-legend b {{display:inline-block;width:2px;height:12px;background:#14202B;margin:0 6px 0 14px;vertical-align:-2px}}
.mot-factors {{font-size:.86rem;color:#3E4C59;margin-top:8px}}
.mot-src {{display:flex;gap:10px;align-items:baseline;padding:4px 0;font-size:.9rem;border-bottom:1px solid #E6EAEF}}
.mot-src:last-child {{border-bottom:0}}
.mot-chip {{font-family:Consolas,'SF Mono',Menlo,monospace;font-size:.76rem;background:#E3ECF8;color:#0A3A7E;border-radius:3px;padding:1px 6px;white-space:nowrap;min-width:2.4em;text-align:center}}
.mot-muted {{color:#6B7783}}
.mot-trace {{margin:0 0 10px 0;padding-left:22px;font-size:.9rem}}
.mot-trace li {{padding:2px 0}}
.mot-check {{font-size:.9rem;padding:2px 0}}
.mot-check::before {{content:"\\2713";display:inline-block;width:18px;font-weight:700;color:#1E7B4C}}
.mot-check.bad::before {{content:"!";color:#B3261E}}
.mot-note {{font-size:.8rem;color:#52606D;margin-top:18px}}
</style>"""


def header(health):
    if health:
        status = (f'<span><i class="mot-dot"></i>Service online</span>'
                  f'<span>{health["knowledge_base_chunks"]} manual sections indexed</span>'
                  f'<span><i class="mot-dot{"" if health["database"] == "up" else " off"}"></i>Database {escape(health["database"])}</span>')
    else:
        status = '<span><i class="mot-dot off"></i>Service offline</span>'
    return ('<div class="mot-head"><div><div class="mot-word">MOT Advisor</div>'
            '<div class="mot-sub">What is likely to fail on your car, and what the tester will check.</div></div>'
            f'<div class="mot-status">{status}</div></div>')


def plate(vehicle):
    """The car as a rear number plate. The registration itself is never asked for or shown."""
    if not vehicle:
        return ""
    name = escape(f"{vehicle.get('make', '')} {vehicle.get('model', '')}".strip())
    details = [str(vehicle.get("fuel") or "").lower()]
    if vehicle.get("first_use_date"):
        details.append(f"first registered {str(vehicle['first_use_date'])[:4]}")
    if vehicle.get("mileage"):
        details.append(f"{int(vehicle['mileage']):,} miles")
    line = escape(", ".join(d for d in details if d))
    return f'<div class="mot-car"><span class="mot-plate">{name}</span><span class="mot-carline">{line}</span></div>'


def _position(share):
    return f"{min(share, SCALE_MAX) / SCALE_MAX * 100:.1f}%"


def risk_scale(prediction):
    """The estimate on the three risk bands, with the average car marked for comparison."""
    chance, average, band = prediction["fail_probability"], prediction["average_fail_rate"], prediction["risk_band"]
    low_width = LOW_BELOW / SCALE_MAX * 100
    medium_width = (HIGH_FROM - LOW_BELOW) / SCALE_MAX * 100
    return (
        f'<div class="mot-risk"><span class="mot-pct">{chance:.0%}</span><span class="mot-tag {band}">{band} risk</span>'
        '<span class="mot-pctlabel">estimated chance of not passing at the first attempt</span></div>'
        '<div class="mot-scale"><div class="mot-track">'
        f'<div class="mot-seg low" style="width:{low_width:.1f}%">LOW</div>'
        f'<div class="mot-seg medium" style="width:{medium_width:.1f}%">MEDIUM</div>'
        '<div class="mot-seg high" style="flex:1">HIGH</div></div>'
        f'<div class="mot-marker" style="left:{_position(chance)}"><span>This car {chance:.0%}</span></div>'
        f'<div class="mot-avg" style="left:{_position(average)}"><span>average car {average:.0%}</span></div></div>'
        f'<div class="mot-bands">Low is under {LOW_BELOW:.0%}, high is {HIGH_FROM:.0%} and over.</div>'
    )


def area_bars(prediction):
    """Chance of failing on each area of the test: bar for this car, line for a typical car."""
    areas = sorted(prediction["problem_areas"], key=lambda a: a["probability"], reverse=True)
    top = max(max(a["probability"], a["typical"]) for a in areas) * 1.15 or 1
    rows = []
    for index, area in enumerate(areas):
        rows.append(
            f'<div class="mot-area{" top" if index < 3 else ""}"><div class="mot-aname">{escape(area["label"])}</div>'
            f'<div class="mot-abar"><i style="width:{area["probability"] / top * 100:.1f}%"></i>'
            f'<b style="left:{area["typical"] / top * 100:.1f}%"></b></div>'
            f'<div class="mot-aval">{area["probability"]:.0%} <small>/ {area["typical"]:.0%}</small></div></div>')
    return ('<div class="mot-areas">' + "".join(rows) + '</div>'
            '<div class="mot-legend"><i></i>this car<b></b>typical car</div>')


def factors(prediction):
    if not prediction.get("factors"):
        return ""
    parts = "; ".join(f"{escape(f['description'])} ({escape(f['effect'])} the risk)" for f in prediction["factors"])
    return f'<div class="mot-factors"><b>What moved the estimate most:</b> {parts}.</div>'


def source_rows(sources):
    rows = []
    for source in sources:
        label = escape(str(source.get("id") or source.get("number") or ""))
        rows.append(f'<div class="mot-src"><span class="mot-chip">{label}</span>'
                    f'<span><a href="{escape(source["url"], quote=True)}" target="_blank" rel="noopener">{escape(source["section"])}</a>'
                    f' <span class="mot-muted">{escape(source["title"])}</span></span></div>')
    return "".join(rows)


def trace(tools_used):
    """The tools in the order they ran; repeated calls of one tool are shown once with a count."""
    steps = []
    for tool in tools_used:
        if steps and steps[-1][0] == tool:
            steps[-1][1] += 1
        else:
            steps.append([tool, 1])
    items = "".join(f"<li>{escape(TOOL_STEPS.get(tool, tool))}{f' ({count} searches)' if count > 1 else ''}</li>"
                    for tool, count in steps)
    return f'<ol class="mot-trace">{items}</ol>' if items else ""


def check_rows(checks):
    rows = [f'<div class="mot-check{"" if checks[key] else " bad"}">{label}</div>' for key, label in CHECKS.items() if key in checks]
    if checks.get("fallback_used"):
        rows.append('<div class="mot-check bad">The wording failed a check, so a standard summary was shown instead</div>')
    if checks.get("pdf_added_after_run"):
        rows.append('<div class="mot-check">The PDF was requested but not created by the model, so it was added afterwards</div>')
    return "".join(rows)
