"""Files the agent can produce for the user: a PDF checklist and a calendar reminder.

Both are built from the stored case, never from text the language model
supplies for numbers, so the figures always match the model's output. They
are produced in memory each time they are requested: the case in the database
is the only state, and the service needs no writable disk.
"""

from datetime import date, datetime, timedelta, timezone

from fpdf import FPDF

from ..model.features import percent

BAND_TEXT = {"low": "Low risk", "medium": "Medium risk", "high": "High risk"}
DISCLAIMER = ("This is a statistical estimate based on past MOT results of similar cars. "
              "It is not an inspection of your car and does not guarantee a pass or a fail.")


def _latin(text):
    """The built-in PDF fonts cover Latin-1 only."""
    replacements = {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u00a0": " "}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_checklist_pdf(case):
    """The checklist of a saved case as PDF bytes."""
    vehicle, prediction = case["vehicle"], case["prediction"]
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "MOT pre-test checklist", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _latin(f"Case {case['case_id']}   |   prepared {case['created_at']:%d %B %Y}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Vehicle", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    lines = [f"{vehicle['make']} {vehicle['model']} ({vehicle['fuel']})",
             f"First used: {vehicle['first_use_date']}   |   Mileage: {vehicle['mileage']:,}"]
    if vehicle.get("test_date"):
        lines.append(f"Planned MOT date: {vehicle['test_date']}")
    for line in lines:
        pdf.cell(0, 6, _latin(line), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Estimated risk", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Chance of not passing at the first attempt: {percent(prediction['fail_probability'])}% "
                   f"({BAND_TEXT[prediction['risk_band']]}; average for all cars {percent(prediction['average_fail_rate'])}%)",
             new_x="LMARGIN", new_y="NEXT")
    for area in prediction["problem_areas"][:3]:
        pdf.cell(0, 6, _latin(f"  - {area['label']}: {percent(area['probability'])}% (typical {percent(area['typical'])}%)"),
                 new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "What to check before the test", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    for item in case["checklist"]:
        reference = f" [{item['source']}]" if item.get("source") else ""
        pdf.multi_cell(0, 6, _latin(f"[  ]  {item['text']}{reference}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    if case.get("sources"):
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Sources", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8)
        for source in case["sources"]:
            pdf.multi_cell(0, 4.5, _latin(f"[{source['id']}] {source['title']} - {source['section']}\n{source['url']}"),
                           new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    pdf.set_font("Helvetica", "I", 8)
    pdf.multi_cell(0, 4.5, _latin(DISCLAIMER))

    return bytes(pdf.output())


def _ics_text(value):
    """Text for a calendar property: no line breaks, and the characters the format reserves are escaped."""
    value = " ".join(str(value).split())
    return value.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")


def build_reminder_ics(case_id, test_date, vehicle_name, days_before=7):
    """An all-day calendar event ahead of the test date, as the text of a standard .ics file."""
    vehicle_name = _ics_text(vehicle_name)
    if isinstance(test_date, str):
        test_date = date.fromisoformat(test_date)
    remind_on = test_date - timedelta(days=days_before)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//MOT Advisor//EN", "BEGIN:VEVENT",
        f"UID:{case_id}@mot-advisor", f"DTSTAMP:{stamp}",
        f"DTSTART;VALUE=DATE:{remind_on:%Y%m%d}", f"DTEND;VALUE=DATE:{remind_on + timedelta(days=1):%Y%m%d}",
        f"SUMMARY:MOT for {vehicle_name} on {test_date:%d %b %Y} - do the pre-test checks",
        f"DESCRIPTION:Go through the checklist of case {case_id} before the test.",
        "END:VEVENT", "END:VCALENDAR",
    ]
    return "\r\n".join(lines) + "\r\n", remind_on
