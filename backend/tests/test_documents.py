from datetime import date, datetime

import pytest

from app.actions.documents import build_checklist_pdf, build_reminder_ics

CASE = {
    "case_id": "C-TEST0001",
    "created_at": datetime(2025, 10, 1),
    "vehicle": {"make": "Ford", "model": "Fiesta", "fuel": "Petrol", "first_use_date": "2014-03-01", "mileage": 82000},
    "prediction": {"fail_probability": 0.31, "risk_band": "medium", "average_fail_rate": 0.29,
                   "problem_areas": [{"label": "Lamps", "probability": 0.14, "typical": 0.11}]},
    "checklist": [{"text": "Check that every lamp works \u2013 including the number plate lamp", "source": "S1"}],
    "sources": [{"id": "S1", "title": "4. Lamps", "section": "4.1. Headlamps", "url": "https://www.gov.uk/example"}],
}


def test_checklist_is_returned_as_pdf_bytes():
    content = build_checklist_pdf(CASE)
    assert isinstance(content, bytes)
    assert content.startswith(b"%PDF-")
    assert len(content) > 1000


def test_checklist_without_sources_still_builds():
    assert build_checklist_pdf({**CASE, "sources": []}).startswith(b"%PDF-")


def test_reminder_falls_the_requested_days_before_the_test():
    text, remind_on = build_reminder_ics("C-TEST0001", "2025-11-20", "Ford Fiesta", days_before=7)
    assert remind_on == date(2025, 11, 13)
    assert "DTSTART;VALUE=DATE:20251113" in text
    assert "UID:C-TEST0001@mot-advisor" in text
    assert text.startswith("BEGIN:VCALENDAR") and text.endswith("END:VCALENDAR\r\n")


def test_reminder_rejects_a_date_that_does_not_exist():
    with pytest.raises(ValueError):
        build_reminder_ics("C-TEST0001", "2025-02-30", "Ford Fiesta")


def test_line_breaks_in_a_name_cannot_add_calendar_properties():
    text, _ = build_reminder_ics("C-TEST0001", "2025-11-20", "Fiesta\r\nATTENDEE:mailto:x@example.com")
    assert "\r\nATTENDEE" not in text
    assert text.count("\r\nSUMMARY:") == 1
