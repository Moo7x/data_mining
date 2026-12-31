from haystack.dataclasses import ChatMessage

from app.agent.verify import verify_answer, verify_checklist

SOURCES = {"S1": {"text": "Tyres must have at least 1.6 mm of tread in the primary grooves."},
           "S2": {"text": "A stop lamp that does not work is a major defect."}}


class FixedReply:
    """Stands in for the language model: always returns the same text."""

    def __init__(self, text):
        self.text = text

    def run(self, messages):
        self.prompt = messages[0].text
        return {"replies": [ChatMessage.from_assistant(self.text, meta={"usage": {"prompt_tokens": 50, "completion_tokens": 10}})]}


def test_answer_prompt_holds_only_the_cited_passages():
    model = FixedReply("Check the tread is at least 1.6 mm [S1].")
    text, usage = verify_answer(model, "Check the tread is 1.6 mm and the tyres are under five years old [S1].", SOURCES, ["S1"])
    assert text == "Check the tread is at least 1.6 mm [S1]."
    assert "1.6 mm of tread" in model.prompt and "stop lamp" not in model.prompt
    assert usage == {"prompt_tokens": 50, "completion_tokens": 10}


def test_an_empty_reply_keeps_the_draft():
    assert verify_answer(FixedReply(""), "Draft [S1].", SOURCES, ["S1"])[0] == "Draft [S1]."


def test_checklist_items_are_reworded_removed_or_left_alone():
    items = [{"text": "Check tread depth and tyre age", "source": "S1"},
             {"text": "Check the horn works", "source": "S2"},
             {"text": "Check the stop lamps", "source": "S2"},
             {"text": "Bring the registration document", "source": None}]
    model = FixedReply("1. Check every tyre has at least 1.6 mm of tread\n2. REMOVE")
    kept, removed, _ = verify_checklist(model, items, SOURCES)
    assert removed == 1
    assert [item["text"] for item in kept] == ["Check every tyre has at least 1.6 mm of tread",
                                               "Check the stop lamps",            # no line came back: unchanged
                                               "Bring the registration document"]  # no source: not checked
    assert kept[0]["source"] == "S1"


def test_a_checklist_without_sources_makes_no_model_call():
    items = [{"text": "Bring the registration document", "source": None}]
    assert verify_checklist(None, items, SOURCES) == (items, 0, {})
