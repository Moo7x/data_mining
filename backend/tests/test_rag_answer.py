"""The answer step of the RAG pipeline, with the retriever and the language model replaced by stand-ins."""
from types import SimpleNamespace

from app.rag.pipeline import NOT_FOUND, RagPipeline


def passage(chunk_id):
    return SimpleNamespace(content=f"text of {chunk_id}", score=0.7,
                           meta={"chunk_id": chunk_id, "page_title": "Page", "source_type": "manual", "source": "Manual",
                                 "section": chunk_id, "url": "https://www.gov.uk/x"})


def reply(text):
    return SimpleNamespace(text=text, meta={"usage": {"total_tokens": 10}})


class Scripted:
    """Returns the given texts one after another and records what it was asked."""
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []

    def run(self, data=None, messages=None):
        self.calls.append(data or messages)
        answer = reply(self.texts.pop(0))
        return {"llm": {"replies": [answer]}} if data else {"replies": [answer]}


def pipeline(drafts, rewrites, found):
    rag = object.__new__(RagPipeline)
    rag.verify, rag.rewrite = False, True
    rag.generation, rag.verifier = Scripted(*drafts), Scripted(*rewrites)
    searches = []
    rag.retrieve = lambda query, chapters=None: searches.append(query) or [passage(c) for c in found[len(searches) - 1]]
    return rag, searches


def test_an_answer_found_at_once_needs_no_second_search():
    rag, searches = pipeline(["The limit is 1.6 mm [1]."], [], [["5.2.3"]])
    result = rag.answer("What is the minimum tread depth?")
    assert result["answered"] and "restated_as" not in result
    assert len(searches) == 1 and not rag.verifier.calls


def test_a_refused_question_is_restated_and_searched_again():
    rag, searches = pipeline([NOT_FOUND, "An insecure silencer is a major defect [1]."], ["exhaust silencer insecure"],
                             [["1.1.21", "6.1.6"], ["6.1.2", "1.1.21"]])
    result = rag.answer("The back box is hanging off. Will it fail?")
    assert result["answered"] and result["restated_as"] == "exhaust silencer insecure"
    assert searches == ["The back box is hanging off. Will it fail?", "exhaust silencer insecure"]
    # the passages of the second search come first, the earlier ones follow without repeats
    assert [s["section"] for s in result["retrieved"]] == ["6.1.2", "1.1.21", "6.1.6"]
    assert [s["section"] for s in result["sources"]] == ["6.1.2"]
    assert result["usage"]["total_tokens"] == 30


def test_a_question_that_is_not_about_a_vehicle_is_not_searched_twice():
    rag, searches = pipeline([NOT_FOUND], ["NONE"], [["0.1"]])
    result = rag.answer("Who won the league in 1995?")
    assert not result["answered"] and len(searches) == 1 and len(rag.generation.calls) == 1


def test_a_second_refusal_stays_a_refusal():
    rag, searches = pipeline([NOT_FOUND, NOT_FOUND], ["clutch replacement price"], [["0.1"], ["0.1"]])
    result = rag.answer("How much is a new clutch?")
    assert not result["answered"] and len(searches) == 2
