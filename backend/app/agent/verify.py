"""A second look at what the agent wrote, against the passages it was shown.

The agent condenses several passages into short checklist lines, and a line can
end up saying a little more than the passage it cites. One extra call per
request rewrites the answer and the saved checklist so that each line keeps
only what its cited passage supports. Risk figures are not touched here; they
are compared with the model output in code.
"""

import re

from haystack.dataclasses import ChatMessage

ANSWER_PROMPT = """You are checking advice about the MOT test against the numbered passages it cites.

Passages:
{passages}

Draft:
{draft}

Rewrite the draft so that every statement about MOT rules, test requirements or what to check on the car says only what the passage cited next to it supports. Where a detail is not in the cited passage, remove that detail, or cite another passage above that does contain it. Leave everything else exactly as it is: percentages, the risk band, the description of the car, what was saved or created, and the reminder that the figure is an estimate. Keep the layout, the citation style such as [S1] and the length. Reply with the rewritten text only."""

CHECKLIST_PROMPT = """Each numbered checklist item below is followed by the passage it is based on.

{items}

For each item reply on one line with its number, a full stop, and the item reworded so that it says only what its passage supports. If the passage supports nothing in the item, write REMOVE after the number. Each item stays one practical instruction to a car owner and starts with a verb. Reply with the numbered lines only."""

LINE = re.compile(r"^\s*(\d+)\.\s*(.+?)\s*$")


def _run(generator, prompt):
    reply = generator.run(messages=[ChatMessage.from_user(prompt)])["replies"][0]
    usage = {k: v for k, v in (reply.meta.get("usage") or {}).items() if isinstance(v, int)}
    return (reply.text or "").strip(), usage


def verify_answer(generator, draft, sources, cited):
    """Returns (text, usage). The draft comes back unchanged if nothing usable is returned."""
    passages = "\n\n".join(f"[{source_id}] {sources[source_id]['text']}" for source_id in cited)
    text, usage = _run(generator, ANSWER_PROMPT.format(passages=passages, draft=draft))
    return (text or draft), usage


def verify_checklist(generator, items, sources):
    """Returns (items, removed, usage). Items without a source cannot be checked and are kept as they are."""
    numbered = [(index, item) for index, item in enumerate(items, start=1) if item.get("source") in sources]
    if not numbered:
        return items, 0, {}
    blocks = "\n\n".join(f"{index}. {item['text']}\nPassage [{item['source']}]: {sources[item['source']]['text']}"
                         for index, item in numbered)
    text, usage = _run(generator, CHECKLIST_PROMPT.format(items=blocks))
    replies = {int(m.group(1)): m.group(2) for m in map(LINE.match, text.splitlines()) if m}

    kept, removed = [], 0
    for index, item in enumerate(items, start=1):
        reply = replies.get(index)
        if reply is None:
            kept.append(item)                      # no line for this item: leave it as written
        elif reply.strip().upper().startswith("REMOVE"):
            removed += 1
        else:
            kept.append({**item, "text": reply[:400]})
    return kept, removed, usage
