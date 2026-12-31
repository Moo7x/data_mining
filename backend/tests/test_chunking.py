from app.rag.chunking import chunk_document, chunk_knowledge_base
from app.rag.pipeline import expand_query

RECORD = {
    "doc_id": "manual-5-axles-wheels-tyres-and-suspension", "source": "MOT inspection manual",
    "title": "5. Axles, wheels, tyres and suspension", "url": "https://example.test/5", "updated_at": "2026-06-01",
    "body_html": """
<h2 id="section-5-2">5.2. Wheels and tyres</h2>
<h3 id="in-this-section">In this section</h3><ul><li>5.2.3. Tyres</li></ul><hr>
<h3 id="section-5-2-3">5.2.3. Tyres</h3>
<p>Tread depth must be at least 1.6mm.</p>
<table><thead><tr><th>Defect reference</th><th>Defect</th><th>Category</th></tr></thead>
<tbody><tr><td>(a)</td><td>Tread depth below the requirement</td><td>Major</td></tr></tbody></table>
<h4>Spare tyres</h4><p>Not inspected.</p>
""",
}


def test_chunks_follow_numbered_sections():
    chunks = chunk_document(RECORD)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.meta["section_number"] == "5.2.3"
    assert chunk.meta["chapter"] == "5" and chunk.meta["source_type"] == "manual"
    assert chunk.meta["url"].endswith("#section-5-2-3")
    assert chunk.text.startswith("MOT inspection manual > 5. Axles, wheels, tyres and suspension > 5.2. Wheels and tyres > 5.2.3. Tyres")


def test_table_rows_keep_their_column_names_and_contents_list_is_dropped():
    text = chunk_document(RECORD)[0].text
    assert "Defect reference: (a); Defect: Tread depth below the requirement; Category: Major" in text
    assert "In this section" not in text
    assert "Spare tyres" in text


def test_long_sections_are_split_on_line_boundaries():
    record = dict(RECORD, body_html="<h3 id='s'>1.1. Long</h3>" + "".join(f"<p>{'word ' * 60}</p>" for _ in range(12)))
    chunks = chunk_document(record, max_words=200)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 260 for c in chunks)
    assert [c.meta["part"] for c in chunks] == list(range(len(chunks)))


def test_real_knowledge_base_has_unique_ids(tmp_path):
    from app.config import settings
    chunks = chunk_knowledge_base(settings.knowledge_base_dir)
    ids = [c.meta["chunk_id"] for c in chunks]
    assert len(chunks) > 200 and len(ids) == len(set(ids))


def test_glossary_adds_manual_terms_once():
    assert expand_query("How strong must the handbrake be?").endswith("(parking brake)")
    assert expand_query("Is the parking brake tested?") == "Is the parking brake tested?"
