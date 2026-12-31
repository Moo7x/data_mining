"""Download the documents used as the RAG knowledge base.

Everything comes from GOV.UK through its public content API and is published
under the Open Government Licence v3.0:

  * the MOT inspection manual for cars and passenger vehicles (DVSA)
  * the "Getting an MOT" guide
  * "Car parts checked at an MOT"

Each page is saved as JSON (title, URL, last update, HTML body) so the
ingestion step can be rerun without going back to the network.
"""

import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = "https://www.gov.uk/api/content"
SITE = "https://www.gov.uk"
OUT_DIR = Path(__file__).resolve().parents[1] / "backend" / "knowledge_base" / "raw"

MANUAL = "/guidance/mot-inspection-manual-for-private-passenger-and-light-commercial-vehicles"
# Section 9 covers buses and coaches only; appendices B and C are lookup
# tables for tyre load indices and seat belt fitment by vehicle age.
MANUAL_SKIP = ("9-supplementary-tests", "appendix-b-", "appendix-c-")

GUIDES = ["/getting-an-mot"]
PUBLICATIONS = ["/government/publications/car-parts-checked-at-an-mot/car-parts-checked-at-an-mot"]


def get_json(path):
    request = urllib.request.Request(API + path, headers={"User-Agent": "mot-advisor/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def save(doc_id, source, title, url, updated, body, **extra):
    record = {
        "doc_id": doc_id,
        "source": source,
        "title": title,
        "url": url,
        "updated_at": updated,
        "licence": "Open Government Licence v3.0",
        "body_html": body,
        **extra,
    }
    (OUT_DIR / f"{doc_id}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return {k: v for k, v in record.items() if k != "body_html"} | {"chars": len(body)}


def fetch_manual():
    index = get_json(MANUAL)
    saved = []
    for group in index["details"]["child_section_groups"]:
        for child in group["child_sections"]:
            path = child["base_path"]
            slug = path.rsplit("/", 1)[-1]
            if slug.startswith(MANUAL_SKIP):
                continue
            page = get_json(path)
            saved.append(save(
                doc_id=f"manual-{slug}",
                source="MOT inspection manual: cars and passenger vehicles",
                title=page["title"],
                url=SITE + path,
                updated=page.get("public_updated_at"),
                body=page["details"]["body"],
            ))
    return saved


def fetch_guide(path):
    guide = get_json(path)
    saved = []
    for part in guide["details"]["parts"]:
        saved.append(save(
            doc_id=f"guide{path.replace('/', '-')}-{part['slug']}",
            source=guide["title"],
            title=part["title"],
            url=f"{SITE}{path}/{part['slug']}",
            updated=guide.get("public_updated_at"),
            body=part["body"],
        ))
    return saved


def fetch_publication(path):
    page = get_json(path)
    slug = path.rsplit("/", 1)[-1]
    return [save(
        doc_id=f"publication-{slug}",
        source=page["title"],
        title=page["title"],
        url=SITE + path,
        updated=page.get("public_updated_at"),
        body=page["details"]["body"],
    )]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = fetch_manual()
    for path in GUIDES:
        manifest += fetch_guide(path)
    for path in PUBLICATIONS:
        manifest += fetch_publication(path)

    summary = {
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": manifest,
    }
    (OUT_DIR.parent / "manifest.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for item in manifest:
        print(f"{item['chars']:>8,}  {item['doc_id']}")
    print(f"{len(manifest)} documents, {sum(i['chars'] for i in manifest):,} characters of HTML")


if __name__ == "__main__":
    main()
