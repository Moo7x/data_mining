"""Check whether GOV.UK has changed any page of the knowledge base since it was downloaded.

The date of every page at download time is in backend/knowledge_base/manifest.json.
This script asks the GOV.UK content API for the current date of each page and lists
the pages that differ. It exits with status 1 when at least one page has changed, so
a scheduled job can report it. To update, run fetch_knowledge_base.py and rebuild
the index.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://www.gov.uk/api/content"
SITE = "https://www.gov.uk"
MANIFEST = Path(__file__).resolve().parents[1] / "backend" / "knowledge_base" / "manifest.json"


def current_date(path, cache):
    """The update date of a page. A part of a guide has no entry of its own, so its parent is asked."""
    while path:
        if path not in cache:
            request = urllib.request.Request(API + path, headers={"User-Agent": "mot-advisor/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    item = json.load(response)
                cache[path] = item.get("public_updated_at") or item.get("updated_at")
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
                cache[path] = None
        if cache[path]:
            return cache[path]
        path = path.rsplit("/", 1)[0]
    return None


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cache, changed = {}, []
    for document in manifest["documents"]:
        now = current_date(document["url"].removeprefix(SITE), cache)
        if now is None:
            changed.append((document["title"], document["updated_at"], "page not found"))
        elif now[:19] != document["updated_at"][:19]:
            changed.append((document["title"], document["updated_at"], now))
    print(f"{len(manifest['documents'])} pages downloaded on {manifest['retrieved_at'][:10]}; {len(changed)} changed since")
    for title, then, now in changed:
        print(f"  {title}: {then[:10]} -> {now[:10] if now[:4].isdigit() else now}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
