"""Download public-domain Romanian poems from ro.wikisource.org.

For each author it reads the author page, follows its links (and the links
of collection pages one level down), and keeps every page that contains a
<poem> block. Output: one JSON line per poem in
data/raw/wikisource/poems.jsonl (gitignored; the committed corpus is built
from it by `python -m src.rag.annotate`).

Polite use of the MediaWiki API: one request at a time, a pause between
requests, maxlag=5 and a User-Agent with contact details (set
WIKI_USER_AGENT in .env).

    python scripts/fetch_wikisource.py                  # all authors
    python scripts/fetch_wikisource.py --authors "Mihai Eminescu" --max-pages 50
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path
from urllib.parse import quote

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.rag.config import load_env_file  # noqa: E402
from src.rag.wikitext import extract_stanzas  # noqa: E402

API = "https://ro.wikisource.org/w/api.php"
WIKI = "https://ro.wikisource.org/wiki/"

# Authors who died in 1955 or earlier: public domain in Romania and the EU
# (life + 70 years). Death years from Wikidata (P570).
AUTHORS = {
    "Mihai Eminescu": 1889,
    "Vasile Alecsandri": 1890,
    "Ștefan Octavian Iosif": 1913,
    "George Coșbuc": 1918,
    "Alexandru Vlahuță": 1919,
    "Alexandru Macedonski": 1920,
    "George Topârceanu": 1937,
    "Octavian Goga": 1938,
    "Ion Minulescu": 1944,
}
LICENSE = "public-domain (author died before 1956)"


def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


class WikiClient:
    def __init__(self, user_agent: str, pause: float = 0.5, client=None):
        self.http = client or httpx.Client(
            headers={"User-Agent": user_agent}, timeout=30.0
        )
        self.pause = pause
        self.requests = 0

    def get(self, **params) -> dict:
        params.update(format="json", formatversion="2", maxlag="5")
        for attempt in range(5):
            if self.requests:
                time.sleep(self.pause)
            self.requests += 1
            resp = self.http.get(API, params=params)
            if resp.status_code in (429, 503):
                time.sleep(float(resp.headers.get("Retry-After", 5)) * (attempt + 1))
                continue
            resp.raise_for_status()
            data = resp.json()
            if data.get("error", {}).get("code") == "maxlag":
                time.sleep(float(resp.headers.get("Retry-After", 5)))
                continue
            if "error" in data:
                raise RuntimeError(f"API error: {data['error']}")
            return data
        raise RuntimeError("gave up after repeated maxlag/429 responses")

    def links(self, title: str) -> list[str]:
        """Main-namespace pages linked from `title`."""
        out: list[str] = []
        params = dict(
            action="query",
            prop="links",
            titles=title,
            plnamespace="0",
            pllimit="max",
            redirects="1",
        )
        while True:
            data = self.get(**params)
            for page in data.get("query", {}).get("pages", []):
                out.extend(link["title"] for link in page.get("links", []))
            if "continue" not in data:
                return out
            params.update(data["continue"])

    def wikitext(self, titles: list[str]) -> dict[str, str]:
        """Page title -> wikitext, 50 titles per request."""
        out: dict[str, str] = {}
        for start in range(0, len(titles), 50):
            data = self.get(
                action="query",
                prop="revisions",
                rvprop="content",
                rvslots="main",
                redirects="1",
                titles="|".join(titles[start : start + 50]),
            )
            for page in data.get("query", {}).get("pages", []):
                revs = page.get("revisions") or []
                if revs:
                    out[page["title"]] = revs[0]["slots"]["main"]["content"]
        return out


def fetch_author(wiki: WikiClient, author: str, max_pages: int) -> list[dict]:
    """Poems of one author: author page links, plus one level of collections."""
    level1: list[str] = []
    for page in (f"Autor:{author}", f"Author:{author}", author):
        level1 = wiki.links(page)
        if level1:
            break
    if not level1:
        print(f"  ! no author page found for {author}")
        return []
    texts = wiki.wikitext(level1[:max_pages])
    poems_titles = [t for t, w in texts.items() if "<poem" in w.lower()]
    collections = [t for t, w in texts.items() if "<poem" not in w.lower()]
    seen = set(texts)
    for coll in collections:
        if len(poems_titles) >= max_pages:
            break
        sub = [t for t in wiki.links(coll) if t not in seen]
        seen.update(sub)
        for t, w in wiki.wikitext(sub[: max_pages - len(poems_titles)]).items():
            if "<poem" in w.lower():
                texts[t] = w
                poems_titles.append(t)

    poems = []
    for title in poems_titles[:max_pages]:
        stanzas = extract_stanzas(texts[title])
        if not stanzas:
            continue
        poems.append(
            {
                "poem_id": f"{slug(author)}/{slug(title)}",
                "author": author,
                "title": title,
                "source_url": WIKI + quote(title.replace(" ", "_")),
                "license": LICENSE,
                "stanzas": stanzas,
            }
        )
    return poems


def main(argv: list[str] | None = None) -> int:
    load_env_file()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--authors", nargs="*", default=list(AUTHORS))
    parser.add_argument(
        "--max-pages", type=int, default=400, help="poem pages per author"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/raw/wikisource/poems.jsonl")
    )
    parser.add_argument("--pause", type=float, default=0.5)
    args = parser.parse_args(argv)

    agent = os.environ.get("WIKI_USER_AGENT", "").strip()
    if not agent or "example.com" in agent:
        parser.error(
            "set WIKI_USER_AGENT in .env, with your e-mail, e.g. "
            "'LMusic/0.1 (university project; you@mail.com)'"
        )
    unknown = [a for a in args.authors if a not in AUTHORS]
    if unknown:
        parser.error(f"not in the public-domain list: {unknown}")

    wiki = WikiClient(agent, pause=args.pause)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_poems = total_stanzas = 0
    with args.output.open("w", encoding="utf-8") as out:
        for author in args.authors:
            print(f"{author} (died {AUTHORS[author]})")
            poems = fetch_author(wiki, author, args.max_pages)
            for poem in poems:
                out.write(json.dumps(poem, ensure_ascii=False) + "\n")
            n_st = sum(len(p["stanzas"]) for p in poems)
            print(f"  {len(poems)} poems, {n_st} stanzas")
            total_poems += len(poems)
            total_stanzas += n_st
    print(
        f"Done: {total_poems} poems, {total_stanzas} stanzas, "
        f"{wiki.requests} requests -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
