from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlunparse

import trafilatura
from bs4 import BeautifulSoup


MIN_TEXT_CHARS = 100


@dataclass
class ParsedPage:
    url: str
    title: str
    text: str


def _derive_url_from_path(html_path: Path, site_root: Path) -> str:
    rel = html_path.relative_to(site_root)
    parts = rel.parts
    if not parts:
        return ""
    host = parts[0]
    path_parts = list(parts[1:])
    if path_parts and path_parts[-1] in ("index.html", "index.htm"):
        path_parts = path_parts[:-1]
        trailing_slash = True
    else:
        trailing_slash = False
    path = "/" + "/".join(path_parts)
    if trailing_slash and not path.endswith("/"):
        path += "/"
    return urlunparse(("https", host, path, "", "", ""))


def _extract_metadata(html: str) -> tuple[str | None, str | None]:
    soup = BeautifulSoup(html, "html.parser")
    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None
    canonical = soup.find("link", rel="canonical")
    canonical_url = canonical.get("href") if canonical and canonical.has_attr("href") else None
    return title, canonical_url


def parse_html_file(html_path: Path, site_root: Path) -> ParsedPage | None:
    try:
        html = html_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
        no_fallback=False,
    )
    if not text or len(text.strip()) < MIN_TEXT_CHARS:
        return None

    title, canonical_url = _extract_metadata(html)
    if canonical_url and canonical_url.startswith(("http://", "https://")):
        url = canonical_url
    else:
        url = _derive_url_from_path(html_path, site_root)
    if not url:
        return None

    return ParsedPage(
        url=url,
        title=title or url,
        text=text.strip(),
    )
