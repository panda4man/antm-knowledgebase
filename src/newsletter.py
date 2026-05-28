from __future__ import annotations

from dataclasses import dataclass

SEASON_ORDER = {"winter": 0, "spring": 1, "summer": 2, "fall": 3}
SEASON_ALIASES = {"autumn": "fall"}


@dataclass(frozen=True)
class Issue:
    season: str  # normalized winter/spring/summer/fall, or "" if unknown
    year: int | None
    title: str
    source_id: str
    sort_key: tuple[int, int]


def parse_issue(stem: str) -> Issue:
    """Parse a newsletter filename stem like ``winter-2013`` into an Issue.

    Recognizes ``{season}-YYYY`` (season case-insensitive, ``autumn`` aliased to
    ``fall``). Anything else falls back to using the raw stem as the label.
    """
    raw = stem.strip()
    parts = raw.split("-")
    if len(parts) == 2:
        season_raw, year_raw = parts[0].lower(), parts[1]
        season = SEASON_ALIASES.get(season_raw, season_raw)
        if season in SEASON_ORDER and year_raw.isdigit() and len(year_raw) == 4:
            year = int(year_raw)
            normalized_stem = f"{season}-{year}"
            return Issue(
                season=season,
                year=year,
                title=f"Sword and Trowel — {season.title()} {year}",
                source_id=f"newsletter://{normalized_stem}",
                sort_key=(year, SEASON_ORDER[season]),
            )
    return Issue(
        season="",
        year=None,
        title=f"Sword and Trowel — {raw}",
        source_id=f"newsletter://{raw}",
        sort_key=(0, 99),
    )
