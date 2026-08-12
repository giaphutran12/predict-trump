from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .io import write_jsonl

GOVINFO_API_BASE = "https://api.govinfo.gov"
_DIALOGUE_TITLE = re.compile(
    r"(?:Exchange(?:s)? With Reporters|News Conference|Interview With|Interview of the President)",
    re.IGNORECASE,
)
_TRUMP_ADMINISTRATION = re.compile(r"Administration of Donald J\. Trump", re.IGNORECASE)
_PRESIDENT = re.compile(r"^(?:The President|President Trump)\.\s*(.*)$", re.IGNORECASE)
_QUESTION = re.compile(r"^Q\.\s*(.*)$")
_OTHER_SPEAKER = re.compile(
    r"^((?:(?:Prime Minister|Vice President|Former President|President|Secretary|"
    r"Attorney General|Governor|Gov|Mayor|King|Queen|Crown Prince|Mr|Mrs|Ms|Dr|Sen|"
    r"Senator|Rep|Representative|Speaker|Administrator|Ambassador|General|Chair|Chairman|"
    r"Director|Staff Secretary|Senior Adviser|Senior Counselor|Press Secretary|Special Envoy|"
    r"White House Aide|Participant|Moderator|The First Lady)\b)"
    r"[A-Za-z0-9 .,'’\-]{0,70})\.\s+(.+)$",
    re.IGNORECASE,
)
_FOOTER = re.compile(r"^(?:NOTE:|Categories:|Locations:|Names:|Subjects:|DCPD Number:)")
_DOCUMENT_DATE = re.compile(
    r"^(?:January|February|March|April|May|June|July|August|September|October|November|December) "
    r"\d{1,2}, \d{4}$"
)


def is_dialogue_package(package: dict[str, Any]) -> bool:
    return bool(_DIALOGUE_TITLE.search(str(package.get("title") or "")))


def _api_key() -> str:
    return os.environ.get("GOVINFO_API_KEY", "DEMO_KEY")


def discover_govinfo_packages(
    start_date: str,
    end_date: str,
    *,
    page_size: int = 1000,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    if not 1 <= page_size <= 1000:
        raise ValueError("page_size must be between 1 and 1000")
    owns_client = client is None
    http = client or httpx.Client(timeout=120)
    url = f"{GOVINFO_API_BASE}/published/{start_date}/{end_date}"
    params: dict[str, Any] | None = {
        "offsetMark": "*",
        "pageSize": page_size,
        "collection": "CPD",
    }
    packages: dict[str, dict[str, Any]] = {}
    try:
        while url:
            response = http.get(url, params=params, headers={"X-Api-Key": _api_key()})
            response.raise_for_status()
            payload = response.json()
            for package in payload.get("packages") or []:
                if isinstance(package, dict) and is_dialogue_package(package):
                    packages[str(package["packageId"])] = package
            next_page = payload.get("nextPage")
            if not next_page:
                break
            parsed = urlparse(str(next_page))
            if parsed.netloc != "api.govinfo.gov":
                raise RuntimeError("GovInfo nextPage changed to an unexpected host")
            url = str(next_page)
            params = None
    finally:
        if owns_client:
            http.close()
    return sorted(
        packages.values(),
        key=lambda row: (str(row.get("dateIssued") or ""), str(row["packageId"])),
    )


def _tinyfish_fetch(urls: list[str]) -> dict[str, Any]:
    if not urls:
        return {"results": [], "errors": []}
    result = subprocess.run(
        ["tinyfish", "fetch", "content", "get", *urls, "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
        timeout=max(120, len(urls) * 60),
    )
    payload = json.loads(result.stdout)
    if not isinstance(payload, dict):
        raise TypeError("TinyFish response must be a JSON object")
    return payload


def _batched(values: list[str], size: int) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def _paragraphs(result: dict[str, Any]) -> list[str]:
    text = result.get("text")
    if not isinstance(text, dict):
        return []
    return [
        " ".join(str(child.get("text") or "").split())
        for child in text.get("children") or []
        if isinstance(child, dict)
        and child.get("type") == "paragraph"
        and str(child.get("text") or "").strip()
    ]


def _is_topic_heading(text: str) -> bool:
    words = text.split()
    return (
        0 < len(words) <= 12
        and not text.endswith((".", "?", "!", ":", ";", "——"))
        and sum(word[:1].isupper() for word in words) >= max(1, len(words) - 2)
    )


def parse_govinfo_dialogue(
    result: dict[str, Any], package: dict[str, Any]
) -> dict[str, Any] | None:
    paragraphs = _paragraphs(result)
    if not any(_TRUMP_ADMINISTRATION.search(text) for text in paragraphs[:3]):
        return None
    turns: list[dict[str, str]] = []
    topics: list[str] = []
    names: list[str] = []
    subjects: list[str] = []
    categories: list[str] = []
    for text in paragraphs:
        if _TRUMP_ADMINISTRATION.search(text) or _DOCUMENT_DATE.match(text):
            continue
        if text.startswith("Names:"):
            names = [
                value.strip() for value in text.removeprefix("Names:").split(";") if value.strip()
            ]
            continue
        if text.startswith("Subjects:"):
            subjects = [
                value.strip()
                for value in text.removeprefix("Subjects:").split(";")
                if value.strip()
            ]
            continue
        if text.startswith("Categories:"):
            category_text = text.removeprefix("Categories:").split("Locations:", 1)[0]
            categories = [value.strip() for value in category_text.split(";") if value.strip()]
            continue
        if _FOOTER.match(text):
            continue
        president = _PRESIDENT.match(text)
        question = _QUESTION.match(text)
        if president:
            turns.append({"speaker": "trump", "text": president.group(1).strip()})
            continue
        if question:
            turns.append({"speaker": "reporter", "text": question.group(1).strip()})
            continue
        if _is_topic_heading(text):
            topics.append(text)
            continue
        other = _OTHER_SPEAKER.match(text)
        if other:
            turns.append(
                {"speaker": f"other:{other.group(1).lower()}", "text": other.group(2).strip()}
            )
            continue
        if turns and not text.startswith("Administration of Donald J. Trump"):
            turns[-1]["text"] = f"{turns[-1]['text']} {text}".strip()
    turns = [turn for turn in turns if turn["text"]]
    if not any(turn["speaker"] == "reporter" for turn in turns):
        return None
    if not any(turn["speaker"] == "trump" for turn in turns):
        return None
    package_id = str(package["packageId"])
    return {
        "source_url": f"https://www.govinfo.gov/app/details/{package_id}",
        "content_url": str(result.get("final_url") or result.get("url") or ""),
        "source": "govinfo_compilation_of_presidential_documents",
        "package_id": package_id,
        "date": package.get("dateIssued"),
        "date_precision": "day",
        "chronology_bucket": str(package.get("dateIssued") or "")[:7],
        "last_modified": package.get("lastModified"),
        "retrieved_at": datetime.now(UTC).isoformat(),
        "title": package.get("title"),
        "topics": topics,
        "categories": categories,
        "names": names,
        "subjects": subjects,
        "turns": turns,
    }


def collect_govinfo_dialogue(
    packages: list[dict[str, Any]], *, output_path: Path, batch_size: int = 8
) -> dict[str, Any]:
    package_by_url = {
        f"https://www.govinfo.gov/content/pkg/{package['packageId']}/html/"
        f"{package['packageId']}.htm": package
        for package in packages
    }
    transcripts: list[dict[str, Any]] = []
    failures: list[str] = []
    urls = list(package_by_url)
    for batch in _batched(urls, batch_size):
        payload = _tinyfish_fetch(batch)
        failures.extend(str(error.get("url") or error) for error in payload.get("errors") or [])
        for result in payload.get("results") or []:
            requested_url = str(result.get("url") or "")
            package = package_by_url.get(requested_url)
            if package is None:
                continue
            transcript = parse_govinfo_dialogue(result, package)
            if transcript is not None:
                transcripts.append(transcript)
    transcripts.sort(key=lambda row: (str(row["date"]), str(row["package_id"])))
    count = write_jsonl(output_path, transcripts)
    return {
        "requested": len(packages),
        "transcripts": count,
        "question_turns": sum(
            turn["speaker"] == "reporter"
            for transcript in transcripts
            for turn in transcript["turns"]
        ),
        "trump_turns": sum(
            turn["speaker"] == "trump" for transcript in transcripts for turn in transcript["turns"]
        ),
        "failures": failures,
        "output": str(output_path),
    }
