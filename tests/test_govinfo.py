import httpx

from predict_trump.govinfo import (
    discover_govinfo_packages,
    is_dialogue_package,
    parse_govinfo_dialogue,
)
from predict_trump.official_sources import discover_govinfo_cpd_packages


def test_selects_only_behavioral_dialogue_titles() -> None:
    assert is_dialogue_package({"title": "Remarks and an Exchange With Reporters"})
    assert is_dialogue_package({"title": "The President's News Conference"})
    assert not is_dialogue_package({"title": "Executive Order 123"})


def test_parses_govinfo_speaker_labels_and_metadata() -> None:
    result = {
        "url": "https://example.com/document.htm",
        "text": {
            "children": [
                {"type": "paragraph", "text": "Administration of Donald J. Trump, 2026"},
                {"type": "paragraph", "text": "February 1, 2026"},
                {"type": "paragraph", "text": "Iran"},
                {"type": "paragraph", "text": "Q. What happens next?"},
                {"type": "paragraph", "text": "The President. We will see."},
                {"type": "paragraph", "text": "More of the same answer."},
                {"type": "paragraph", "text": "Okay. Let us continue."},
                {"type": "paragraph", "text": "Prime Minister Starmer. Thank you."},
                {"type": "paragraph", "text": "President Trump. Thank you."},
                {"type": "paragraph", "text": "Names: Vance, J.D.; Rubio, Marco A."},
                {"type": "paragraph", "text": "Subjects: Iran; Foreign policy"},
                {
                    "type": "paragraph",
                    "text": "Categories: Interviews With the News Media. Locations: Palm Beach, FL.",
                },
            ]
        },
    }
    package = {
        "packageId": "DCPD-TEST",
        "dateIssued": "2026-02-01",
        "lastModified": "2026-02-02T00:00:00Z",
        "title": "Remarks and an Exchange With Reporters",
    }

    transcript = parse_govinfo_dialogue(result, package)

    assert transcript is not None
    assert transcript["topics"] == ["Iran"]
    assert transcript["names"] == ["Vance, J.D.", "Rubio, Marco A."]
    assert transcript["turns"] == [
        {"speaker": "reporter", "text": "What happens next?"},
        {
            "speaker": "trump",
            "text": "We will see. More of the same answer. Okay. Let us continue.",
        },
        {"speaker": "other:prime minister starmer", "text": "Thank you."},
        {"speaker": "trump", "text": "Thank you."},
    ]


def test_rejects_non_trump_administration_document() -> None:
    result = {
        "text": {
            "children": [
                {"type": "paragraph", "text": "Administration of Joseph R. Biden, 2025"},
                {"type": "paragraph", "text": "Q. Question?"},
                {"type": "paragraph", "text": "The President. Answer."},
            ]
        }
    }
    assert parse_govinfo_dialogue(result, {"packageId": "DCPD-TEST"}) is None


def test_discovery_follows_govinfo_next_page_without_losing_query() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(
                200,
                json={
                    "packages": [
                        {
                            "packageId": "DCPD-FIRST",
                            "dateIssued": "2026-01-01",
                            "title": "Remarks and an Exchange With Reporters",
                        }
                    ],
                    "nextPage": "https://api.govinfo.gov/published/next?offsetMark=cursor&pageSize=1",
                },
            )
        return httpx.Response(
            200,
            json={
                "packages": [
                    {
                        "packageId": "DCPD-SECOND",
                        "dateIssued": "2026-02-01",
                        "title": "The President's News Conference",
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        packages = discover_govinfo_packages("2026-01-01", "2026-02-28", page_size=1, client=client)

    assert [row["packageId"] for row in packages] == ["DCPD-FIRST", "DCPD-SECOND"]
    assert requests[1].url.params["offsetMark"] == "cursor"
    assert requests[1].url.params["pageSize"] == "1"
    assert "X-Api-Key" in requests[1].headers
    assert "api_key" not in requests[1].url.params


def test_new_cpd_discovery_keeps_non_dialogue_packages_without_changing_legacy() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "packages": [
                    {
                        "packageId": "DCPD-DIALOGUE",
                        "dateIssued": "2026-01-01",
                        "title": "Exchange With Reporters",
                    },
                    {
                        "packageId": "DCPD-ACTION",
                        "dateIssued": "2026-01-02",
                        "title": "Executive Order on Trade",
                    },
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        packages, receipt = discover_govinfo_cpd_packages("2026-01-01", "2026-01-02", client=client)

    assert [row["packageId"] for row in packages] == ["DCPD-DIALOGUE", "DCPD-ACTION"]
    assert receipt["pages"] == 1
