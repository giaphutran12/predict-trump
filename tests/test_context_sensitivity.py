from predict_trump.context_sensitivity import context_sensitivity_report


def test_flags_large_context_ablation_swing() -> None:
    report = context_sensitivity_report(
        {
            "all": [
                {
                    "market_id": "ballroom",
                    "market_question": "Ballroom?",
                    "next_utterance_mention_rate": 0.9,
                }
            ],
            "official": [
                {
                    "market_id": "ballroom",
                    "market_question": "Ballroom?",
                    "next_utterance_mention_rate": 0.0,
                }
            ],
        }
    )

    assert report["unstable_markets"] == 1
    assert report["markets"][0]["stable_under_context_ablation"] is False
    assert report["actionable"] is False
