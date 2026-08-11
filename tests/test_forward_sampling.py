from predict_trump.forward_sampling import forward_messages


def test_forward_prompt_uses_context_but_not_market_metadata() -> None:
    context = {
        "cutoff": "2026-01-01T00:00:00+00:00",
        "prediction_target": "next utterance",
        "generation_context": {"recent_truth_social_posts": [{"content": "Safe"}]},
        "market_evaluation": {"secret_phrase": "Never show this"},
        "leakage_contract": {"market_questions_not_shown_to_generator": True},
    }

    messages = forward_messages(context)

    assert "Safe" in messages[1]["content"]
    assert "Never show this" not in messages[1]["content"]
