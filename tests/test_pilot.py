import pytest


def paired_input(mode="field"):
    from eval.pilot import PilotInput

    cases = [{"id": name, "task": "改签返程", "hard_constraints": ["保留原酒店"], "evidence": ["已确认的车票时刻"]}
             for name in ("P01", "P02", "P03")]
    runs = [{"case_id": name, "arm": arm, "operator": operator, "answer": "提交的方案",
             "elapsed_seconds": seconds}
            for name, arm, operator, seconds in (
                ("P01", "manual", "A", 120), ("P01", "agent", "B", 60),
                ("P02", "manual", "B", 150), ("P02", "agent", "A", 5),
                ("P03", "manual", "A", 150),
            )]
    if mode == "dry_run":
        for run in runs:
            run["elapsed_seconds"] = None
    return PilotInput.model_validate({"mode": mode, "cases": cases, "runs": runs})


def review_for(pilot):
    from eval.pilot import Reviews, blind_packet

    packet, key = blind_packet(pilot)
    rows = [{"case_id": case_id, "choice": choice,
             "outcome": "pending" if (case_id, arm) == ("P02", "agent") else "usable"}
            for (case_id, choice), arm in key.items()]
    return packet, Reviews(packet_id=packet["packet_id"], reviewer="C", rows=rows)


def test_blind_packet_and_summary_keep_quality_and_missing_pairs_visible():
    from eval.pilot import summarize

    pilot = paired_input()
    packet, review = review_for(pilot)
    assert len(packet["pairs"]) == 2
    assert set(packet["pairs"][0]["answers"]) == {"A", "B"}
    assert "elapsed_seconds" not in str(packet) and "operator" not in str(packet)
    result = summarize(pilot, review)
    assert result["paired_reviewed"] == 2
    assert result["incomplete"] == {"P03": "missing_run"}
    assert result["arms"]["agent"]["outcomes"] == {"usable": 1, "pending": 1}
    assert result["timing"]["both_usable_pairs"] == 1
    assert result["timing"]["median_seconds_saved"] == 60


def test_reviews_cannot_be_reused_after_edit_or_self_scored():
    from eval.pilot import summarize

    pilot = paired_input()
    _, review = review_for(pilot)
    with pytest.raises(ValueError, match="复核者"):
        summarize(pilot, review.model_copy(update={"reviewer": "A"}))
    pilot.runs[0].answer = "盲审后修订"
    with pytest.raises(ValueError, match="盲审包"):
        summarize(pilot, review)


def test_dry_run_never_reports_human_timing():
    from eval.pilot import summarize

    pilot = paired_input(mode="dry_run")
    _, review = review_for(pilot)
    assert summarize(pilot, review)["timing"] is None


def test_two_arms_cannot_share_an_operator_for_a_case():
    from eval.pilot import PilotInput

    raw = paired_input().model_dump()
    raw["runs"][1]["operator"] = raw["runs"][0]["operator"]
    with pytest.raises(ValueError, match="处理者"):
        PilotInput.model_validate(raw)


def test_pending_review_is_excluded_with_explicit_reason():
    from eval.pilot import summarize

    pilot = paired_input()
    _, review = review_for(pilot)
    review.rows = [row for row in review.rows if (row.case_id, row.choice) != ("P02", "A")]
    result = summarize(pilot, review)
    assert result["paired_reviewed"] == 1
    assert result["incomplete"] == {"P02": "missing_review", "P03": "missing_run"}
