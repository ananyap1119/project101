import pytest

from backend.bench.tasks import FIXTURES_DIR, BenchTask, contains_fact, load_suite


def test_numbers_match_whole_not_as_substrings() -> None:
    assert contains_fact("running late by 18 minutes", "18")
    assert not contains_fact("running late by 180 minutes", "18")
    assert not contains_fact("train 12180", "18")
    assert contains_fact("Subtotal: ₹1,299.00", "1299")
    assert contains_fact("departs at 06:00", "06:00")
    assert not contains_fact("departs at 16:00", "6:00")


def test_text_facts_are_case_and_whitespace_insensitive() -> None:
    assert contains_fact("It is at  ITARSI   Jn", "itarsi jn")
    assert contains_fact("ट्रेन समय पर चल रही है", "समय पर")


def test_answer_needs_every_group_but_any_spelling() -> None:
    task = BenchTask(id="t", site="rail", title="t", goal="g", path="rail/index.html",
                     expect=[["nagpur", "नागपुर"], ["on time", "समय पर"]])
    assert task.answer_ok("Nagpur Jn, running on time")
    assert task.answer_ok("नागपुर, समय पर")
    assert not task.answer_ok("Nagpur Jn, late by 5 minutes")
    assert not task.answer_ok("")
    assert task.success("anything") is False  # agents must report an answer; no early exit


def test_fixture_suite_is_well_formed() -> None:
    meta, tasks = load_suite("fixtures")
    assert meta["suite"] == "fixtures"
    assert len(tasks) == 8
    assert len({task.id for task in tasks}) == len(tasks)
    assert {task.site for task in tasks} == {"rail", "shop", "grocery"}
    assert {task.language for task in tasks} == {"en", "hi"}
    for task in tasks:
        assert (FIXTURES_DIR / task.path).is_file(), task.id
        assert task.expect, task.id
        assert not task.site_preflight and not task.early_exit
        # Each reference solution ends by reporting an answer the checker accepts.
        assert "done" in task.script[-1], task.id
        assert task.answer_ok(task.script[-1]["done"]), task.id
        assert len(task.script) <= task.max_steps


def test_live_suite_is_read_only_and_uses_real_urls() -> None:
    meta, tasks = load_suite("live")
    assert meta["suite"] == "live"
    for task in tasks:
        assert task.url.startswith("https://") and not task.is_fixture
        assert task.expect_regex and not task.script
        assert not task.allow_manual_login


def test_unknown_suite_is_rejected() -> None:
    with pytest.raises(ValueError):
        load_suite("nope")


def test_json_shaped_answers_read_like_prose() -> None:
    # A DOM-agent answer from a real run; it is correct and must pass.
    answer = '{"train_number": "22691", "current_station": "Nagpur Jn (NGP)", "running_on_time": true}'
    task = next(t for t in load_suite("fixtures")[1] if t.id == "rail_status_hi")
    assert task.answer_ok(answer)
    assert not task.answer_ok(answer.replace("true", "false"))
    assert not task.answer_ok("Nagpur Jn — not on time, late by 5 minutes")


def test_listing_everything_on_the_page_does_not_pass() -> None:
    tasks = {t.id: t for t in load_suite("fixtures")[1]}
    assert tasks["rail_between"].answer_ok("12028 Shatabdi Express departs 06:00")
    assert not tasks["rail_between"].answer_ok(
        "Trains: 12658 at 22:40, 12028 at 06:00, 12608 at 06:20, 12640 at 15:10"
    )
    assert tasks["shop_price"].answer_ok("Wireless Mouse M185 — ₹599")
    assert not tasks["shop_price"].answer_ok("Wireless Mouse M185 ₹599, Gaming Mouse ₹1,149")
    assert not tasks["shop_orders"].answer_ok("Arriving tomorrow by 9 PM; mouse delivered on 28 Nov")
