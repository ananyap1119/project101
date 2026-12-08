from backend.agents.base import action_signature, is_uncertain, parse_action


def test_parses_plain_json() -> None:
    assert parse_action('{"action":"click","n":3}') == {"action": "click", "n": 3}


def test_parses_fenced_json_with_prose() -> None:
    text = 'Sure.\n```json\n{"action": "Type", "n": 2, "text": "12164"}\n```'
    assert parse_action(text) == {"action": "type", "n": 2, "text": "12164"}


def test_strips_think_blocks_closed_and_unclosed() -> None:
    assert parse_action('<think>hmm {"action":"wait"}</think>{"action":"press","key":"Enter"}')[
        "action"
    ] == "press"
    assert parse_action("<think>ran out of tokens")["thought"] == "parse_error"


def test_done_answer_with_braces_and_rupee_sign() -> None:
    action = parse_action('{"action":"done","answer":"Total is ₹117 {incl. tax}"}')
    assert action["answer"] == "Total is ₹117 {incl. tax}"


def test_garbage_becomes_an_uncertain_wait() -> None:
    action = parse_action("I cannot help with that")
    assert action["action"] == "wait"
    assert is_uncertain(action)
    assert is_uncertain({"action": "fly"})
    assert not is_uncertain({"action": "click", "n": 1})


def test_signature_ignores_thought() -> None:
    a = {"action": "click", "x": 10, "y": 20, "thought": "first"}
    b = {"action": "click", "x": 10, "y": 20, "thought": "second"}
    assert action_signature(a) == action_signature(b)
    assert action_signature(a) != action_signature({"action": "click", "x": 11, "y": 20})
