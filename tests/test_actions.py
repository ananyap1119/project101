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


def test_almost_json_is_salvaged_instead_of_wasting_the_step() -> None:
    # Real replies from a 2B local model during the benchmark.
    assert parse_action('{\n  "action":"click","x":370,"y":302"}\n</function>') == {
        "action": "click", "x": 370, "y": 302, "thought": "salvaged from malformed JSON",
    }
    typed = parse_action('{"action":"type","n":3,"text":"say \\"hi\\"","thought":"unterminated')
    assert (typed["action"], typed["n"], typed["text"]) == ("type", 3, 'say "hi"')
    assert parse_action('"action": "launch", "x": 1')["thought"] == "parse_error"


def test_baseline_maps_normalised_coordinates_to_pixels() -> None:
    from backend.agents.baseline import BaselineAgent, system_prompt
    from backend.instrumentation.meter import RunMeter

    pixels = BaselineAgent(RunMeter("t"), coordinate_space="pixels", client=object())
    grid = BaselineAgent(RunMeter("t"), coordinate_space="norm1000", client=object())
    action = {"action": "click", "x": 259, "y": 299}
    assert pixels._coords(action) == (259, 299)
    assert grid._coords(action) == (332, 239)  # the train-number field on the 1280x800 fixture
    assert grid._coords({"action": "click", "x": [500, 500]}) == (640, 400)
    assert grid._coords({"action": "click"}) is None
    assert "1280x800 pixels" in system_prompt("pixels")
    assert "0-1000 grid" in system_prompt("norm1000")


def test_surface_variations_are_normalised_for_both_agents() -> None:
    # '"key": ["Enter"]' is a real reply from the benchmark model.
    assert parse_action('{"action": "press", "key": ["Enter"]}') == {"action": "press", "key": "Enter"}
    assert parse_action('{"action": "press", "key": "enter"}')["key"] == "Enter"
    assert parse_action('{"action": "press", "key": "ArrowDown"}')["key"] == "ArrowDown"
    assert parse_action('{"action": "fill", "n": 2, "text": "milk"}')["action"] == "type"
    assert parse_action('{"action": "Navigate", "url": "https://example.com"}')["action"] == "goto"
    finished = parse_action('{"action": "finish", "result": "₹599"}')
    assert (finished["action"], finished["answer"]) == ("done", "₹599")
    assert is_uncertain(parse_action('{"action": "teleport"}'))
