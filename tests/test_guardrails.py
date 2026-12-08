import pytest

from backend.agents import guardrails
from backend.agents.guardrails import GuardrailViolation


class _ManualLogin:
    allow_manual_login = True


@pytest.mark.parametrize(
    "label", ["Proceed to Buy", "Place your order", "BUY NOW", "Proceed to Pay", "Sign in", "Login"]
)
def test_purchase_and_signin_controls_are_refused(label: str) -> None:
    with pytest.raises(GuardrailViolation):
        guardrails.check_label(label)


@pytest.mark.parametrize(
    "label", ["Add to Cart", "ADD", "Search", "Orders", "Cart (1)", "Get Running Status", ""]
)
def test_ordinary_controls_are_allowed(label: str) -> None:
    guardrails.check_label(label)


def test_long_container_text_is_not_treated_as_a_control() -> None:
    guardrails.check_label("Your cart has three items. " * 5 + "Proceed to Buy")


@pytest.mark.parametrize(
    "url",
    [
        "https://www.amazon.in/gp/buy/spc/handlers/display.html",
        "http://127.0.0.1:5000/shop/checkout.html",
        "https://example.com/payment?step=2",
    ],
)
def test_purchase_pages_are_always_refused(url: str) -> None:
    with pytest.raises(GuardrailViolation):
        guardrails.check_url(url)
    with pytest.raises(GuardrailViolation):
        guardrails.check_url(url, _ManualLogin())


def test_signin_pages_refused_unless_task_allows_manual_login() -> None:
    url = "https://www.amazon.in/ap/signin?openid=1"
    with pytest.raises(GuardrailViolation):
        guardrails.check_url(url)
    guardrails.check_url(url, _ManualLogin())  # the user signs in by hand
    guardrails.check_url("https://www.amazon.in/gp/cart/view.html")


def test_password_fields_are_never_typed_into() -> None:
    with pytest.raises(GuardrailViolation):
        guardrails.check_typing("password")
    guardrails.check_typing("text")
    guardrails.check_typing("")
