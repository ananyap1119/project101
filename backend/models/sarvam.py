"""Sarvam AI client — the voice layer.

* **Saarika** speech-to-text (Indian languages, code-mixed speech)
* **Sarvam chat** for intent extraction and for phrasing the spoken reply
* **Bulbul** text-to-speech

All three need ``SARVAM_API_KEY``. Without it the client refuses to construct
(:class:`SarvamNotConfiguredError`) — there are no canned transcripts or fake
replies, so the voice endpoints fail loudly instead of pretending to work.
"""
from __future__ import annotations

import base64
import json as _json_mod
import logging
import re
import time
import uuid
from datetime import date

import httpx

from backend.config import Settings, get_settings
from backend.models.llm import ModelResponse

log = logging.getLogger(__name__)

SARVAM_BASE = "https://api.sarvam.ai/v1"
SARVAM_API_BASE = "https://api.sarvam.ai"  # Saarika / Bulbul live outside /v1

_JSON_CT = {"Content-Type": "application/json; charset=utf-8"}

# Sarvam does not publish per-token chat pricing; this is an estimate used only
# for the live cost meter and is labelled as such in the README.
_IN_USD_PER_TOK = 0.15 / 1_000_000
_OUT_USD_PER_TOK = 0.60 / 1_000_000


class SarvamNotConfiguredError(RuntimeError):
    """SARVAM_API_KEY is not set."""

def _json_bytes(obj: object) -> bytes:
    """Encode object as UTF-8 JSON bytes — avoids Windows charmap issues with httpx json=."""
    return _json_mod.dumps(obj, ensure_ascii=False).encode("utf-8")


def _dedup_reply(text: str) -> str:
    """Remove repeated sentences — guards against Sarvam-M repetition loops."""
    parts = re.split(r"(?<=[।.!?])\s+", text.strip())
    seen: list[str] = []
    for p in parts:
        p = p.strip()
        if p and p not in seen:
            seen.append(p)
        if len(seen) >= 2:   # hard cap: 2 sentences max
            break
    return " ".join(seen) if seen else text[:120]


_TRAIN_NUMBER_WORDS = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "won": "1",
    "two": "2", "too": "2", "to": "2",
    "three": "3", "tree": "3",
    "four": "4", "for": "4",
    "five": "5",
    "six": "6", "sex": "6",
    "seven": "7",
    "eight": "8", "ate": "8",
    "nine": "9",
    "twenty": "2", "thirty": "3", "forty": "4", "fifty": "5",
    "sixty": "6", "seventy": "7", "eighty": "8", "ninety": "9",
    "baais": "22", "bais": "22", "teis": "23", "chaubees": "24",
    "pachis": "25", "chabbis": "26", "sattais": "27", "athais": "28",
    "untees": "29",
    "shunya": "0", "sunya": "0", "ek": "1", "do": "2", "teen": "3",
    "char": "4", "chaar": "4", "panch": "5", "paanch": "5", "che": "6",
    "chhe": "6", "chhah": "6", "saat": "7", "aath": "8", "nau": "9",
    "जीरो": "0", "ज़ीरो": "0", "शून्य": "0", "सुन्य": "0", "ओ": "0",
    "एक": "1", "वन": "1", "वान": "1",
    "दो": "2", "टू": "2", "टु": "2",
    "तीन": "3", "थ्री": "3",
    "चार": "4", "फोर": "4", "फ़ोर": "4",
    "पांच": "5", "पाँच": "5", "फाइव": "5",
    "छः": "6", "छह": "6", "छे": "6", "सिक्स": "6",
    "सात": "7", "सेवन": "7",
    "आठ": "8", "एट": "8",
    "नौ": "9", "नाइन": "9",
    "ಒಂದು": "1", "ಒನ್": "1",
    "ಎರಡು": "2", "ಟು": "2",
    "ಮೂರು": "3", "ತ್ರಿ": "3",
    "ನಾಲ್ಕು": "4", "ಫೋರ್": "4",
    "ಐದು": "5", "ಫೈವ್": "5",
    "ಆರು": "6", "ಸಿಕ್ಸ್": "6",
    "ಏಳು": "7", "ಸೆವನ್": "7",
    "ಎಂಟು": "8", "ಎಯ್ಟ್": "8",
    "ಒಂಬತ್ತು": "9", "ನೈನ್": "9",
}


def _language_from_script(text: str) -> str | None:
    script_ranges = (
        ("hi-IN", 0x0900, 0x097F),
        ("ta-IN", 0x0B80, 0x0BFF),
        ("te-IN", 0x0C00, 0x0C7F),
        ("kn-IN", 0x0C80, 0x0CFF),
        ("ml-IN", 0x0D00, 0x0D7F),
    )
    for language, start, end in script_ranges:
        if any(start <= ord(char) <= end for char in text):
            return language
    return None


def _train_number_from_transcript(transcript: str) -> str | None:
    """Extract a 4-5 digit train number without an LLM when possible."""
    digit_match = re.search(r"\b\d(?:[\s-]*\d){3,4}\b", transcript)
    if digit_match:
        digits = re.sub(r"\D", "", digit_match.group(0))
        if 4 <= len(digits) <= 5:
            return digits

    tokens = [
        token.strip("\"'()[]{}")
        for token in re.split(r"[\s,.;!?…।]+", transcript.lower())
        if token.strip("\"'()[]{}")
    ]
    digit_runs: list[str] = []
    current = ""
    for token in tokens:
        digit = _TRAIN_NUMBER_WORDS.get(token)
        if digit is None:
            if current:
                digit_runs.append(current)
                current = ""
            continue
        current += digit
    if current:
        digit_runs.append(current)

    for digits in digit_runs:
        if 4 <= len(digits) <= 5:
            return digits
    return None


def _build_multipart(fields: dict[str, str], file_name: str, file_bytes: bytes, file_mime: str) -> tuple[bytes, str]:
    """Build a multipart/form-data body as pure bytes — avoids httpx charmap issues on Windows."""
    boundary = uuid.uuid4().hex.encode()
    parts: list[bytes] = []
    for key, value in fields.items():
        parts.append(
            b"--" + boundary + b"\r\n"
            b'Content-Disposition: form-data; name="' + key.encode() + b'"\r\n'
            b"\r\n" + value.encode("utf-8") + b"\r\n"
        )
    parts.append(
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="file"; filename="' + file_name.encode() + b'"\r\n'
        b"Content-Type: " + file_mime.encode() + b"\r\n"
        b"\r\n" + file_bytes + b"\r\n"
    )
    parts.append(b"--" + boundary + b"--\r\n")
    return b"".join(parts), f"multipart/form-data; boundary={boundary.decode()}"


def _sniff_audio(data: bytes) -> tuple[str, str]:
    """Return (filename, mime_type) by inspecting magic bytes."""
    if data[:4] == b"RIFF":
        return "recording.wav", "audio/wav"
    if data[:4] == b"OggS":
        return "recording.ogg", "audio/ogg"
    if data[:3] in (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "recording.mp3", "audio/mpeg"
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "recording.mp4", "audio/mp4"
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "recording.webm", "audio/webm"
    return "recording.mp4", "audio/mp4"   # safe default for unknown

# Bulbul speaker ids to try, in order, per language.
_BULBUL_SPEAKERS: dict[str, list[str]] = {
    "hi-IN": ["anushka", "abhilash"],
    "en-IN": ["anushka", "abhilash"],
    "kn-IN": ["anushka", "abhilash"],
}
_BULBUL_DEFAULT_SPEAKERS = ["anushka"]


class SarvamClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        api_key = self.settings.sarvam_api_key
        if not api_key:
            raise SarvamNotConfiguredError(
                "SARVAM_API_KEY is not set; voice input, intent extraction and spoken "
                "replies are unavailable."
            )
        self.model = self.settings.sarvam_chat_model
        self._http = httpx.AsyncClient(
            base_url=SARVAM_BASE,
            headers={"api-subscription-key": api_key, "Authorization": f"Bearer {api_key}"},
            timeout=60.0,
        )
        self._api_http = httpx.AsyncClient(
            base_url=SARVAM_API_BASE,
            headers={"api-subscription-key": api_key},
            timeout=90.0,
        )

    async def aclose(self) -> None:
        await self._http.aclose()
        await self._api_http.aclose()



    async def chat(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int = 512,
        temperature: float = 0.2,
        json_mode: bool = True,
    ) -> ModelResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "reasoning_effort": None,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = await self._http.post("/chat/completions", content=_json_bytes(payload), headers=_JSON_CT)
        if r.status_code == 400 and "response_format" in r.text:
            payload.pop("response_format", None)
            r = await self._http.post("/chat/completions", content=_json_bytes(payload), headers=_JSON_CT)
        if not r.is_success:
            log.info(f"[sarvam-chat] {r.status_code} error: {r.text[:500]}")
        r.raise_for_status()
        latency_ms = int((time.perf_counter() - t0) * 1000)
        data = r.json()

        choice = data["choices"][0]
        text = choice["message"]["content"] or ""
        finish_reason = choice.get("finish_reason", "stop")
        usage = data.get("usage", {})
        inp = usage.get("prompt_tokens", 0)
        out = usage.get("completion_tokens", 0)
        usd = inp * _IN_USD_PER_TOK + out * _OUT_USD_PER_TOK
        # confidence proxy: stop→1.0, length→0.5 (ran out of budget), else→0.3
        conf = {"stop": 1.0, "length": 0.5}.get(finish_reason, 0.3)

        return ModelResponse(
            text=text,
            model=self.model,
            input_tokens=inp,
            output_tokens=out,
            latency_ms=latency_ms,
            cost_usd=round(usd, 8),
            cost_inr=round(usd * self.settings.usd_to_inr, 6),
            confidence=conf,
        )

    async def saarika_transcribe(
        self,
        audio_bytes: bytes,
        language_code: str = "hi-IN",
    ) -> dict:
        """Transcribe audio via Saarika v2.5.

        Returns {"transcript": str, "language_detected": str, "duration_seconds": float}.
        """
        fname, mime = _sniff_audio(audio_bytes)
        log.info(f"[saarika] sending {len(audio_bytes)} bytes as {fname} ({mime})")
        body, ct = _build_multipart(
            {"model": "saarika:v2.5", "language_code": language_code, "mode": "transcribe"},
            fname, audio_bytes, mime,
        )
        t0 = time.perf_counter()
        try:
            r = await self._api_http.post(
                "/speech-to-text",
                content=body,
                headers={"Content-Type": ct},
            )
        except Exception as net_exc:
            log.info(f"[saarika] network exception: {type(net_exc).__name__}: {net_exc}")
            raise
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if not r.is_success:
            log.info(f"[saarika] {r.status_code} error: {r.text[:500]}")
            r.raise_for_status()
        resp = r.json()
        transcript = " ".join((resp.get("transcript") or "").split())  # normalise whitespace
        lang_detected = resp.get("language_code", language_code)
        log.info(f"  [saarika] {transcript!r} lang={lang_detected} {latency_ms}ms")
        return {
            "transcript": transcript,
            "language_detected": lang_detected,
            "duration_seconds": float(resp.get("duration_seconds") or 0.0),
        }

    async def bulbul_synthesize(
        self,
        text: str,
        language_code: str = "hi-IN",
        speaker: str = "",   # empty = use first (female) speaker for the language
        pace: float = 0.92,
    ) -> bytes:
        """Synthesise speech via Bulbul v2.  Returns raw WAV bytes."""
        speakers = _BULBUL_SPEAKERS.get(language_code, _BULBUL_DEFAULT_SPEAKERS)
        if not speaker or speaker not in speakers:
            speaker = speakers[0]   # always female — female voices listed first
        payload = {
            "text": text[:2500],
            "target_language_code": language_code,
            "speaker": speaker,
            "model": "bulbul:v2",
            "pace": pace,
            "output_audio_codec": "wav",
        }
        t0 = time.perf_counter()
        r = await self._api_http.post("/text-to-speech", content=_json_bytes(payload), headers=_JSON_CT)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        if not r.is_success:
            log.info(f"[bulbul] {r.status_code} error: {r.text[:500]}")
            # Retry with next-best speaker
            if len(speakers) > 1:
                payload["speaker"] = speakers[1]
                r = await self._api_http.post("/text-to-speech", content=_json_bytes(payload), headers=_JSON_CT)
            if not r.is_success:
                r.raise_for_status()
        audios = r.json().get("audios") or []
        if not audios:
            log.info("[bulbul] empty audios in response")
            return b""
        audio_bytes = base64.b64decode(audios[0])
        log.info(f"  [bulbul] {len(audio_bytes)} bytes in {latency_ms}ms")
        return audio_bytes

    async def extract_intent(self, transcript: str) -> dict:
        """Unified intent extraction for all supported tasks from any Indian language.

        Returns a dict with keys:
          task, reply_language, confidence,
          train_number (train_status), city (weather),
          product (blinkit), team (cricket).
        """
        system = """\
You are a voice command parser for an Indian AI assistant that handles:
  - Train live running status (NTES)
  - Train discovery between an origin and destination, with destination weather
  - Read-only Amazon and Flipkart shopping activity
  - Blinkit meal planning, missing ingredients, and weekly household restocking
  - Cricket match scores (Cricbuzz)
  - Weather lookup (wttr.in)
  - Grocery prices on Blinkit

The transcript may be in Hindi, English, Kannada, Telugu, Tamil, Malayalam, or code-mixed.
Return ONLY valid JSON — no markdown, no prose, no <think> tags:
{
  "task": "train_status" | "train_search" | "shopping_orders" | "cricket" | "weather" | "blinkit" | "blinkit_planner" | "unknown",
  "reply_language": "hi-IN" | "en-IN" | "kn-IN" | "te-IN" | "ta-IN" | "ml-IN",
  "confidence": 0.0–1.0,
  "train_number": "NNNNN" or null,
  "origin": "origin city or station in English" or null,
  "destination": "destination city or station in English" or null,
  "travel_date": "YYYY-MM-DD" or null,
  "travel_preferences": "timing/class/duration preferences in English" or null,
  "platform": "amazon" | "flipkart" | "all" or null,
  "shopping_action": "orders" | "cart" | "wishlist" | "saved_items" | "buy_again" | "browsing_history" | "invoices" or null,
  "shopping_query": "the complete requested read-only shopping action in English" or null,
  "grocery_mode": "meal_plan" | "missing_ingredients" | "household_restock" or null,
  "grocery_request": "meal, recipe, or restock request in English" or null,
  "pantry_items": ["items the user explicitly says they already have"] or [],
  "grocery_items": [
    {"name": "ingredient name", "search_query": "specific Blinkit search", "quantity": 1, "required_amount": "recipe amount", "reason": "why needed"}
  ],
  "city": "city name" or null,
  "weather_question": "specific weather aspect asked" or null,
  "product": "product name" or null,
  "cricket_query": "team name, tournament name, or match description" or null
}

Rules:
- train_search: asks to travel/go from one place to another by train or asks for train options.
  Extract origin, destination, and resolve relative dates such as today/tomorrow to YYYY-MM-DD.
  A phrase like "I am from Bangalore and want a train to Chennai tomorrow" means origin Bangalore,
  destination Chennai, task train_search.
- shopping_orders: any read-only Amazon/Flipkart account or shopping request. Set shopping_action:
  cart for cart/basket, wishlist for wish list, saved_items for saved-for-later, buy_again for repeat
  purchases, browsing_history for recently viewed/history, invoices for invoice/bill availability,
  and orders for order history/tracking/delivery. Set platform to the named site, or "all" when both
  are explicitly requested. Never reinterpret cart, wishlist, or history as orders.
  Returns, cancellations, checkout, quantity changes, and other write actions are unsupported.
- blinkit_planner: requests to cook a meal/recipe, identify missing ingredients, build a grocery cart,
  or restock a household. Use missing_ingredients when the user asks what is missing or lists pantry
  items they already own; use household_restock for weekly/home restocking; otherwise use meal_plan.
  Create a practical, complete grocery_items list in English, excluding pantry_items. Prefer common
  Indian pack sizes and cap the list at 12 essential items. quantity is ONLY the number of purchasable
  packs, must be an integer from 1 to 6, and should normally be 1. Put grams, litres, pieces, and recipe
  amounts only in required_amount, never in quantity. Examples: biryani -> basmati rice, protein/paneer,
  onions, tomatoes, curd, biryani masala,
  ginger-garlic paste, mint, coriander, cooking oil; pasta -> pasta, pasta sauce/tomatoes, garlic,
  onion, cheese, olive oil, herbs. Do not include water, salt, or optional garnish unless requested.
- train_status: mentions of train/rail/railu/gaadi/train numbers, "kahan hai", "late", "running status",
  "ಯಾವ station", "எங்கே", spoken numbers ("baais chhe nau ek" = 22691)
- cricket: "cricket", "match", "score", "IPL", "test", "wicket", "run", team/player names,
  "ODI", "T20", "finals", "ಕ್ರಿಕೆಟ್", "क्रिकेट"
- weather: "weather", "mausam", "barish", "rain", "garmi", "temperature", city + "mein kaisa",
  "ಹವಾಮಾನ", "வானிலை", "వాతావరణం"
- blinkit: "Blinkit", product names for instant delivery (milk/doodh/haalu, bread, eggs/anda,
  vegetables, fruit, groceries), "kitna ka hai" for grocery items
- train numbers: detect written digits ("22691") and spoken forms in any language
- city for weather: extract city name IN ENGLISH (e.g. "Bangalore", "Mumbai"). null if not mentioned.
- weather_question: IN ENGLISH, the specific aspect asked — "will it rain", "temperature", "humidity", etc.
  null if just general weather. Examples: "will it rain today", "is it hot", "rain chance".
- product for blinkit: extract the product name IN ENGLISH (e.g. "milk", "eggs", "bread").
- cricket_query: extract the FULL subject IN ENGLISH — team name (India, CSK), tournament (IPL, World Cup),
  or specific match description (IPL Finals 2026, India vs Australia). Include year if mentioned.
  ALWAYS write this field in English, even if the transcript is in Hindi/Kannada/Tamil.
  Examples: "IPL Finals 2026", "India vs Australia", "CSK", "World Cup final". null if general query.
- Language detection: Kannada script/words → "kn-IN", Hindi → "hi-IN",
  Telugu → "te-IN", Tamil → "ta-IN", Malayalam → "ml-IN", else "en-IN"
- confidence = 1.0 if task + params are clear, 0.7 if task clear but params inferred, 0.3 if uncertain"""

        resp = await self.chat(
            system=system,
            user=f"Current date: {date.today().isoformat()}\nTranscript: {transcript}",
            max_tokens=1536,
        )
        raw = resp.text.strip()

        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        if not text or text.startswith("<think>"):
            text = re.sub(r"<think>.*$", "", raw, flags=re.DOTALL).strip()
        if text.startswith("```"):
            text = "\n".join(text.split("\n")[1:]).rstrip("`").strip()

        try:
            result = _json_mod.loads(text)
            script_language = _language_from_script(transcript)
            if script_language:
                result["reply_language"] = script_language
            fallback_train_number = _train_number_from_transcript(transcript)
            if result.get("task") == "train_status" and fallback_train_number:
                result["train_number"] = fallback_train_number
                result["confidence"] = max(float(result.get("confidence") or 0.0), 0.9)
            log.info(f"  [intent] {result}")
            return result
        except _json_mod.JSONDecodeError:
            pass

        for candidate in (text + "}", text + '", "confidence": 0.5}'):
            try:
                result = _json_mod.loads(candidate)
                if "task" in result:
                    script_language = _language_from_script(transcript)
                    if script_language:
                        result["reply_language"] = script_language
                    fallback_train_number = _train_number_from_transcript(transcript)
                    if result.get("task") == "train_status" and fallback_train_number:
                        result["train_number"] = fallback_train_number
                        result["confidence"] = max(float(result.get("confidence") or 0.0), 0.9)
                    log.info(f"  [intent] rescued {result}")
                    return result
            except _json_mod.JSONDecodeError:
                pass

        task_m  = re.search(r'"task"\s*:\s*"([^"]+)"', raw)
        lang_m  = re.search(r'"reply_language"\s*:\s*"([^"]+)"', raw)
        conf_m  = re.search(r'"confidence"\s*:\s*([\d.]+)', raw)
        if task_m:
            return {
                "task":           task_m.group(1),
                "reply_language": lang_m.group(1) if lang_m else "hi-IN",
                "confidence":     float(conf_m.group(1)) if conf_m else 0.5,
                "train_number":     None,
                "origin":           None,
                "destination":      None,
                "travel_date":      None,
                "travel_preferences": None,
                "platform":         None,
                "shopping_action":  None,
                "shopping_query":   None,
                "grocery_mode":     None,
                "grocery_request":  None,
                "pantry_items":     [],
                "grocery_items":    [],
                "city":             None,
                "weather_question": None,
                "product":          None,
                "cricket_query":    None,
            }

        log.info(f"  [intent] parse error: {raw[:200]!r}")
        return {"task": "unknown", "reply_language": "hi-IN", "confidence": 0.0,
                "train_number": None, "origin": None, "destination": None,
                "travel_date": None, "platform": None, "shopping_action": None,
                "shopping_query": None, "grocery_mode": None, "grocery_request": None,
                "pantry_items": [], "grocery_items": [],
                "city": None, "product": None, "cricket_query": None}

    async def generate_voice_reply(
        self,
        task_type: str,
        result_snippet: str,
        reply_language: str,
        success: bool,
        user_question: str = "",
    ) -> str:
        """Use Sarvam-M to directly answer the user's question in their language."""
        if not success or not result_snippet.strip():
            return {
                "hi-IN": "Kaam nahi ho paya. Thodi der baad dobara try karein.",
                "kn-IN": "Kaarya aagalyilla. Swalpa samayadanantara matte try maadi.",
                "ta-IN": "Seyal nadakkavillai. Thayavu seithu meedum muyarchi seyyungal.",
                "te-IN": "Pani jarigindi ledu. Daya cheshu malli prayatninchandi.",
                "ml-IN": "Pravshanam nadannilla. Daya vech veeendum shramikkuka.",
            }.get(reply_language, "Sorry, could not complete the task. Please try again.")

        if task_type == "train_search":
            count_match = re.search(r"^(\d+) trains found", result_snippet, re.I)
            option_pattern = re.compile(
                r"^(\d{5})\s+(.+?):\s+(\d{2}:\d{2})\s+from\s+.+?,\s+"
                r"arrives\s+(\d{2}:\d{2})\s+at\s+.+?,\s+duration\s+(\d{2}:\d{2})",
                re.I | re.M,
            )
            options = option_pattern.findall(result_snippet)[:3]
            if options:
                count = count_match.group(1) if count_match else str(len(options))
                if reply_language == "kn-IN":
                    intro = f"ಒಟ್ಟು {count} ರೈಲುಗಳು ಸಿಕ್ಕಿವೆ."
                    details = [
                        f"{number} {name} ರೈಲು {departure} ಗಂಟೆಗೆ ಹೊರಟು {arrival} ಗಂಟೆಗೆ "
                        f"ತಲುಪುತ್ತದೆ, ಪ್ರಯಾಣ ಸಮಯ {duration}."
                        for number, name, departure, arrival, duration in options
                    ]
                elif reply_language == "hi-IN":
                    intro = f"कुल {count} ट्रेनें मिली हैं।"
                    details = [
                        f"{number} {name} ट्रेन {departure} बजे चलकर {arrival} बजे पहुंचती है, "
                        f"यात्रा समय {duration} है।"
                        for number, name, departure, arrival, duration in options
                    ]
                else:
                    intro = f"I found {count} trains."
                    details = [
                        f"{number} {name} departs at {departure}, arrives at {arrival}, and takes {duration}."
                        for number, name, departure, arrival, duration in options
                    ]
                text = " ".join([intro, *details])
                safe_log = text.encode("ascii", errors="backslashreplace").decode("ascii")
                log.info(f"  [voice_reply] {safe_log!r}")
                return text

        system = (
            f"You are a clear Indian voice assistant. Reply only in {reply_language}, using its "
            "native script rather than romanization. Give a complete but concise spoken answer in "
            "2 to 4 sentences. For train searches, mention the total count and the first three train "
            "options, including train number, name, departure time, arrival time, and duration. "
            "Preserve every number and time exactly. Do not output JSON, markdown, labels, or bullet "
            "characters. Never repeat the question."
        )
        question_part = f'Question: "{user_question}"\n' if user_question else ""
        # Keep snippet short — large input causes repetition loops
        snippet = result_snippet[:1600]
        try:
            resp = await self.chat(
                system=system,
                user=f"{question_part}Facts: {snippet}",
                max_tokens=320,
                temperature=0.0,
                json_mode=False,
            )
            raw_reply = re.sub(r"<think>.*?</think>", "", resp.text, flags=re.DOTALL).strip()
            try:
                parsed_reply = _json_mod.loads(raw_reply)
                if isinstance(parsed_reply, dict):
                    trains = parsed_reply.get("trains")
                    if task_type == "train_search" and isinstance(trains, list) and trains:
                        total = parsed_reply.get("total_count") or parsed_reply.get("total_found") or len(trains)
                        phrases: list[str] = []
                        for train in trains[:3]:
                            if not isinstance(train, dict):
                                continue
                            number = train.get("number", "")
                            name = train.get("name", "")
                            departure = train.get("departure_time", "")
                            arrival = train.get("arrival_time", "")
                            duration = train.get("duration", "")
                            if reply_language == "kn-IN":
                                phrases.append(
                                    f"{number} {name} ರೈಲು {departure} ಗಂಟೆಗೆ ಹೊರಟು {arrival} ಗಂಟೆಗೆ "
                                    f"ತಲುಪುತ್ತದೆ, ಪ್ರಯಾಣ ಸಮಯ {duration}"
                                )
                            elif reply_language == "hi-IN":
                                phrases.append(
                                    f"{number} {name} ट्रेन {departure} बजे चलकर {arrival} बजे पहुंचती है, "
                                    f"यात्रा समय {duration} है"
                                )
                            else:
                                phrases.append(
                                    f"{number} {name} departs at {departure}, arrives at {arrival}, "
                                    f"and takes {duration}"
                                )
                        intro = {
                            "kn-IN": f"ಒಟ್ಟು {total} ರೈಲುಗಳು ಸಿಕ್ಕಿವೆ.",
                            "hi-IN": f"कुल {total} ट्रेनें मिली हैं।",
                        }.get(reply_language, f"I found {total} trains.")
                        raw_reply = intro + " " + ". ".join(phrases) + "."
                    else:
                        raw_reply = str(
                            parsed_reply.get("response")
                            or parsed_reply.get("reply")
                            or parsed_reply.get("text")
                            or raw_reply
                        )
            except _json_mod.JSONDecodeError:
                wrapped = re.search(r'"(?:response|reply|text)"\s*:\s*"([^"]+)', raw_reply)
                if wrapped:
                    raw_reply = wrapped.group(1)
            text = _dedup_reply(raw_reply.strip())
            if reply_language == "kn-IN" and text.lower().startswith("haan"):
                text = "haudu" + text[4:]
            text = text.strip()[:1200]
            if text:
                safe_log = text.encode("ascii", errors="backslashreplace").decode("ascii")
                log.info(f"  [voice_reply] {safe_log!r}")
                return text
        except Exception as exc:
            log.info(f"  [voice_reply] generation failed: {exc}")

        return {
            "hi-IN": "Kaam ho gaya. Result mil gaya.",
            "kn-IN": "Kaarya aagide. Result sigiide.",
            "en-IN": "Done. Result found.",
        }.get(reply_language, "Task completed.")
