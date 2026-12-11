"""Bilingual (French / English) server messages. English is the default language.

A message is a dict {"fr": ..., "en": ...}. Errors raised with such a dict as detail are answered in the language of
the request (header X-Lang, default English); messages stored for later display (analysis status, steps, DICOM
problems) keep both languages and the interface picks one.
"""
from __future__ import annotations

import json

DEFAULT_LANG = "en"


def M(fr: str, en: str) -> dict:
    return {"fr": fr, "en": en}


def is_msg(x) -> bool:
    return isinstance(x, dict) and set(x) == {"fr", "en"}


def pick(x, lang: str = DEFAULT_LANG):
    """Text of x in lang (x: bilingual dict, JSON-encoded bilingual dict, exception or plain text)."""
    if isinstance(x, BaseException):
        x = x.args[0] if len(x.args) == 1 else str(x)
    if isinstance(x, str) and x.startswith('{"fr"'):
        try:
            x = json.loads(x)
        except ValueError:
            return x
    if is_msg(x):
        return x.get(lang) or x.get(DEFAULT_LANG) or x.get("fr")
    return str(x)


def both(x) -> dict:
    """Bilingual dict from any message (plain text is used for both languages)."""
    return {"fr": pick(x, "fr"), "en": pick(x, "en")}


def stored(x) -> str:
    """Bilingual message encoded for a text column."""
    return json.dumps(both(x), ensure_ascii=False)


def lang_of(request) -> str:
    v = (request.headers.get("x-lang") or "").lower()[:2]
    return v if v in ("fr", "en") else DEFAULT_LANG
