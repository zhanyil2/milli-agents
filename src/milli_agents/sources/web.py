"""One GET, for the adapters that ask an API.

What it will not do: follow a redirect (a key goes only to the address that was given), ask
this machine through a proxy (which would be handed the key), read an answer without end, or
wait without end. What it says when a request fails never holds the address or its
parameters, which may carry a key, and never the key itself where the server says it back;
the adapter adds what may be shown.
"""

from __future__ import annotations

import html
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import quote, quote_plus, urlsplit

from .. import __version__

_MOST = 64 * 2**20  # bytes of one answer
_SHOWN = 200  # characters of a refusal's own words
_REDIRECTS = (301, 302, 303, 307, 308)  # the answers that send a request on to another address


class Unanswered(Exception):
    """Why a request got no answer that can be used."""


class Answer(bytes):
    """The body of an answer. `at` is the moment by which the answer says it was made, or
    None when it says none. A copy from a cache was made before it was handed over."""

    at: datetime | None = None


def _made(headers) -> datetime | None:
    """When an answer says it was made: `Date`, less `Age` where a cache says how old its
    copy is. Both are written in whole seconds, so the making may have been up to a second
    before or after that moment: whoever reads it allows for that.

    A copy from a cache that does not say how old it is, or when it was handed over, is
    refused: taken as fresh, it would pass a bar that was still forming off as closed."""
    age = headers.get("Age")
    try:
        moment = parsedate_to_datetime(headers.get("Date") or "")
    except (TypeError, ValueError):
        moment = None
    if moment is None or moment.tzinfo is None:
        if age is not None:
            raise Unanswered("answered from a cache without a date: when its copy was made cannot be told")
        return None
    moment = moment.astimezone(UTC)
    if age is None:
        return moment
    age = age.strip()
    if not (age.isascii() and age.isdigit() and len(age) <= 10):  # ten digits are three hundred years
        raise Unanswered("answered from a cache without saying in whole seconds how old its copy is")
    try:
        return moment - timedelta(seconds=int(age))
    except OverflowError:  # older than there are years
        raise Unanswered("answered from a cache without saying in whole seconds how old its copy is") from None


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect comes back as the error it is. Where it points is not read here, so an
    address that cannot be read is no reason to fail in another way."""

    def http_error_302(self, req, fp, code, msg, headers):
        return None

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def forms(secret: str) -> list[str]:
    """The ways a server may say `secret` back: as it is, and as an address, JSON, HTML or a
    program's own notation writes it. The longest first, so that none is cleaned in part."""
    said = json.dumps(secret)[1:-1]
    found = {secret, quote(secret, safe=""), quote(secret), quote_plus(secret), said, said.replace("/", "\\/")}
    found |= {html.escape(secret), html.escape(secret, quote=False), repr(secret)[1:-1]}
    found |= {secret.encode("unicode_escape").decode("ascii")}
    found |= {re.sub("%[0-9A-F]{2}", lambda escape: escape[0].lower(), form) for form in found}
    return sorted((form for form in found if form), key=len, reverse=True)


def clean(text: str, secret: str | None) -> str:
    """`text` with `***` wherever it says `secret`, in any of its forms."""
    for form in forms(secret) if secret else ():
        text = text.replace(form, "***")
    return text


def get(
    url: str,
    headers: dict[str, str],
    *,
    timeout: float = 30.0,
    most: int = _MOST,
    within: float = 300.0,
    hide: str | None = None,
) -> Answer:
    """The body of the answer to one GET of `url`. Raises `Unanswered` for anything but a 200.

    `timeout` is how long any one wait may last, `within` how long the whole answer may take,
    and `most` how many bytes it may be. `hide` is a key that no message may say."""
    done: list = []

    def attempt() -> None:
        try:
            done.append(_get(url, headers, timeout, most, time.monotonic() + within, within, hide))
        except Exception as error:  # handed to the one who asked, below
            done.append(error)

    # A server that sends a byte now and then never runs into `timeout`. The request is made
    # on the side, so that this can stop waiting for it: what is left behind ends with the program.
    asking = threading.Thread(target=attempt, name="milli-agents-get", daemon=True)
    asking.start()
    asking.join(within)
    if not done:
        raise Unanswered(_slow(within))
    if isinstance(done[0], Exception):
        raise done[0]
    return done[0]


def _slow(within: float) -> str:
    return f"did not finish its answer within {within:g} seconds"


def _get(
    url: str, headers: dict, timeout: float, most: int, deadline: float, within: float, hide: str | None
) -> Answer:
    asked = {"Accept": "application/json", "User-Agent": f"milli-agents/{__version__}", **headers}
    handlers: list = [_NoRedirects]
    if url[:5].lower() == "http:":
        # Plain http is for this machine only, and a proxy named in the environment would
        # be sent the whole request, key and all. Over https a proxy sees the host alone.
        handlers.append(urllib.request.ProxyHandler({}))
    try:
        request = urllib.request.Request(url, headers=asked, method="GET")
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as answer:
            if answer.status != 200:
                raise Unanswered(f"answered {answer.status} {http.client.responses.get(answer.status, '')}".rstrip())
            parts: list[bytes] = []
            size = 0
            while size <= most:
                if time.monotonic() > deadline:
                    raise Unanswered(_slow(within))
                part = answer.read1(min(65536, most + 1 - size))
                if not part:
                    if answer.length:  # it said how long its answer is, and stopped short of that
                        raise Unanswered(f"broke off its answer after {size} of {size + answer.length} bytes")
                    break
                parts.append(part)
                size += len(part)
            body = Answer(b"".join(parts))
            body.at = _made(answer.headers)
    except urllib.error.HTTPError as error:
        with error:
            raise Unanswered(_refusal(error, hide)) from None
    except TimeoutError:
        raise Unanswered(f"did not answer within {timeout:g} seconds") from None
    except urllib.error.URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise Unanswered(f"did not answer within {timeout:g} seconds") from None
        why = getattr(error.reason, "strerror", None) or str(error.reason)
        raise Unanswered(f"could not be reached ({why})") from None
    except (http.client.HTTPException, OSError) as error:
        raise Unanswered(f"broke off its answer ({type(error).__name__})") from None
    except ValueError as error:  # an address or a header that a request cannot carry
        raise Unanswered(f"cannot be asked ({error})") from None
    if len(body) > most:
        size = f"{most // 2**20} MB" if most % 2**20 == 0 else f"{most} bytes"
        raise Unanswered(f"answered with more than {size}: ask for a shorter stretch of time")
    return body


def _refusal(error: urllib.error.HTTPError, hide: str | None) -> str:
    """What an answer that is not a 200 said, in one line. The key is cleaned from it before
    it is cut to length: a cut through the key would leave part of it to be seen."""
    if error.code in _REDIRECTS:
        try:
            to = urlsplit(error.headers.get("Location") or "").netloc
        except ValueError:  # an address that cannot be read
            to = ""
        return (
            f"answered {error.code}, which sends the request on to {clean(to, hide) or 'another address'}: "
            "it is not followed, so that a key goes only to the address you gave"
        )
    said = f"answered {error.code} {http.client.responses.get(error.code, '')}".rstrip()
    wait = error.headers.get("Retry-After")
    if wait:
        said += f" (it asks to wait {' '.join(clean(wait, hide).split())[:40]})"
    longest = max(map(len, forms(hide)), default=0) if hide else 0
    reads = 4 * _SHOWN + longest
    try:
        raw = error.read(reads + 1)
    except (OSError, http.client.HTTPException):
        raw = b""
    words = ""
    for cut in range(4):  # the reading may have stopped inside a character of several bytes
        try:
            words = clean(raw[: reads - cut].decode("utf-8"), hide)
            break
        except UnicodeDecodeError:  # or it is not text at all, and then none of it is shown
            continue
    if len(raw) > reads and longest:
        words = words[: -(longest - 1) or None]  # where the reading stopped, the key may have begun
    words = " ".join(words.split())
    if words:
        said += f": {words[:_SHOWN]}{'...' if len(words) > _SHOWN else ''}"
    return said
