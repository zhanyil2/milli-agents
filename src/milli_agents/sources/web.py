"""One GET, for the adapters that ask an API.

What it will not do: follow a redirect (a key goes only to the address that was given), ask
this machine through a proxy (which would be handed the key), read an answer without end, or
wait without end. What it says when a request fails never holds
the address or its parameters, which may carry a key; the adapter adds what may be shown.
"""

from __future__ import annotations

import http.client
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .. import __version__

_MOST = 64 * 2**20  # bytes of one answer
_SHOWN = 200  # characters of a refusal's own words


class Unanswered(Exception):
    """Why a request got no answer that can be used."""


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # so the redirect itself comes back, as an error


def get(url: str, headers: dict[str, str], *, timeout: float = 30.0, most: int = _MOST) -> bytes:
    """The body of the answer to one GET of `url`. Raises `Unanswered` for anything but a 200."""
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
            body = answer.read(most + 1)
    except urllib.error.HTTPError as error:
        with error:
            raise Unanswered(_refusal(error)) from None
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


def _refusal(error: urllib.error.HTTPError) -> str:
    """What an answer that is not a 200 said, in one line."""
    if 300 <= error.code < 400:
        to = urlsplit(error.headers.get("Location", "")).netloc or "another address"
        return (
            f"answered {error.code}, which sends the request on to {to}: it is not followed, "
            "so that a key goes only to the address you gave"
        )
    said = f"answered {error.code} {http.client.responses.get(error.code, '')}".rstrip()
    wait = error.headers.get("Retry-After")
    if wait:
        said += f" (it asks to wait {' '.join(wait.split())[:40]})"
    try:
        words = " ".join(error.read(4 * _SHOWN + 4).decode("utf-8").split())
    except (UnicodeDecodeError, OSError, http.client.HTTPException):
        words = ""
    if words:
        said += f": {words[:_SHOWN]}{'...' if len(words) > _SHOWN else ''}"
    return said
