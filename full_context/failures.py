"""Evidence used to decide whether the same experiment task can be retried."""

import errno
from http.client import IncompleteRead
import socket
from urllib.error import HTTPError, URLError

from requests import exceptions as requests_errors


def retryable_infrastructure(error):
    """Require a transport exception or an explicit transient service status."""
    if isinstance(error, HTTPError):
        status = error.code
    elif isinstance(error, requests_errors.HTTPError) and error.response is not None:
        status = error.response.status_code
    else:
        status = None
    if status is not None:
        # A generic 500 can be a deterministic application error on this
        # particular input. Its status alone does not establish transience.
        return status in {408, 429, 502, 503, 504}
    if isinstance(error, URLError):
        return retryable_infrastructure(error.reason)
    if isinstance(error, socket.gaierror):
        return error.errno == socket.EAI_AGAIN
    if isinstance(error, (requests_errors.SSLError, requests_errors.ProxyError)):
        return False
    if isinstance(error, (TimeoutError, ConnectionError, IncompleteRead,
                          requests_errors.ConnectionError, requests_errors.Timeout,
                          requests_errors.ChunkedEncodingError)):
        return True
    return isinstance(error, OSError) and error.errno in {
        errno.ETIMEDOUT, errno.ENETUNREACH, errno.EHOSTUNREACH,
    }
