# SPDX-License-Identifier: LGPL-3.0-or-later
# Author: Kristian Lytje

from contextlib import contextmanager
import os

from pyausaxs.integration import OutputCallback
from pyausaxs.signatures import register
from .AUSAXS import AUSAXS

register({
    "set_output_callback": ([OutputCallback], None),
    "reset_output_callback": ([], None),
})

_active_cb: OutputCallback | None = None
def set_output_callback(python_callable) -> None:
    """Redirect ausaxs stdout to *python_callable(line: str)*."""
    global _active_cb

    def _c_cb(text_bytes: bytes, length: int) -> None:
        if text_bytes:
            python_callable(text_bytes[:length].decode("utf-8", errors="replace"))

    _active_cb = OutputCallback(_c_cb)
    AUSAXS.lib().functions.set_output_callback(_active_cb)


def reset_output_callback() -> None:
    """Restore normal ausaxs stdout."""
    global _active_cb
    AUSAXS.lib().functions.reset_output_callback()
    _active_cb = None


@contextmanager
def _silenced():
    """Discard everything the backend prints, including its error messages. An active output callback is restored afterwards."""
    global _active_cb
    previous_cb = _active_cb
    set_output_callback(lambda _: None)

    # the callback only receives stdout, but errors are also written to stderr
    try:
        stderr = os.dup(2)
    except OSError: # no stderr, e.g. in a windowed application
        stderr = None
    try:
        if stderr is not None:
            devnull = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull, 2)
            os.close(devnull)
        yield
    finally:
        if stderr is not None:
            os.dup2(stderr, 2)
            os.close(stderr)
        if previous_cb is None:
            reset_output_callback()
        else:
            AUSAXS.lib().functions.set_output_callback(previous_cb)
            _active_cb = previous_cb
