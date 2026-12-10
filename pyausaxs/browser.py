# SPDX-License-Identifier: LGPL-3.0-or-later
# Author: Kristian Lytje

"""
Downloads for the WebAssembly backend in Pyodide.

The backend downloads the definition of every residue it does not know, such as a ligand, to add its implicit
hydrogens. The WebAssembly build has no libcurl, so in Pyodide the backend downloads through ``_download`` instead,
registered when the library is loaded (see ``pyausaxs.integration``). It fetches with the browser's synchronous
XMLHttpRequest, which browsers allow only in a Web Worker, where Pyodide normally runs. Anywhere else, such as on the
main thread or under Node.js, the download fails, and so does the residue, as without the handler.
"""

import ctypes as ct
import sys

from pyausaxs.signatures import register

DownloadHandler = ct.CFUNCTYPE(ct.c_bool, ct.c_char_p, ct.c_char_p)

register({
    "set_download_handler": ([DownloadHandler, ct.POINTER(ct.c_int)], None),
})


def fetch(url: str) -> bytes:
    """Download *url* with the browser, and return its contents. Raises an exception if that fails."""
    from js import XMLHttpRequest # only in Pyodide
    request = XMLHttpRequest.new()
    request.open("GET", url, False) # synchronous: the backend waits for the file
    request.responseType = "arraybuffer"
    request.send(None)
    if request.status != 200:
        raise OSError(f"HTTP status {request.status}")
    return request.response.to_bytes()


def _download(url: bytes, path: bytes) -> bool:
    # called by the backend, which an exception cannot pass through: every failure is a False
    try:
        data = fetch(url.decode("utf-8"))
        with open(path.decode("utf-8"), "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print(f"pyausaxs: could not download \"{url.decode('utf-8', errors='replace')}\": {e}", file=sys.stderr)
        return False

# kept for as long as the backend holds it; a collected callback would leave the backend calling freed memory
_handler = DownloadHandler(_download)


def register_download_handler(functions) -> None:
    """Make the backend download through the browser."""
    status = ct.c_int()
    functions.set_download_handler(_handler, ct.byref(status))
    if status.value != 0:
        raise RuntimeError(f"AUSAXS: \"set_download_handler\" failed with error code {status.value}.")
