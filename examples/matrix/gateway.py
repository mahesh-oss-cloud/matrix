"""Loopback-only example. Supply MATRIX_GATEWAY_TOKEN through the environment."""

import os
from wsgiref.simple_server import WSGIRequestHandler, make_server

from matrixlab import Gateway


class QuietHandler(WSGIRequestHandler):
    def log_message(self, format, *args):
        """Keep request paths out of demo logs."""


if __name__ == "__main__":
    app = Gateway(lambda _: "Ticket received.", token=os.environ["MATRIX_GATEWAY_TOKEN"])
    with make_server("127.0.0.1", 8765, app, handler_class=QuietHandler) as server:
        server.serve_forever()
