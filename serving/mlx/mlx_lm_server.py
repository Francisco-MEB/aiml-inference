"""`mlx_lm.server` with a listen backlog big enough for the club benchmark.

mlx_lm.server runs on Python's `ThreadingHTTPServer`, whose listen backlog
(`request_queue_size`) is 5. When a benchmark batch opens 8 or more connections at the same
instant, macOS refuses the ones that don't fit in the queue, and those requests fail with
"Connection reset by peer" (about 2 in every batch of 8). The server itself keeps running.
This launcher raises the backlog and then runs the unmodified mlx_lm.server with the same
arguments. No inference setting changes.

The kernel caps the backlog at `kern.ipc.somaxconn` (128 by default on macOS), the
protocol's highest user level.

  uv run --project serving/mlx --frozen python serving/mlx/mlx_lm_server.py --model <path> ...
"""
from http.server import ThreadingHTTPServer

LISTEN_BACKLOG = 1024       # clamped by the kernel to kern.ipc.somaxconn


def raise_backlog():
    ThreadingHTTPServer.request_queue_size = LISTEN_BACKLOG


def main():
    raise_backlog()
    from mlx_lm.server import main as mlx_main
    mlx_main()


if __name__ == "__main__":
    main()
