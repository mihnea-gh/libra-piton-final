"""
Web entry point.

Starts the HTTP backend and web UI. The CLI entry point (`main.py`) is
unchanged and still works - both front ends drive the same ChatService.

    python serve.py
"""

from config import check_api_key
from observability import setup_logging
from web_server import run_server

if __name__ == "__main__":
    if check_api_key():
        setup_logging()
        run_server()
