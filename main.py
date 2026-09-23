"""Convenience launcher so `python main.py "..."` works as well as `python -m app.main`."""

from app.main import main

if __name__ == "__main__":
    raise SystemExit(main())
