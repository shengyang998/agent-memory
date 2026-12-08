"""Allow running via `python -m agent_memory`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
