from __future__ import annotations

import pytest


def main() -> None:
    code = pytest.main(["-q", "tests/test_lr6_multi_agent.py"])
    raise SystemExit(int(code))


if __name__ == "__main__":
    main()
