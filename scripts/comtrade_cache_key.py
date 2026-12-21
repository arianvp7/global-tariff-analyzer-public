"""Print the key of the CI cache that holds the UN Comtrade download, as `key=<key>`.

CI appends the line to $GITHUB_OUTPUT. The key is `comtrade.cache_key()`: a
hash of the 44 calls and of the layout of the three files, so the download is
repeated only when it would give different files.
"""

from __future__ import annotations

from tariffstudy import comtrade


def main() -> None:
    print(f"key={comtrade.cache_key()}")


if __name__ == "__main__":
    main()
