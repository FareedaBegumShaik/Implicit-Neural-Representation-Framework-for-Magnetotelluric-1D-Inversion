"""Compatibility entry point for the single-truth INR equivalence test.

New work should normally invoke ``scripts/equivalence_test.py``; this filename
is retained so existing local commands continue to work.
"""

from _cli import equivalence


if __name__ == "__main__":
    equivalence()
