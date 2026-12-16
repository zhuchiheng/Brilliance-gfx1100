"""Brilliance release versions: one parser and one ordering for every Python tool.

Releases up to 0.4.6 used semantic versions (0.3.0-alpha.1 ... 0.4.6, and candidates such as
0.4.0-rc1). Releases after 0.4.6 use the ship date, YYYY.MM.DD, as the version and v<version> as the
tag (the owner's decision, 2026-12-12; README, "Updating", "Version names"). For example, 2026.12.13
is tagged v2026.12.13.

Both kinds have three dot-separated numbers and an optional "-<pre-release>" suffix, so one rule orders
them all: the numbers compare as integers (2026 > 0, so every date version is newer than every 0.x),
and a pre-release sorts just below its release, its dot-separated parts compared as in semantic
versioning (numbers numerically, below words; words by code point). Windows' updater
(win/libexec/update.ps1, ConvertTo-UpdVersion and Compare-UpdVersion) implements the same rule, and
brl_version_test.py checks that both give the same order.

A date version is written with a four-digit year from 2026 and a two-digit month and day
(2027.01.05, not 2027.1.5), and must be a real calendar date. Two releases cannot share a date: the
snapshot and publish tools refuse a version that is not newer than the previous release, so a second
release on the same day is refused (ship it under the next day's date). A release candidate may carry
a suffix (2026.12.13-rc1), which sorts below 2026.12.13.

    python -I win/tools/brl_version.py VERSION [VERSION ...]   parse and print each, in order
"""
import datetime
import re
import sys

# The last semantic-version release; every release after it uses a date version.
LAST_SEMVER = "0.4.6"
FIRST_DATE_YEAR = 2026

_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?")
_DATE_RE = re.compile(r"(\d{4})\.(\d{2})\.(\d{2})")


class Version:
    """A parsed release version. Compare with <, ==, sorted(); str() gives the text without a "v"."""

    __slots__ = ("text", "numbers", "pre")

    def __init__(self, text, numbers, pre):
        self.text, self.numbers, self.pre = text, numbers, pre

    def __str__(self):
        return self.text

    def __repr__(self):
        return "Version(%r)" % self.text

    @property
    def is_date(self):
        """True for a ship-date version (2026.12.13, or 2026.12.13-rc1)."""
        return date_of(self) is not None

    @property
    def release(self):
        """The version without its pre-release suffix."""
        return self.text.split("-", 1)[0]

    def _cmp(self, other):
        return compare(self, other)

    def __eq__(self, other):
        return isinstance(other, Version) and compare(self, other) == 0

    def __ne__(self, other):
        return not self.__eq__(other)

    def __lt__(self, other):
        return compare(self, other) < 0

    def __le__(self, other):
        return compare(self, other) <= 0

    def __gt__(self, other):
        return compare(self, other) > 0

    def __ge__(self, other):
        return compare(self, other) >= 0

    def __hash__(self):
        return hash((self.numbers, self.pre))


def parse(text):
    """A Version for "1.2.3", "v1.2.3", "0.3.0-alpha.5" or "2026.12.13"; None for anything else."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if s.startswith("v"):
        s = s[1:]
    m = _VERSION_RE.fullmatch(s)
    if not m:
        return None
    return Version(s, (int(m.group(1)), int(m.group(2)), int(m.group(3))), m.group(4) or "")


def _pre_cmp(x, y):
    xs, ys = x.split("."), y.split(".")
    for a, b in zip(xs, ys):
        an, bn = a.isdigit(), b.isdigit()
        if an and bn:
            if int(a) != int(b):
                return -1 if int(a) < int(b) else 1
            continue
        if an:
            return -1
        if bn:
            return 1
        if a != b:
            return -1 if a < b else 1
    return (len(xs) > len(ys)) - (len(xs) < len(ys))


def compare(a, b):
    """-1, 0 or 1. Accepts Version objects or strings (a string that does not parse raises ValueError)."""
    a, b = _need(a), _need(b)
    if a.numbers != b.numbers:
        return -1 if a.numbers < b.numbers else 1
    if a.pre == b.pre:
        return 0
    if not a.pre:
        return 1
    if not b.pre:
        return -1
    return _pre_cmp(a.pre, b.pre)


def _need(v):
    if isinstance(v, Version):
        return v
    p = parse(v)
    if p is None:
        raise ValueError("not a release version: %r" % (v,))
    return p


def date_of(version):
    """The datetime.date a ship-date version names, or None (a semantic version, or not a real date)."""
    v = version if isinstance(version, Version) else parse(version)
    if v is None:
        return None
    m = _DATE_RE.fullmatch(v.release)
    if not m:
        return None
    year, month, day = (int(g) for g in m.groups())
    if year < FIRST_DATE_YEAR:
        return None
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def date_version(day):
    """The version for a ship date: datetime.date(2026, 12, 13) -> "2026.12.13"."""
    return "%04d.%02d.%02d" % (day.year, day.month, day.day)


def problems_for_release(version, previous=None):
    """Why `version` cannot be the next release after `previous` (both strings or Versions); [] if it can.

    The rules: it parses; it is a ship-date version (every release after 0.4.6); and it is newer than the
    previous release, so a second release with the same date is refused."""
    v = version if isinstance(version, Version) else parse(version)
    if v is None:
        return ["%r is not a release version (YYYY.MM.DD, e.g. 2026.12.13)" % (version,)]
    out = []
    if not v.is_date:
        out.append("%s is not a ship-date version: releases after %s use YYYY.MM.DD, a real date from %d "
                   "with a two-digit month and day (e.g. 2026.12.13)" % (v, LAST_SEMVER, FIRST_DATE_YEAR))
    if previous is not None:
        p = previous if isinstance(previous, Version) else parse(previous)
        if p is None:
            out.append("the previous release's version %r does not parse" % (previous,))
        elif compare(v, p) <= 0:
            same = v.release == p.release
            out.append("%s is not newer than the previous release %s%s" % (
                v, p, ": two releases cannot share a ship date; use the next day's date" if same else ""))
    return out


def main(argv):
    if not argv:
        print(__doc__.strip().splitlines()[-1].strip())
        return 2
    vs = []
    for a in argv:
        v = parse(a)
        if v is None:
            print("%s: not a release version" % a)
            return 1
        vs.append(v)
    for v in sorted(vs):
        d = date_of(v)
        print("%-24s %s" % (v, ("date %s" % d.isoformat()) if d else "semantic"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
