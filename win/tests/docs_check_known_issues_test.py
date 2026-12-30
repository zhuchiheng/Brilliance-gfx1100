#!/usr/bin/env python3
"""Exercise the known-issue schema and the public evidence links in SUPPORT.md, and --release's
placeholder rule."""
from pathlib import Path
import sys
import unittest

ROOT = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "win" / "tools"))
import docs_check


HEADER = (
    "# Fixture\n"
    "\n"
    "## Known issues\n"
    "\n"
    "One table tracks support limits.\n"
    "\n"
    "| Issue or limit | Owner | Evidence | Status | Next check |\n"
    "|---|---|---|---|---|\n"
)
ROW = ["GPU stop", "Windows lifecycle", "[Stop record](#record)", "open", "Run the stop matrix"]


def findings(*rows):
    text = HEADER + "".join("| " + " | ".join(row) + " |\n" for row in rows)
    return validate(text + "\n### Record\n")


def validate(text):
    report = docs_check.Report()
    docs_check.check_known_issues(enumerate(text.splitlines(), 1), report)
    return report.errors


class KnownIssuesTest(unittest.TestCase):
    def test_open_row_needs_an_outstanding_check(self):
        for resolution in ("Fixed in 0.4.2", "Fixed: retested"):
            self.assertTrue(findings(ROW[:-1] + [resolution]))

    def test_valid_rows(self):
        rows = [
            ROW,
            ["A \\| B", "Packaging", "[Walkthrough](PREVIEW.md#quick-start)", "preview", "Unpack"],
            ["Audio", "HTTP", "[Vendor record](https://example.com/record)", "not supported", "Run route tests"],
            ["TP2 parity", "DeepSeek numerics", "[Trace](#record)", "explained", "Keep the fixture"],
        ]
        self.assertEqual(findings(*rows), [])

    def test_each_required_field(self):
        for index, field in enumerate(("Owner", "Evidence", "Status", "Next check"), 1):
            with self.subTest(field=field):
                incomplete = ROW.copy()
                incomplete[index] = ""
                self.assertIn(f"win/SUPPORT.md:10: known issue is missing {field}", findings(ROW, incomplete))

    def test_invalid_values(self):
        for evidence in ("pending", "[No target](#)", "[Email](mailto:record-at-example.invalid)"):
            with self.subTest(evidence=evidence):
                row = ROW[:2] + [evidence] + ROW[3:]
                self.assertIn("Evidence must include a Markdown link", findings(row)[0])
        row = ROW[:3] + ["closed"] + ROW[4:]
        self.assertIn("Status must be open, preview, not supported, or explained", findings(row)[0])
        self.assertIn("missing Next check", findings(ROW[:4] + ["<!-- pending -->"])[0])

    def test_missing_or_malformed_table(self):
        self.assertIn("missing Known issues section", validate("# Fixture\n")[0])
        self.assertIn("must have columns", validate(HEADER.replace("Next check", "Notes"))[0])
        self.assertIn("missing its Markdown separator", validate(HEADER.replace("|---|", "| |"))[0])
        self.assertIn("has no entries", findings()[0])
        self.assertIn("must have 5 columns", findings(ROW[:-1])[0])

    def test_disconnected_row(self):
        text = HEADER + "| " + " | ".join(ROW) + " |\n\n| incomplete |\n"
        self.assertIn("row is outside the table", validate(text)[0])

    def test_repository_table(self):
        path = ROOT / docs_check.KNOWN_ISSUES_DOC
        self.assertEqual(validate(path.read_text(encoding="utf-8")), [])

    def test_shipped_evidence_links(self):
        report = docs_check.Report()
        docs_check.check_link(ROOT, "win/SUPPORT.md", 1, "#known-issues", report)
        docs_check.check_link(ROOT, "win/SUPPORT.md", 2, "PREVIEW.md#quick-start", report)
        self.assertEqual(report.errors + report.warnings, [])
        docs_check.check_link(ROOT, "win/SUPPORT.md", 3, "../README.md", report)
        self.assertIn("does not resolve to the same document in the package", report.warnings[0])


class ReleaseConsistencyTest(unittest.TestCase):
    def test_table_width_ignores_escaped_pipes_and_code_blocks(self):
        table = "| A | B |\n|---|---|\n| a \\| b | c |\n| a | b | c |\n"
        report = docs_check.Report()
        docs_check.check_table_widths("guide.md", enumerate((table + "```\n" + table + "```").splitlines(), 1), report)
        self.assertEqual(report.errors, ["guide.md:4: table has 3 columns, expected 2"])

    def test_sizing_table_follows_profile(self):
        profile = "    max-model-len: 8192\n    max-num-batched-tokens: 512\n    weights-disk-tier: true"
        table = ("| Profile | Context tokens | Batch tokens | Disk tier |\n"
                 "|---|---:|---:|---|\n| `example` | 8,192 | 512 | On |\n")
        for before, after in (("8192", "32768"), ("512", "1024"), ("true", "false"), ("true", "true")):
            with self.subTest(after=after):
                report = docs_check.Report()
                docs_check.check_profile_examples(enumerate(table.splitlines(), 1),
                                                  {"example": profile.replace(before, after)}, report)
                self.assertEqual(bool(report.errors), before != after)

    def test_plugin_inventory(self):
        report = docs_check.Report()
        docs_check.check_plugin_notices("ktq\tdll\tgfx12\thome\troot\tkernels\ta.dll b.dll",
                                        "a.dll and obsolete_b.dll", report)
        self.assertEqual(len(report.errors), 1)
        self.assertIn("b.dll", report.errors[0])

    def test_recommendations_ignore_alternatives(self):
        preview = "| `one` | **Recommended** |\n| `two` | Preview |"
        report = docs_check.Report()
        docs_check.check_recommendations(preview, [{"recommended": "one"}], report)
        self.assertFalse(report.errors)
        docs_check.check_recommendations(preview, [{"recommended": "two"}], report)
        self.assertTrue(report.errors)

    def test_bundle_version_is_distinct_from_history_and_next(self):
        report = docs_check.Report()
        support = "Upgraded from `ktq-2.12.0-r0.7.4`\n| radiance-ktq (`ktq-2.13.0-r0.7.8`) |"
        docs_check.check_ktq_versions(support, {"NOTICE": "ktq-2.13.0-r0.7.8-next",
                                               "index": "ktq-2.13.0-r0.7.8"}, report)
        self.assertEqual(report.errors, ["NOTICE: missing current KTQ tag ktq-2.13.0-r0.7.8"])


class ReleasePlaceholderTest(unittest.TestCase):
    """docs_check --release refuses <!-- FILL --> placeholders (release step 2: the docs are final)."""

    def errors(self, text):
        report = docs_check.Report()
        docs_check.check_release_placeholders("README.md", enumerate(text.splitlines(), 1), report)
        return report.errors

    def test_fill_refused(self):
        errs = self.errors("| a | b |\n| Qwen | about 86 | <!-- FILL: c8 from the speed card --> |\n")
        self.assertEqual(len(errs), 1)
        self.assertIn("README.md:2: placeholder left for the release", errs[0])
        self.assertEqual(len(self.errors("x <!--FILL--> y\n")), 1)

    def test_other_comments_allowed(self):
        self.assertEqual(self.errors("<!-- pending -->\n<!-- a note -->\nFILLED in\n"), [])


if __name__ == "__main__":
    unittest.main(testRunner=unittest.TextTestRunner(stream=sys.stdout, verbosity=2))
