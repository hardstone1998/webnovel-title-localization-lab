from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_bilingual_novel_pairs_10000.py"
SPEC = importlib.util.spec_from_file_location("bilingual_builder", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


class BilingualBuilderTests(unittest.TestCase):
    def test_numpy_style_list_without_commas(self) -> None:
        self.assertEqual(MODULE.parse_list("['Drama' 'Fantasy' 'Romance']"), ["Drama", "Fantasy", "Romance"])

    def test_choose_chinese_title_by_normalized_reference(self) -> None:
        title, matched = MODULE.choose_title("诡秘之主", ["Lord of Mysteries", "诡秘之主（原著）", "诡秘之主"])
        self.assertEqual(title, "诡秘之主")
        self.assertTrue(matched)

    def test_extract_book_json_ld(self) -> None:
        page = '<script type="application/ld+json">{"@type":"Book","name":"超级神基因","author":{"name":"十二翼黑暗炽天使"}}</script>'
        record = MODULE.extract_book_json_ld(page)
        self.assertEqual(record["name"], "超级神基因")
        self.assertEqual(MODULE.value_from_ld(record, ("author",)), "十二翼黑暗炽天使")

    def test_confidence_boundaries(self) -> None:
        self.assertEqual(MODULE.confidence_tier(0.90), "high")
        self.assertEqual(MODULE.confidence_tier(0.78), "medium")
        self.assertEqual(MODULE.confidence_tier(0.77), "needs_review")


if __name__ == "__main__":
    unittest.main()
