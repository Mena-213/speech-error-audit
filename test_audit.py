import unittest

from audit import align, audit, words


class AuditTests(unittest.TestCase):
    def test_operations(self):
        self.assertEqual(align(["a"], ["b"])["sub"], 1)
        self.assertEqual(align(["a"], [])["del"], 1)
        self.assertEqual(align([], ["b"])["ins"], 1)
        self.assertEqual(align("a b c".split(), "b c d".split())["errors"], 2)

    def test_unicode(self):
        self.assertEqual(words("CAFÉ، أين؟", True), ["café", "أين"])

    def test_weighting_and_regression(self):
        rows = [
            dict(id="1", language="en", reference="one", baseline="one", candidate=""),
            dict(id="2", language="en", reference="two three four", baseline="", candidate="two three four"),
        ]
        result = audit(rows)
        self.assertEqual(result["overall"]["candidate"]["wer"], 0.25)
        self.assertEqual(result["regressions"], [{"id": "1", "extra_errors": 1}])
        with self.assertRaises(ValueError):
            audit(rows * 2)

    def test_missing_data(self):
        for rows in ([], [{}]):
            with self.assertRaises(ValueError):
                audit(rows)
