import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import crawler


class CrawlerTests(unittest.TestCase):
    def test_normalize_url_removes_fragment_and_resolves_relative(self):
        result = crawler.normalize_url("https://example.com/a/page", "../next#section")
        self.assertEqual(result, "https://example.com/next")

    def test_rejects_non_http_and_credentials(self):
        self.assertIsNone(crawler.normalize_url("https://example.com", "javascript:alert(1)"))
        self.assertIsNone(crawler.normalize_url("https://example.com", "https://user:pass@example.com/"))

    def test_rejects_loopback_and_private_addresses(self):
        with self.assertRaises(ValueError):
            crawler._assert_public_host("127.0.0.1")
        with self.assertRaises(ValueError):
            crawler._assert_public_host("192.168.1.10")

    def test_rejects_nonstandard_ports(self):
        self.assertIsNone(crawler.normalize_url("https://example.com", "https://example.com:8080/"))

    def test_parser_extracts_text_title_and_links(self):
        parser = crawler.PageParser()
        parser.feed("<html><title>כותרת</title><body><p>שלום עולם</p><script>secret()</script><a href='/next'>המשך</a></body></html>")
        title, text, links = parser.result()
        self.assertEqual(title, "כותרת")
        self.assertIn("שלום עולם", text)
        self.assertNotIn("secret", text)
        self.assertIn("/next", links)


if __name__ == "__main__":
    unittest.main()
