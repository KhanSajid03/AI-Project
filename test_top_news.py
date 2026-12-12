import json
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from top_news import (
    Article,
    extract_article_text,
    environ,
    fetch_breaking_news,
    load_env_file,
    main,
    parse_newsdata_response,
    send_summary_email,
    summarize_article,
)


class NewsDataTests(unittest.TestCase):
    def test_parses_and_sorts_newsdata_results_newest_first(self) -> None:
        payload = {
            "status": "success",
            "results": [
                {
                    "article_id": "older",
                    "title": "Older breaking story",
                    "link": "https://one.example/older",
                    "source_id": "one.example",
                    "pubDate": "2026-10-29 10:00:00",
                    "description": "Older summary",
                },
                {
                    "article_id": "newer",
                    "title": "Newer breaking story",
                    "link": "https://two.example/newer",
                    "source_id": "two.example",
                    "pubDate": "2026-10-29 12:00:00",
                },
            ],
        }

        articles = parse_newsdata_response(payload)

        self.assertEqual(
            [article.title for article in articles],
            ["Newer breaking story", "Older breaking story"],
        )
        self.assertEqual(articles[0].source, "two.example")

    def test_fetches_us_english_breaking_news_without_unsupported_timeframe(self) -> None:
        payload = json.dumps({"status": "success", "results": []}).encode()
        with patch(
            "top_news.urllib.request.urlopen",
            return_value=BytesIO(payload),
        ) as urlopen:
            articles = fetch_breaking_news("test-token")

        self.assertEqual(articles, [])
        request = urlopen.call_args.args[0]
        self.assertIn("newsdata.io/api/1/latest", request.full_url)
        self.assertIn("apikey=test-token", request.full_url)
        self.assertIn("country=us", request.full_url)
        self.assertIn("language=en", request.full_url)
        self.assertIn("category=breaking", request.full_url)
        self.assertNotIn("timeframe=", request.full_url)
        self.assertIn("size=10", request.full_url)
        self.assertIn("removeduplicate=1", request.full_url)


class ArticleSummaryTests(unittest.TestCase):
    def test_sends_summary_to_configured_brevo_recipient(self) -> None:
        response = BytesIO(json.dumps({"messageId": "brevo-message-id"}).encode())
        with patch("top_news.urllib.request.urlopen", return_value=response) as urlopen:
            message_id = send_summary_email("Daily summary text", "test-brevo-key")

        self.assertEqual(message_id, "brevo-message-id")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.brevo.com/v3/smtp/email")
        self.assertEqual(request.get_header("Api-key"), "test-brevo-key")
        sent_body = json.loads(request.data)
        self.assertEqual(
            sent_body["sender"]["email"],
            "sajidkhanmn03@gmail.com",
        )
        self.assertEqual(
            sent_body["to"],
            [
                {"email": "sajid.khan.mn@gmail.com"},
                {"email": "shyem@hotmail.com"},
            ],
        )
        self.assertEqual(sent_body["textContent"], "Daily summary text")

    def test_loads_env_file_without_overriding_existing_environment(self) -> None:
        with TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "# API configuration\n"
                "OPENAI_API_KEY='file-key'\n"
                "OPENAI_MODEL=gpt-test\n",
                encoding="utf-8",
            )
            with patch.dict(
                "top_news.environ",
                {"OPENAI_API_KEY": "existing-key"},
                clear=True,
            ):
                load_env_file(env_path)

                self.assertEqual(
                    environ["OPENAI_API_KEY"],
                    "existing-key",
                )
                self.assertEqual(
                    environ["OPENAI_MODEL"],
                    "gpt-test",
                )

    def test_extracts_article_paragraphs_without_navigation(self) -> None:
        document = """
        <html><body>
          <nav><p>Navigation text should not be included.</p></nav>
          <article>
            <h1>Article heading</h1>
            <p>This is the article body with enough text to be extracted.</p>
          </article>
          <script><p>Script text should not be included.</p></script>
        </body></html>
        """

        text = extract_article_text(document)

        self.assertIn("Article heading", text)
        self.assertIn("This is the article body", text)
        self.assertNotIn("Navigation text", text)
        self.assertNotIn("Script text", text)

    def test_sends_source_grounded_prompt_to_openai_responses_api(self) -> None:
        article = Article(
            "Example headline",
            "https://example.com/story",
            "Example News",
            datetime(2026, 10, 23, 10, 0, tzinfo=timezone.utc),
        )
        response = BytesIO(
            json.dumps(
                {
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "A concise article summary.",
                                }
                            ],
                        }
                    ]
                }
            ).encode()
        )

        with patch("top_news.urllib.request.urlopen", return_value=response) as urlopen:
            summary = summarize_article(article, "Verified article text.", "test-key", "test-model")

        self.assertEqual(summary, "A concise article summary.")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        sent_body = json.loads(request.data)
        self.assertEqual(sent_body["model"], "test-model")
        self.assertIn("Verified article text.", sent_body["input"])

    def test_main_writes_five_source_linked_summaries(self) -> None:
        published = datetime.now(timezone.utc)
        headlines = [
            "Earthquake disrupts transport in Peru",
            "Central bank raises rates after inflation report",
            "New telescope discovers distant planet",
            "Wildfire prompts evacuation in coastal town",
            "National team wins international football final",
        ]
        articles = [
            Article(
                title,
                f"https://example.com/story-{index}",
                "Example News",
                published,
            )
            for index, title in enumerate(headlines)
        ]
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "summary.txt"
            output = StringIO()
            errors = StringIO()
            with (
                patch.dict(
                    "top_news.environ",
                    {
                        "OPENAI_API_KEY": "openai-test-key",
                        "NEWSDATA_API_KEY": "newsdata-test-key",
                        "BREVO_API_KEY": "brevo-test-key",
                    },
                    clear=True,
                ),
                patch("top_news.fetch_breaking_news", return_value=articles),
                patch("top_news.send_summary_email", return_value="brevo-message-id") as send_email,
                patch(
                    "top_news.fetch_article_text",
                    return_value="Verified article content.",
                ),
                patch(
                    "top_news.summarize_article",
                    side_effect=lambda article, *_: f"Summary for {article.title}.",
                ),
                redirect_stdout(output),
                redirect_stderr(errors),
            ):
                result = main(["--output", str(output_path)])

            summary_file = output_path.read_text(encoding="utf-8")

        self.assertEqual(result, 0)
        self.assertEqual(summary_file.count("   Summary:"), 5)
        self.assertIn("https://example.com/story-", summary_file)
        self.assertIn("Summary for Earthquake disrupts transport in Peru.", summary_file)
        self.assertEqual(
            send_email.call_args.args[0],
            summary_file,
        )
        self.assertEqual(send_email.call_args.args[1], "brevo-test-key")


if __name__ == "__main__":
    unittest.main()
