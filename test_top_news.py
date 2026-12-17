import base64
import json
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
    upload_newscast_private,
)


def fake_newscast(directory: Path) -> SimpleNamespace:
    video_path = directory / "newscast.mp4"
    video_path.write_bytes(b"fake-mp4")
    return SimpleNamespace(
        script=SimpleNamespace(to_text=lambda: "[Intro] SCRIPT TEXT"),
        duration=30.0,
        video_path=video_path,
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
        self.assertIn("category=world%2Cpolitics", request.full_url)
        self.assertNotIn("timeframe=", request.full_url)
        self.assertIn("size=10", request.full_url)
        self.assertIn("removeduplicate=1", request.full_url)
        self.assertIn("prioritydomain=top", request.full_url)


class ArticleSummaryTests(unittest.TestCase):
    def test_sends_summary_to_configured_brevo_recipient(self) -> None:
        response = BytesIO(json.dumps({"messageId": "brevo-message-id"}).encode())
        with patch("top_news.urllib.request.urlopen", return_value=response) as urlopen:
            message_id = send_summary_email(
                "Daily summary text",
                "test-brevo-key",
                "sender@example.com",
                ["a@example.com", "b@example.com"],
            )

        self.assertEqual(message_id, "brevo-message-id")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.brevo.com/v3/smtp/email")
        self.assertEqual(request.get_header("Api-key"), "test-brevo-key")
        sent_body = json.loads(request.data)
        self.assertEqual(sent_body["sender"]["email"], "sender@example.com")
        self.assertEqual(
            sent_body["to"],
            [{"email": "a@example.com"}, {"email": "b@example.com"}],
        )
        self.assertEqual(sent_body["textContent"], "Daily summary text")

    def test_attaches_files_to_brevo_email_as_base64(self) -> None:
        response = BytesIO(json.dumps({"messageId": "id"}).encode())
        with TemporaryDirectory() as directory:
            video = Path(directory) / "newscast.mp4"
            video.write_bytes(b"fake-mp4")
            with patch("top_news.urllib.request.urlopen", return_value=response) as urlopen:
                send_summary_email("Text", "key", "s@example.com", ["a@example.com"], [video])

        sent_body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(
            sent_body["attachment"],
            [{"name": "newscast.mp4", "content": base64.b64encode(b"fake-mp4").decode()}],
        )

    def test_private_upload_needs_youtube_settings(self) -> None:
        newscast = SimpleNamespace(video_path=Path("newscast/newscast.mp4"))
        with patch.dict("top_news.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "YOUTUBE_CLIENT_ID"):
                upload_newscast_private(newscast)

        env = {
            "YOUTUBE_CLIENT_ID": "cid",
            "YOUTUBE_CLIENT_SECRET": "secret",
            "YOUTUBE_REFRESH_TOKEN": "refresh",
        }
        with (
            patch.dict("top_news.environ", env, clear=True),
            patch("publish_youtube.publish", return_value={"id": "vid9"}) as publish,
        ):
            url = upload_newscast_private(newscast)

        self.assertEqual(url, "https://www.youtube.com/shorts/vid9")
        self.assertEqual(
            publish.call_args.args,
            (Path("newscast"), "private", ("cid", "secret", "refresh")),
        )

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

    def _article(self) -> Article:
        return Article(
            "Example headline",
            "https://example.com/story",
            "Example News",
            datetime(2026, 10, 23, 10, 0, tzinfo=timezone.utc),
        )

    def test_sends_source_grounded_prompt_to_claude(self) -> None:
        client = MagicMock()
        client.messages.create.return_value = SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="A concise article summary."),
            ],
        )

        summary = summarize_article(
            self._article(), "Verified article text.", client, "test-model"
        )

        self.assertEqual(summary, "A concise article summary.")
        kwargs = client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "test-model")
        self.assertIn("Verified article text.", kwargs["messages"][0]["content"])

    def test_raises_when_claude_refuses(self) -> None:
        client = MagicMock()
        client.messages.create.return_value = SimpleNamespace(
            stop_reason="refusal", content=[]
        )

        with self.assertRaisesRegex(RuntimeError, "declined"):
            summarize_article(self._article(), "Article text.", client, "test-model")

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
                        "ANTHROPIC_API_KEY": "anthropic-test-key",
                        "NEWSDATA_API_KEY": "newsdata-test-key",
                        "BREVO_API_KEY": "brevo-test-key",
                        "BREVO_SENDER_EMAIL": "sender@example.com",
                        "BREVO_RECIPIENT_EMAILS": "a@example.com,b@example.com",
                    },
                    clear=True,
                ),
                patch("top_news.fetch_breaking_news", return_value=articles),
                patch("top_news.anthropic.Anthropic"),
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
                result = main(["--output", str(output_path), "--no-video"])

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
        self.assertEqual(send_email.call_args.args[2], "sender@example.com")
        self.assertEqual(
            send_email.call_args.args[3], ["a@example.com", "b@example.com"]
        )
        self.assertNotIn("a@example.com", output.getvalue())

    def _run_main_with_articles(
        self,
        articles,
        fetch_text=None,
        newscast=None,
        args=(),
        upload=None,
        send=None,
        **env_overrides,
    ):
        env = {
            "ANTHROPIC_API_KEY": "anthropic-test-key",
            "NEWSDATA_API_KEY": "newsdata-test-key",
            "BREVO_API_KEY": "brevo-test-key",
            "BREVO_SENDER_EMAIL": "sender@example.com",
            "BREVO_RECIPIENT_EMAILS": "a@example.com",
        }
        env.update(env_overrides)
        env = {key: value for key, value in env.items() if value is not None}
        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "summary.txt"
            errors = StringIO()
            with (
                patch.dict("top_news.environ", env, clear=True),
                patch("top_news.load_env_file"),
                patch("top_news.fetch_breaking_news", return_value=articles),
                patch("top_news.anthropic.Anthropic"),
                patch(
                    "top_news.send_summary_email", side_effect=send or (lambda *_a: "id")
                ) as send_email,
                patch(
                    "top_news.fetch_article_text",
                    side_effect=fetch_text or (lambda _article: "Article content."),
                ),
                patch(
                    "top_news.create_newscast",
                    side_effect=newscast or (lambda *_args: fake_newscast(Path(directory))),
                ) as create_newscast,
                patch(
                    "top_news.upload_newscast_private",
                    side_effect=upload or (lambda _n: "https://www.youtube.com/shorts/abc123"),
                ) as upload_newscast,
                patch(
                    "top_news.summarize_article",
                    side_effect=lambda article, *_: f"Summary for {article.title}.",
                ),
                redirect_stdout(StringIO()),
                redirect_stderr(errors),
            ):
                result = main(["--output", str(output_path), *args])
            summary_file = (
                output_path.read_text(encoding="utf-8") if output_path.exists() else None
            )
        self.create_newscast = create_newscast
        self.upload_newscast = upload_newscast
        return result, summary_file, errors.getvalue(), send_email

    def test_main_summarizes_fewer_than_five_recent_articles(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [
            Article("Recent one", "https://example.com/1", "Example", now),
            Article("Recent two", "https://example.com/2", "Example", now - timedelta(hours=2)),
            Article("Too old", "https://example.com/3", "Example", now - timedelta(hours=30)),
        ]

        result, summary_file, errors, send_email = self._run_main_with_articles(articles)

        self.assertEqual(result, 0)
        self.assertEqual(summary_file.count("   Summary:"), 2)
        self.assertNotIn("Too old", summary_file)
        self.assertIn("only 2 readable breaking article(s)", errors)
        send_email.assert_called_once()

    def test_main_skips_unreadable_articles_and_uses_next_ranked(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [
            Article(f"Story {index}", f"https://example.com/{index}", "Example", now)
            for index in range(7)
        ]

        def fetch_text(article):
            if article.url.endswith("/1"):
                raise ValueError("paywalled")
            return "Article content."

        result, summary_file, errors, send_email = self._run_main_with_articles(
            articles, fetch_text=fetch_text
        )

        self.assertEqual(result, 0)
        self.assertEqual(summary_file.count("   Summary:"), 5)
        self.assertNotIn("Story 1\n", summary_file)
        self.assertIn("Story 5", summary_file)
        self.assertNotIn("Story 6", summary_file)
        self.assertIn("Skipping unreadable article (https://example.com/1)", errors)
        send_email.assert_called_once()

    def test_main_fails_when_no_article_is_readable(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [Article("Story", "https://example.com/1", "Example", now)]

        def fetch_text(_article):
            raise ValueError("blocked")

        result, summary_file, errors, send_email = self._run_main_with_articles(
            articles, fetch_text=fetch_text
        )

        self.assertEqual(result, 1)
        self.assertIsNone(summary_file)
        self.assertIn("could be read", errors)
        send_email.assert_not_called()

    def test_main_emails_private_youtube_link_and_attaches_video(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [
            Article(f"Story {index}", f"https://example.com/{index}", "Example", now)
            for index in range(3)
        ]

        result, summary_file, _, send_email = self._run_main_with_articles(articles)

        self.assertEqual(result, 0)
        self.assertIn("NEWSCAST VIDEO (30 seconds)", summary_file)
        self.assertIn("https://www.youtube.com/shorts/abc123", summary_file)
        self.assertIn("also attached", summary_file)
        self.assertIn("Visibility > Public", summary_file)
        self.assertIn("[Intro] SCRIPT TEXT", summary_file)
        self.assertNotIn("run ID", summary_file)
        attachments = send_email.call_args.args[4]
        self.assertEqual([path.name for path in attachments], ["newscast.mp4"])
        self.upload_newscast.assert_called_once()
        passed_articles, passed_summaries = self.create_newscast.call_args.args[:2]
        self.assertEqual(len(passed_articles), 3)
        self.assertEqual(passed_summaries[0], "Summary for Story 0.")

    def test_main_still_attaches_video_when_youtube_upload_fails(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [
            Article(f"Story {index}", f"https://example.com/{index}", "Example", now)
            for index in range(2)
        ]

        def failed_upload(_newscast):
            raise RuntimeError("YouTube upload skipped: YOUTUBE_REFRESH_TOKEN not set")

        result, summary_file, errors, send_email = self._run_main_with_articles(
            articles, upload=failed_upload
        )

        self.assertEqual(result, 0)
        self.assertIn("Not on YouTube yet: YouTube upload skipped", summary_file)
        self.assertIn("also attached", summary_file)
        self.assertIn("Newscast not uploaded to YouTube", errors)
        self.assertEqual(len(send_email.call_args.args[4]), 1)

    def test_main_resends_without_attachment_if_brevo_refuses_it(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [
            Article(f"Story {index}", f"https://example.com/{index}", "Example", now)
            for index in range(2)
        ]

        def send(text, key, sender, recipients, attachments=()):
            if attachments:
                raise RuntimeError("Brevo returned HTTP 400: attachment not allowed")
            return "message-id"

        result, _, errors, send_email = self._run_main_with_articles(articles, send=send)

        self.assertEqual(result, 0)
        self.assertEqual(send_email.call_count, 2)
        self.assertIn("could not be attached", send_email.call_args.args[0])
        self.assertIn("resending without it", errors)

    def test_main_still_emails_when_newscast_fails(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [
            Article(f"Story {index}", f"https://example.com/{index}", "Example", now)
            for index in range(2)
        ]

        def broken(*_args):
            raise RuntimeError("text-to-speech failed")

        result, summary_file, errors, send_email = self._run_main_with_articles(
            articles, newscast=broken
        )

        self.assertEqual(result, 0)
        self.assertIn("Newscast video: failed (text-to-speech failed)", summary_file)
        self.assertIn("Could not make the newscast video", errors)
        send_email.assert_called_once()

    def test_main_skips_newscast_with_one_story_or_no_video_flag(self) -> None:
        now = datetime.now(timezone.utc)
        one = [Article("Only", "https://example.com/1", "Example", now)]

        result, summary_file, _, _ = self._run_main_with_articles(one)
        self.assertEqual(result, 0)
        self.assertIn("needs two readable stories", summary_file)
        self.create_newscast.assert_not_called()

        two = one + [Article("Second", "https://example.com/2", "Example", now)]
        result, summary_file, _, _ = self._run_main_with_articles(two, args=["--no-video"])
        self.assertEqual(result, 0)
        self.assertNotIn("NEWSCAST", summary_file)
        self.create_newscast.assert_not_called()

    def test_main_skip_email_needs_no_brevo_settings(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [Article("Story", "https://example.com/1", "Example", now)]

        result, summary_file, _, send_email = self._run_main_with_articles(
            articles,
            args=["--skip-email"],
            BREVO_API_KEY=None,
            BREVO_SENDER_EMAIL=None,
            BREVO_RECIPIENT_EMAILS=None,
        )

        self.assertEqual(result, 0)
        self.assertIn("Summary for Story.", summary_file)
        send_email.assert_not_called()

    def test_main_fails_when_no_articles_are_recent(self) -> None:
        old = datetime.now(timezone.utc) - timedelta(hours=48)
        articles = [Article("Old story", "https://example.com/old", "Example", old)]

        result, summary_file, errors, send_email = self._run_main_with_articles(articles)

        self.assertEqual(result, 1)
        self.assertIsNone(summary_file)
        self.assertIn("no breaking articles", errors)
        send_email.assert_not_called()

    def test_main_fails_without_recipient_emails(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [Article("Story", "https://example.com/1", "Example", now)]

        result, summary_file, errors, send_email = self._run_main_with_articles(
            articles, BREVO_RECIPIENT_EMAILS=None
        )

        self.assertEqual(result, 1)
        self.assertIsNone(summary_file)
        self.assertIn("BREVO_RECIPIENT_EMAILS is not set", errors)
        send_email.assert_not_called()

    def test_main_splits_recipient_list_with_spaces_and_trailing_comma(self) -> None:
        now = datetime.now(timezone.utc)
        articles = [Article("Story", "https://example.com/1", "Example", now)]

        result, _, _, send_email = self._run_main_with_articles(
            articles, BREVO_RECIPIENT_EMAILS=" a@example.com , b@example.com, "
        )

        self.assertEqual(result, 0)
        self.assertEqual(
            send_email.call_args.args[3], ["a@example.com", "b@example.com"]
        )


if __name__ == "__main__":
    unittest.main()
