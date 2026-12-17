import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import newscast
from newscast import (
    AI_BADGE,
    DISCLAIMER,
    MAX_WORDS,
    NewscastScript,
    Story,
    build_ffmpeg_command,
    build_metadata,
    parse_script,
    render_story_card,
    synthesize_segments,
    write_newscast_script,
)
from top_news import Article


NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
ARTICLES = [
    Article("Swap headline", "https://apnews.com/a", "AP News", NOW),
    Article("Missile headline", "https://bbc.com/b", "BBC", NOW),
]
SUMMARIES = ["Summary one.", "Summary two."]


def payload(**overrides):
    data = {
        "title": "Prisoner swap and missile interception",
        "intro": "Good morning, here are today's top stories.",
        "stories": [
            {"headline": "Russia and Ukraine swap prisoners.", "narration": "Russia and Ukraine swapped prisoners, according to AP News."},
            {"headline": "Saudi Arabia intercepts missile", "narration": "Saudi Arabia intercepted a missile, according to the BBC."},
        ],
        "outro": "Sources are in the description.",
    }
    data.update(overrides)
    return data


def claude_response(data, stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=json.dumps(data))],
    )


class ScriptTests(unittest.TestCase):
    def test_parses_script_and_attaches_sources(self) -> None:
        script = parse_script(payload(), ARTICLES)

        self.assertEqual(len(script.stories), 2)
        self.assertEqual(script.stories[0].headline, "Russia and Ukraine swap prisoners")
        self.assertEqual(script.stories[0].source, "AP News")
        self.assertEqual(script.stories[1].url, "https://bbc.com/b")
        self.assertEqual(len(script.segments()), 4)

    def test_rejects_wrong_story_count_and_long_scripts(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly 2 stories"):
            parse_script(payload(stories=payload()["stories"][:1]), ARTICLES)

        long_story = {"headline": "Long", "narration": "word " * MAX_WORDS}
        with self.assertRaisesRegex(ValueError, "words"):
            parse_script(payload(stories=[long_story, long_story]), ARTICLES)

        with self.assertRaisesRegex(ValueError, "headline is"):
            parse_script(
                payload(stories=[{"headline": "x" * 90, "narration": "ok"}] * 2),
                ARTICLES,
            )

    def test_retries_once_with_the_problem_then_succeeds(self) -> None:
        client = MagicMock()
        client.messages.create.side_effect = [
            claude_response(payload(intro="")),
            claude_response(payload()),
        ]

        script = write_newscast_script(ARTICLES, SUMMARIES, client, "test-model", "Wed")

        self.assertEqual(script.intro, "Good morning, here are today's top stories.")
        second_prompt = client.messages.create.call_args_list[1].kwargs["messages"][0]["content"]
        self.assertIn("intro is empty", second_prompt)
        kwargs = client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["output_config"]["format"]["type"], "json_schema")
        self.assertIn("Summary one.", kwargs["messages"][0]["content"])

    def test_refusal_raises(self) -> None:
        client = MagicMock()
        client.messages.create.return_value = claude_response({}, stop_reason="refusal")

        with self.assertRaisesRegex(RuntimeError, "declined"):
            write_newscast_script(ARTICLES, SUMMARIES, client, "test-model", "Wed")

    def test_needs_two_stories(self) -> None:
        with self.assertRaises(ValueError):
            write_newscast_script(ARTICLES[:1], SUMMARIES[:1], MagicMock(), "m", "Wed")


class MediaTests(unittest.TestCase):
    def _script(self) -> NewscastScript:
        return parse_script(payload(), ARTICLES)

    def test_metadata_discloses_ai_and_lists_sources(self) -> None:
        metadata = build_metadata(self._script(), "Wednesday, December 16, 2026")

        self.assertTrue(metadata["title"].endswith("#Shorts"))
        self.assertLessEqual(len(metadata["title"]), 100)
        self.assertIn(DISCLAIMER, metadata["description"])
        self.assertIn("AP News: https://apnews.com/a", metadata["description"])
        self.assertIn("BBC: https://bbc.com/b", metadata["description"])

    def test_ffmpeg_command_lines_up_scenes_voice_and_ticker(self) -> None:
        scenes = [Path(f"scene_{i}.png") for i in range(4)]
        voice = [(Path(f"voice_{i}.mp3"), 2.0 + i) for i in range(4)]

        command = build_ffmpeg_command(
            "ffmpeg", scenes, voice, Path("ticker.png"), Path("label.png"), Path("out.mp4")
        )

        self.assertEqual(command[-1], "out.mp4")
        self.assertIn("2.350", command)  # first scene lasts its voice clip + pause
        graph = command[command.index("-filter_complex") + 1]
        self.assertIn("concat=n=4:v=1:a=0", graph)
        self.assertIn("concat=n=4:v=0:a=1", graph)
        self.assertIn("[8:v]overlay", graph)  # ticker is the input after 4 scenes + 4 clips
        self.assertIn("[9:v]overlay", graph)
        with self.assertRaises(ValueError):
            build_ffmpeg_command("ffmpeg", scenes[:3], voice, Path("t"), Path("l"), Path("o"))

    def test_story_card_renders_at_shorts_size(self) -> None:
        story = Story("A headline " * 6, "Narration text. " * 20, "AP News", "https://x")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "card.png"
            render_story_card(story, 1, 2, "Wednesday, December 16, 2026", path)
            from PIL import Image

            with Image.open(path) as image:
                self.assertEqual(image.size, (1080, 1920))
        self.assertEqual(AI_BADGE, "AI-GENERATED")

    def test_tts_retries_then_gives_up(self) -> None:
        communicate = MagicMock()
        communicate.return_value.save_sync.side_effect = OSError("dropped")
        with (
            TemporaryDirectory() as directory,
            patch.object(newscast.edge_tts, "Communicate", communicate),
            patch.object(newscast.time, "sleep") as sleep,
        ):
            with self.assertRaisesRegex(RuntimeError, "text-to-speech failed"):
                synthesize_segments(["Hello"], Path(directory), "voice")

        self.assertEqual(communicate.return_value.save_sync.call_count, newscast.TTS_ATTEMPTS)
        self.assertEqual(sleep.call_count, newscast.TTS_ATTEMPTS - 1)


if __name__ == "__main__":
    unittest.main()
