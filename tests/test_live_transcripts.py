import unittest

from agent.transcripts import merge_transcript_text, read_transcript


class TestLiveTranscriptionHelpers(unittest.TestCase):
    def test_reads_nested_or_top_level_transcription_envelopes(self):
        self.assertEqual(
            read_transcript({"inputTranscription": {"text": "hello"}}, "inputTranscription"),
            "hello",
        )
        self.assertEqual(
            read_transcript({"outputTranscription": "hello there"}, "outputTranscription"),
            "hello there",
        )

    def test_merges_cumulative_snapshots(self):
        self.assertEqual(merge_transcript_text("hello", "hello there"), "hello there")

    def test_merges_incremental_chunks_with_overlap(self):
        self.assertEqual(
            merge_transcript_text("How has your", "your day been?"),
            "How has your day been?",
        )

    def test_deduplicates_repeated_or_older_partial(self):
        self.assertEqual(merge_transcript_text("hello there", "hello"), "hello there")
        self.assertEqual(merge_transcript_text("hello there", "there"), "hello there")


if __name__ == "__main__":
    unittest.main()
