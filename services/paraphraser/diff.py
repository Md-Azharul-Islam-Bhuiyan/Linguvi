"""UI Diff Telemetry for Shared Rich-Text Editor (packages/editor)."""

from typing import List, Dict, Any
import difflib
try:
    import regex as re
except ImportError:
    import re


class DiffSpan:
    def __init__(self, tag: str, start: int, end: int, text: str):
        self.tag = tag  # "diff-changed" | "diff-structural" | "diff-unchanged"
        self.start = start
        self.end = end
        self.text = text

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag": self.tag,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }


def compute_word_diffs(source: str, rewritten: str) -> List[Dict[str, Any]]:
    """Calculates word-level diff spans tagged for Tiptap decorations."""
    src_words = source.split()
    tgt_words = rewritten.split()

    matcher = difflib.SequenceMatcher(None, src_words, tgt_words)
    diffs = []
    char_cursor = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        sub_text = " ".join(tgt_words[j1:j2])
        if not sub_text:
            continue

        # Map to character offsets inside rewritten text
        sub_start = rewritten.find(sub_text, char_cursor)
        if sub_start == -1:
            sub_start = char_cursor
        sub_end = sub_start + len(sub_text)
        char_cursor = sub_end

        if tag == "equal":
            diff_tag = "diff-unchanged"
        elif tag == "replace":
            diff_tag = "diff-changed"
        else:  # insert
            diff_tag = "diff-structural"

        diffs.append(
            DiffSpan(
                tag=diff_tag,
                start=sub_start,
                end=sub_end,
                text=sub_text,
            ).to_dict()
        )

    return diffs
