/**
 * Accurate Sentence Segmentation with Exact Character Offsets.
 * Prevents breaking period-less trailing paragraphs into individual words and protects abbreviations.
 */

export type SentenceOffsetSpan = {
  text: string;
  start: number;
  end: number;
  index: number;
};

const ABBREVIATIONS = new Set([
  "al.", "e.g.", "i.e.", "etc.", "vs.", "cf.", "fig.", "figs.", "tab.",
  "eq.", "eqs.", "ref.", "refs.", "dr.", "prof.", "mr.", "ms.", "mrs.",
  "dept.", "univ.", "vol.", "no.", "pp.", "ed.", "eds.", "approx.",
]);

export function segmentSentencesWithOffsets(text: string): SentenceOffsetSpan[] {
  if (!text || !text.trim()) {
    return [];
  }

  const spans: SentenceOffsetSpan[] = [];
  const boundaryRegex = /([.!?]+)(?=\s|$)|\n+/g;
  let currentStart = 0;
  let match: RegExpExecArray | null;

  while ((match = boundaryRegex.exec(text)) !== null) {
    const punct = match[1];
    const isPunct = Boolean(punct);
    const endCandidate = punct ? match.index + punct.length : match.index;
    const rawSlice = text.slice(currentStart, endCandidate);
    const trimmed = rawSlice.trim();

    if (isPunct && trimmed) {
      const tokens = trimmed.toLowerCase().split(/\s+/);
      const last = tokens[tokens.length - 1];
      if (last && ABBREVIATIONS.has(last)) {
        continue;
      }
      if (tokens.length >= 2 && `${tokens[tokens.length - 2]} ${tokens[tokens.length - 1]}` === "et al.") {
        continue;
      }
    }

    if (trimmed) {
      const leadingOffset = rawSlice.indexOf(trimmed[0]!);
      const start = currentStart + (leadingOffset >= 0 ? leadingOffset : 0);
      const end = start + trimmed.length;
      spans.push({
        text: trimmed,
        start,
        end,
        index: spans.length,
      });
    }

    currentStart = match.index + match[0].length;
  }

  if (currentStart < text.length) {
    const trailingRaw = text.slice(currentStart);
    const trimmed = trailingRaw.trim();
    if (trimmed) {
      const leadingOffset = trailingRaw.indexOf(trimmed[0]!);
      const start = currentStart + (leadingOffset >= 0 ? leadingOffset : 0);
      const end = start + trimmed.length;
      spans.push({
        text: trimmed,
        start,
        end,
        index: spans.length,
      });
    }
  }

  return spans.length > 0 ? spans : [{ text: text.trim(), start: 0, end: text.length, index: 0 }];
}
