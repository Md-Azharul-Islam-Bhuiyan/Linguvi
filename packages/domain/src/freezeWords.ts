/**
 * Freeze Words and Protected Expressions Serializer.
 */

export function parseFreezeWordChips(rawInput: string): string[] {
  if (!rawInput) return [];
  return rawInput
    .split(/[,;\n]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && !s.startsWith("#"));
}

export function serializeFreezeWordChips(chips: string[]): string {
  return chips.join(", ");
}

export function extractQuotesFromText(text: string): string[] {
  const matches = text.match(/(?:["“][^"”]{4,}["”])/g);
  if (!matches) return [];
  return matches.map((m) => m.slice(1, -1).trim());
}
