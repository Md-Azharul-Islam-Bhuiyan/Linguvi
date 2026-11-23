/**
 * Accurate Unicode Word Counting Utility.
 */

export function countWords(text: string): number {
  if (!text || text.trim() === "") {
    return 0;
  }
  const matches = text.trim().match(/[\p{L}\p{N}'’_-]+/gu);
  return matches ? matches.length : 0;
}

export function countCharacters(text: string): { total: number; noSpaces: number } {
  return {
    total: text.length,
    noSpaces: text.replace(/\s+/g, "").length,
  };
}
