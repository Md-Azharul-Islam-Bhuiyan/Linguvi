/**
 * Prose Eligibility Gate Preview.
 * Enforces continuous prose checking >= 300 words without code/lists/tables.
 */

import { countWords } from "./wordCount";

export interface ProseEligibility {
  isEligible: boolean;
  wordCount: number;
  minRequiredWords: number;
  reason?: string;
}

export function evaluateProseEligibility(text: string, minWords: number = 300): ProseEligibility {
  // Filter out tabular rows, markdown headers, and bullet lists
  const lines = text.split("\n");
  const proseLines = lines.filter((line) => {
    const trimmed = line.trim();
    if (!trimmed) return false;
    if (trimmed.startsWith("#") || trimmed.startsWith("-") || trimmed.startsWith("*") || trimmed.startsWith("|")) {
      return false;
    }
    return true;
  });

  const proseText = proseLines.join(" ");
  const wordCount = countWords(proseText);

  if (wordCount < minWords) {
    return {
      isEligible: false,
      wordCount,
      minRequiredWords: minWords,
      reason: `Text contains ${wordCount} qualifying prose words; minimum ${minWords} words required for calibrated AI detection.`,
    };
  }

  return {
    isEligible: true,
    wordCount,
    minRequiredWords: minWords,
  };
}
