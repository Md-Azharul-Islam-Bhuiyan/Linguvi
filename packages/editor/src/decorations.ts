/**
 * View-Only ProseMirror Decoration Engine for Tiptap 3.x.
 * 
 * CRITICAL RULE: Highlighting spans are rendered strictly as transient
 * ProseMirror decorations and are NEVER persisted into saved document JSON or HTML.
 */

export interface InlineDecorationItem {
  from: number;
  to: number;
  type: "plagiarism" | "ai-generated" | "ai-paraphrased" | "diff-changed" | "diff-structural" | "diff-unchanged" | "freeze-lock";
  sourceId?: string;
  sourceRank?: number;
  score?: number;
}

export interface DecorationRenderState {
  plagiarismSpans: InlineDecorationItem[];
  aiSpans: InlineDecorationItem[];
  isAIAsteriskSuppressed: boolean;
  diffSpans: InlineDecorationItem[];
  freezeWords: string[];
  activeDiffTypes: Set<string>;
}

export function buildActiveDecorations(state: DecorationRenderState): InlineDecorationItem[] {
  const decorations: InlineDecorationItem[] = [];

  // 1. Plagiarism highlights color-coded by source rank
  for (const span of state.plagiarismSpans) {
    decorations.push(span);
  }

  // 2. AI highlights: SUPPRESSED COMPLETELY when isAIAsteriskSuppressed is true (1%-19% rule)
  if (!state.isAIAsteriskSuppressed) {
    for (const span of state.aiSpans) {
      decorations.push(span);
    }
  }

  // 3. Rewriter diffs (toggleable)
  for (const span of state.diffSpans) {
    if (state.activeDiffTypes.has(span.type)) {
      decorations.push(span);
    }
  }

  // Sort by start offset
  return decorations.sort((a, b) => a.from - b.from);
}

export function getDecorationClass(item: InlineDecorationItem): string {
  switch (item.type) {
    case "plagiarism":
      return `decoration-plagiarism bg-rose-500/20 text-rose-900 dark:text-rose-200 border-b-2 border-rose-500 cursor-pointer`;
    case "ai-generated":
      return `decoration-ai-generated bg-cyan-500/20 text-cyan-900 dark:text-cyan-200 border-b border-cyan-500`;
    case "ai-paraphrased":
      return `decoration-ai-paraphrased bg-purple-500/20 text-purple-900 dark:text-purple-200 border-b border-purple-500`;
    case "diff-changed":
      return `decoration-diff-changed underline decoration-orange-500 decoration-2 text-orange-950 dark:text-orange-200`;
    case "diff-structural":
      return `decoration-diff-structural underline decoration-yellow-500 decoration-wavy text-yellow-950 dark:text-yellow-200`;
    case "diff-unchanged":
      return `decoration-diff-unchanged bg-blue-500/10 text-foreground`;
    case "freeze-lock":
      return `decoration-freeze-lock bg-amber-500/15 border-b-2 border-amber-500 font-medium`;
    default:
      return "";
  }
}
