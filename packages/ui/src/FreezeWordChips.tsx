import React, { useState } from "react";

export interface FreezeWordChipsProps {
  freezeWords: string[];
  onChange: (words: string[]) => void;
  placeholder?: string;
}

export const FreezeWordChips: React.FC<FreezeWordChipsProps> = ({
  freezeWords,
  onChange,
  placeholder = "Type phrase and press Enter to freeze...",
}) => {
  const [inputValue, setInputValue] = useState("");

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" || e.key === ",") {
      e.preventDefault();
      const trimmed = inputValue.trim();
      if (trimmed && !freezeWords.includes(trimmed)) {
        onChange([...freezeWords, trimmed]);
        setInputValue("");
      }
    }
  };

  const removeWord = (word: string) => {
    onChange(freezeWords.filter((w) => w !== word));
  };

  return (
    <div className="flex flex-wrap items-center gap-1.5 p-2 rounded-lg border border-border bg-background min-h-[42px]">
      {freezeWords.map((word) => (
        <span
          key={word}
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium bg-amber-500/10 text-amber-700 dark:text-amber-300 border border-amber-500/30"
        >
          <span>🔒</span>
          <span>{word}</span>
          <button
            type="button"
            onClick={() => removeWord(word)}
            className="hover:text-destructive focus:outline-none"
          >
            ×
          </button>
        </span>
      ))}
      <input
        type="text"
        value={inputValue}
        onChange={(e) => setInputValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder={freezeWords.length === 0 ? placeholder : "Add more..."}
        className="flex-1 min-w-[120px] bg-transparent text-xs text-foreground outline-none placeholder:text-muted-foreground"
      />
    </div>
  );
};
