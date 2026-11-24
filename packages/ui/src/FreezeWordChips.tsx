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
    <div className="flex flex-wrap items-center gap-1.5 px-3 py-1.5 rounded-xl border border-neutral-800/90 bg-neutral-950/70 min-h-[38px] shadow-inner focus-within:border-amber-500/50 transition-colors">
      <span className="text-[11px] font-semibold text-neutral-400 mr-1 flex items-center gap-1">
        <span>🔒</span>
        <span>Locked Entities:</span>
      </span>
      {freezeWords.map((word) => (
        <span
          key={word}
          className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-lg text-xs font-semibold bg-amber-500/15 text-amber-300 border border-amber-500/30 shadow-sm"
        >
          <span>{word}</span>
          <button
            type="button"
            onClick={() => removeWord(word)}
            className="text-amber-400/70 hover:text-rose-400 focus:outline-none transition-colors ml-0.5 font-bold cursor-pointer"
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
        placeholder={freezeWords.length === 0 ? placeholder : "Add phrase to lock..."}
        className="flex-1 min-w-[130px] bg-transparent text-xs text-neutral-200 outline-none placeholder:text-neutral-500 font-sans"
      />
    </div>
  );
};
