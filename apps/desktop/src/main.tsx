import React, { useState } from "react";
import ReactDOM from "react-dom/client";
import { ManuscriptEditor } from "@paraphrase/editor";
import { SimilarityGauge, AsteriskRuleBadge, HumanReviewDisclaimer, SynonymSlider } from "@paraphrase/ui";

function App() {
  const [content, setContent] = useState(
    "Desktop native environment backed by Tauri v2 deny-by-default capabilities. " +
    "Supports local SQLite vaults, offline draft synchronization, and multi-window diff comparisons."
  );
  const [synonymLevel, setSynonymLevel] = useState<1 | 2 | 3 | 4>(2);

  return (
    <div className="flex flex-col h-screen w-screen bg-neutral-950 text-neutral-100 p-4 gap-4 font-sans">
      <header className="flex items-center justify-between pb-3 border-b border-neutral-800">
        <div className="flex items-center gap-2">
          <span className="font-bold text-sm tracking-wide">PARAPHRASE DESKTOP (TAURI V2)</span>
          <span className="text-[10px] bg-neutral-800 px-2 py-0.5 rounded text-neutral-400">Offline Vault Active</span>
        </div>
        <div className="w-72">
          <SynonymSlider value={synonymLevel} onChange={setSynonymLevel} />
        </div>
      </header>

      <div className="flex flex-1 gap-4 overflow-hidden">
        <main className="flex-1 rounded-lg border border-neutral-800 p-2 overflow-hidden flex flex-col">
          <ManuscriptEditor content={content} onChange={setContent} />
        </main>
        <aside className="w-72 flex flex-col gap-3 p-3 rounded-lg border border-neutral-800 bg-neutral-900/40">
          <SimilarityGauge score={0} band="0%" />
          <AsteriskRuleBadge isSuppressed={false} displayScore="0%" />
          <HumanReviewDisclaimer className="mt-auto" />
        </aside>
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
