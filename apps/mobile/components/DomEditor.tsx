/**
 * Expo 'use dom' Rich-Text Editor Bridge.
 * 
 * Rules:
 * - Single default export isolated in its own 'use dom' directive.
 * - BACKED by @expo/dom-webview on iOS/Android.
 * - Takes serializable state props and async callback functions.
 */
'use dom';

import React from 'react';
import { ManuscriptEditor } from '@paraphrase/editor';

export interface DomEditorProps {
  content: string;
  onTextChange?: (newText: string) => Promise<void>;
  onWordClick?: (word: string) => Promise<void>;
  dom?: {
    matchContents?: boolean;
  };
}

export default function DomEditor({
  content,
  onTextChange,
  onWordClick,
}: DomEditorProps) {
  return (
    <div style={{ width: '100%', height: '100%', minHeight: 400, backgroundColor: '#0a0a0c', color: '#ededed' }}>
      <ManuscriptEditor
        content={content}
        onChange={(text) => {
          if (onTextChange) {
            onTextChange(text);
          }
        }}
        onWordClick={(w) => {
          if (onWordClick) {
            onWordClick(w);
          }
        }}
      />
    </div>
  );
}
