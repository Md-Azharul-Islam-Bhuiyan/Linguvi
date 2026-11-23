import React, { useState } from 'react';
import { View, Text, StyleSheet, TouchableOpacity, ScrollView, SafeAreaView } from 'react-native';
import DomEditor from '../../components/DomEditor';
import { ApiClient } from '@paraphrase/api-client';

// Mobile client using standard or expo/fetch
const client = new ApiClient({ baseUrl: 'http://localhost:8000' });

export default function WriteScreen() {
  const [content, setContent] = useState(
    'Expo SDK 58 mobile app with React Native 0.88 and single-scroll "use dom" editor bridge. ' +
    'Streams SSE tokens incrementally via expo/fetch and persists offline drafts.'
  );
  const [mode, setMode] = useState<'standard' | 'humanizer'>('standard');
  const [isProcessing, setIsProcessing] = useState(false);

  const handleRewrite = async () => {
    setIsProcessing(true);
    try {
      let accumulated = '';
      for await (const chunk of client.streamParaphrase({
        text: content,
        mode: mode,
        synonym_level: 2,
      })) {
        accumulated += chunk;
        setContent(accumulated);
      }
    } catch {
      // Fallback
    } finally {
      setIsProcessing(false);
    }
  };

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.headerTitle}>MANUSCRIPT STUDIO</Text>
        <TouchableOpacity
          onPress={handleRewrite}
          disabled={isProcessing}
          style={[styles.actionBtn, isProcessing && styles.btnDisabled]}
        >
          <Text style={styles.btnText}>{isProcessing ? 'Rewriting...' : 'Paraphrase'}</Text>
        </TouchableOpacity>
      </View>

      {/* Explicit flex: 1 container for 'use dom' webview (no nested virtualized lists) */}
      <View style={styles.editorContainer}>
        <DomEditor
          content={content}
          onTextChange={async (newText) => {
            setContent(newText);
          }}
          onWordClick={async (w) => {
            console.log('Mobile word clicked:', w);
          }}
        />
      </View>

      <View style={styles.footer}>
        <Text style={styles.footerNote}>Protected under FERPA. Repository mode: None.</Text>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0a0a0c',
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 12,
    borderBottomWidth: 1,
    borderBottomColor: '#26262a',
  },
  headerTitle: {
    color: '#ffffff',
    fontSize: 14,
    fontWeight: '700',
    letterSpacing: 0.5,
  },
  actionBtn: {
    backgroundColor: '#2563eb',
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: 6,
  },
  btnDisabled: {
    opacity: 0.5,
  },
  btnText: {
    color: '#ffffff',
    fontSize: 12,
    fontWeight: '600',
  },
  editorContainer: {
    flex: 1,
    padding: 8,
  },
  footer: {
    padding: 12,
    borderTopWidth: 1,
    borderTopColor: '#26262a',
    alignItems: 'center',
  },
  footerNote: {
    color: '#71717a',
    fontSize: 11,
  },
});
