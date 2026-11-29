import React, { useState } from 'react';
import { View, Text, StyleSheet, TouchableOpacity, TextInput, ScrollView, SafeAreaView } from 'react-native';
import DomEditor from '../../components/DomEditor';
import { ApiClient, AIDetectResponse, PlagiarismReportResponse } from '@paraphrase/api-client';
import { segmentSentencesWithOffsets, countWords } from '@paraphrase/domain';

// Mobile client using standard or expo/fetch
const client = new ApiClient({ baseUrl: 'http://localhost:8000' });

export default function WriteScreen() {
  const [content, setContent] = useState(
    'Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. ' +
    'Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents.'
  );
  const [activeMode, setActiveMode] = useState<'ai_detect' | 'paraphrase' | 'humanizer' | 'plagiarism'>('ai_detect');
  const [isProcessing, setIsProcessing] = useState(false);
  const [progressText, setProgressText] = useState<string>('');
  const [aiReport, setAiReport] = useState<AIDetectResponse | null>(null);
  const [plagiarismReport, setPlagiarismReport] = useState<PlagiarismReportResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleAction = async () => {
    setErrorMsg(null);
    setIsProcessing(true);
    try {
      if (activeMode === 'ai_detect') {
        setProgressText('Analyzing perplexity & burstiness...');
        const sentences = segmentSentencesWithOffsets(content);
        const res = await client.analyzeAIDetection({
          document_id: 'doc-mobile-client',
          normalized_text: content,
          sentences,
        });
        setAiReport(res);
      } else if (activeMode === 'plagiarism') {
        setProgressText('Scanning academic corpus...');
        const sentences = segmentSentencesWithOffsets(content);
        const job = await client.startPlagiarismCheck({
          document_id: 'doc-mobile-client',
          raw_text: content,
          normalized_text: content,
          sentences,
          repository_mode: 'none',
        });
        for (let i = 0; i < 30; i++) {
          await new Promise((r) => setTimeout(r, 120));
          const status = await client.getJobStatus(job.job_id);
          if (status.progress) setProgressText(`Scanning (${status.progress}%)...`);
          if (status.status === 'completed' && status.result) {
            setPlagiarismReport(status.result);
            break;
          }
          if (status.status === 'failed') break;
        }
      } else if (activeMode === 'humanizer') {
        setProgressText('Humanizing (0% AI stealth)...');
        let accumulated = '';
        for await (const chunk of client.streamHumanize({
          text: content,
          target_register: 'academic',
          level: 3,
          seed: Date.now() % 100,
        })) {
          accumulated += chunk;
          setContent(accumulated);
        }
      } else {
        setProgressText('Paraphrasing...');
        let accumulated = '';
        for await (const chunk of client.streamParaphrase({
          text: content,
          mode: 'academic',
          synonym_level: 2,
        })) {
          accumulated += chunk;
          setContent(accumulated);
        }
      }
    } catch (err: any) {
      setErrorMsg(err?.message || 'Service unavailable');
    } finally {
      setIsProcessing(false);
      setProgressText('');
    }
  };

  const aiDecorations =
    activeMode === 'ai_detect' && aiReport?.segment_spans
      ? aiReport.segment_spans.map((s) => ({
          from: s.start_char,
          to: s.end_char,
          type: (s.classification === 'ai_generated' ? 'ai-generated' : 'ai-paraphrased') as 'ai-generated' | 'ai-paraphrased',
        }))
      : [];

  const plagDecorations =
    activeMode === 'plagiarism' && plagiarismReport?.spans
      ? plagiarismReport.spans.map((s) => ({
          from: s.query_start,
          to: s.query_end,
          type: 'plagiarism' as const,
          sourceId: s.source_id,
        }))
      : [];

  return (
    <SafeAreaView style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.headerTitle}>MANUSCRIPT STUDIO ({countWords(content)} words)</Text>
        <TouchableOpacity
          onPress={handleAction}
          disabled={isProcessing}
          style={[styles.actionBtn, isProcessing && styles.btnDisabled]}
        >
          <Text style={styles.btnText}>
            {isProcessing
              ? progressText || 'Working...'
              : activeMode === 'ai_detect'
              ? 'Analyze AI'
              : activeMode === 'plagiarism'
              ? 'Scan Plagiarism'
              : activeMode === 'humanizer'
              ? 'Humanize'
              : 'Paraphrase'}
          </Text>
        </TouchableOpacity>
      </View>

      <View style={styles.tabBar}>
        {(
          [
            { id: 'ai_detect', label: 'AI Detector' },
            { id: 'humanizer', label: 'Humanize' },
            { id: 'paraphrase', label: 'Paraphrase' },
            { id: 'plagiarism', label: 'Plagiarism' },
          ] as const
        ).map((tab) => (
          <TouchableOpacity
            key={tab.id}
            onPress={() => setActiveMode(tab.id)}
            style={[styles.tabChip, activeMode === tab.id && styles.tabChipActive]}
          >
            <Text style={[styles.tabText, activeMode === tab.id && styles.tabTextActive]}>{tab.label}</Text>
          </TouchableOpacity>
        ))}
      </View>

      {errorMsg && (
        <View style={styles.errorBanner}>
          <Text style={styles.errorText}>⚠️ {errorMsg}</Text>
        </View>
      )}

      {activeMode === 'ai_detect' && aiReport && (
        <View style={styles.telemetryCard}>
          <Text style={styles.telemetryTitle}>
            AI Probability: {aiReport.asterisk_suppressed ? `*% (Raw ${aiReport.raw_ai_percentage}%)` : `${aiReport.raw_ai_percentage}%`} • {aiReport.document_label}
          </Text>
          <Text style={styles.telemetrySub}>
            Perplexity: {aiReport.perplexity_score ?? 45} PPL | Burstiness CV: {aiReport.burstiness_cv ?? 0.35} | Flagged Spans: {aiReport.segment_spans.length}
          </Text>
          {aiReport.signals?.slice(0, 3).map((sig, i) => (
            <Text key={i} style={styles.telemetrySignal}>• {sig}</Text>
          ))}
        </View>
      )}

      <ScrollView style={styles.inputWrap}>
        <TextInput
          multiline
          value={content}
          onChangeText={(txt) => {
            setContent(txt);
            setErrorMsg(null);
          }}
          style={styles.textInput}
          placeholder="Paste text to analyze AI probability or rewrite..."
          placeholderTextColor="#71717a"
        />
      </ScrollView>

      {/* Explicit flex: 1 container for 'use dom' webview */}
      <View style={styles.editorContainer}>
        <DomEditor
          content={content}
          aiSpans={aiDecorations}
          plagiarismSpans={plagDecorations}
          isAIAsteriskSuppressed={aiReport?.asterisk_suppressed ?? false}
          onTextChange={async (newText) => {
            setContent(newText);
          }}
          onWordClick={async (w) => {
            console.log('Mobile word clicked:', w);
          }}
        />
      </View>

      <View style={styles.footer}>
        <Text style={styles.footerNote}>
          Probabilistic statistical signal • Independent human review required (FERPA / EU AI Act).
        </Text>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0a0a0c' },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 12,
    borderBottomWidth: 1,
    borderBottomColor: '#26262a',
  },
  headerTitle: { color: '#ffffff', fontSize: 13, fontWeight: '700', letterSpacing: 0.4 },
  actionBtn: { backgroundColor: '#0891b2', paddingHorizontal: 14, paddingVertical: 6, borderRadius: 6 },
  btnDisabled: { opacity: 0.5 },
  btnText: { color: '#ffffff', fontSize: 12, fontWeight: '700' },
  tabBar: {
    flexDirection: 'row',
    paddingHorizontal: 12,
    paddingVertical: 8,
    gap: 8,
    borderBottomWidth: 1,
    borderBottomColor: '#1f1f23',
  },
  tabChip: { paddingHorizontal: 10, paddingVertical: 5, borderRadius: 6, backgroundColor: '#18181b' },
  tabChipActive: { backgroundColor: '#2563eb' },
  tabText: { color: '#a1a1aa', fontSize: 11, fontWeight: '600' },
  tabTextActive: { color: '#ffffff' },
  errorBanner: { margin: 10, padding: 8, borderRadius: 6, backgroundColor: '#4c0519', borderWidth: 1, borderColor: '#e11d48' },
  errorText: { color: '#fecdd3', fontSize: 11 },
  telemetryCard: { marginHorizontal: 12, marginTop: 8, padding: 10, borderRadius: 8, backgroundColor: '#18181b', borderWidth: 1, borderColor: '#27272a' },
  telemetryTitle: { color: '#f43f5e', fontSize: 13, fontWeight: '700' },
  telemetrySub: { color: '#a1a1aa', fontSize: 11, marginTop: 2 },
  telemetrySignal: { color: '#d4d4d8', fontSize: 11, marginTop: 2 },
  inputWrap: { maxHeight: 120, margin: 10, padding: 8, borderRadius: 8, borderWidth: 1, borderColor: '#27272a', backgroundColor: '#111114' },
  textInput: { color: '#f4f4f5', fontSize: 13, minHeight: 80, textAlignVertical: 'top' },
  editorContainer: { flex: 1, padding: 8 },
  footer: { padding: 10, borderTopWidth: 1, borderTopColor: '#26262a', alignItems: 'center' },
  footerNote: { color: '#71717a', fontSize: 10, textAlign: 'center' },
});
