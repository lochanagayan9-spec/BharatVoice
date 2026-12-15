import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  ClipboardCheck,
  Copy,
  ExternalLink,
  FileText,
  Mic,
  MicOff,
  Printer,
  Send,
  Volume2,
} from 'lucide-react';
import { UI_TEXT } from '../i18n/translations';
import { speakText, startVoiceInput } from '../utils/speech';

export default function SchemeGuidancePanel({
  language,
  schemes,
  autofill,
  selectedSlug,
  queryFocused,
  onShowAllSchemes,
  onSelectScheme,
  latestAnswer,
  onSendChat,
  isBusy,
}) {
  const t = UI_TEXT[language] || UI_TEXT.en;
  const [queryText, setQueryText] = useState('');
  const [recording, setRecording] = useState(false);
  const [micStatus, setMicStatus] = useState('idle');
  const [micLevel, setMicLevel] = useState(0);
  const [micError, setMicError] = useState('');
  const [copied, setCopied] = useState(false);
  const [editableFields, setEditableFields] = useState([]);
  const stopRecRef = useRef(null);

  useEffect(() => {
    setEditableFields(autofill?.fields || []);
  }, [autofill]);

  const toggleMic = () => {
    setMicError('');
    if (recording && stopRecRef.current) {
      stopRecRef.current();
      return;
    }
    setRecording(true);
    setMicStatus('recording');
    stopRecRef.current = startVoiceInput({
      language,
      onStatus: (st) => setMicStatus(st),
      onLevel: (lvl) => setMicLevel(lvl),
      onInterim: (partial) => setQueryText(partial),
      onTranscript: (transcript) => setQueryText(transcript),
      onStop: () => {
        setRecording(false);
        setMicStatus('idle');
      },
      onError: (msg) => {
        setMicError(msg || 'Could not capture voice.');
        setRecording(false);
        setMicStatus('idle');
      },
    });
  };

  const handleQuerySubmit = (e) => {
    e.preventDefault();
    if (!queryText.trim()) return;
    onSendChat(queryText.trim());
    setQueryText('');
  };

  const handleCopyForm = async () => {
    if (!autofill) return;
    const lines = [
      `${autofill.scheme_name}`,
      ...editableFields.map((f) => `${f.field_name}: ${f.value || '-'}`),
      `Official Portal: ${autofill.official_url}`,
    ];
    try {
      await navigator.clipboard.writeText(lines.join('\n'));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Ignore clipboard failures
    }
  };

  const visibleSchemes = queryFocused
    ? schemes || []
    : (schemes || []).filter((s) => s.eligibility_result?.status !== 'not_eligible');
  const displayList = queryFocused
    ? visibleSchemes
    : visibleSchemes.length > 0
      ? visibleSchemes.slice(0, 5)
      : (schemes || []).slice(0, 3);

  return (
    <div>
      {/* 1. Scheme Query Type Box + Mic Button (after Basic Questions) */}
      <div className="bv-card no-print">
        <div className="bv-question-header">
          <div>
            <h2 style={{ margin: '0 0 4px', fontSize: '1.35rem' }}>{t.step2Title}</h2>
            <p style={{ margin: 0, color: 'var(--text-muted)' }}>{t.step2Desc}</p>
          </div>
          <button
            type="button"
            className="bv-speak-btn"
            title={t.listen}
            onClick={() => speakText(`${t.step2Title}. ${t.step2Desc}`, language)}
          >
            <Volume2 size={20} />
          </button>
        </div>

        <form onSubmit={handleQuerySubmit} style={{ marginTop: 14 }}>
          <div className="bv-input-row">
            <input
              type="text"
              className="bv-input"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder={t.askPlaceholder}
              aria-label={t.step2Title}
            />
            <button
              type="button"
              className={`bv-mic-btn ${recording ? 'recording' : ''}`}
              onClick={toggleMic}
              title={recording ? t.listening : t.tapMic}
            >
              {recording ? <MicOff size={20} /> : <Mic size={20} />}
            </button>
            <button type="submit" className="bv-btn-primary" disabled={isBusy || !queryText.trim()}>
              <Send size={17} /> {t.askButton}
            </button>
          </div>
          {recording && micStatus === 'recording' && (
            <div style={{ marginTop: 8 }}>
              <div style={{ color: '#dc2626', fontWeight: 600 }}>{t.listening}</div>
              <div style={{ height: 5, background: '#e2e8f0', borderRadius: 4, marginTop: 4, overflow: 'hidden' }}>
                <div
                  style={{
                    height: '100%',
                    width: `${Math.max(8, Math.round(micLevel * 100))}%`,
                    background: '#2563eb',
                    transition: 'width 80ms linear',
                  }}
                />
              </div>
            </div>
          )}
          {micStatus === 'transcribing' && (
            <div style={{ color: 'var(--accent-blue-dark)', fontWeight: 600, marginTop: 8 }}>
              Converting speech to text...
            </div>
          )}
          {micError && (
            <div style={{ color: '#b45309', fontSize: '0.92rem', marginTop: 8 }}>{micError}</div>
          )}
        </form>

        {latestAnswer && (
          <div
            className="bv-pastel-box"
            style={{
              marginTop: 16,
              background: 'var(--bg-pastel-soft)',
              border: '1.5px solid var(--border-pastel)',
              borderRadius: 16,
              padding: '14px 16px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
              <span style={{ whiteSpace: 'pre-line', fontSize: '0.98rem' }}>{latestAnswer.text}</span>
              <button
                type="button"
                className="bv-speak-btn"
                onClick={() => speakText(latestAnswer.text, latestAnswer.language || language)}
                title={t.listen}
              >
                <Volume2 size={17} />
              </button>
            </div>

            {latestAnswer.source_url && (
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10 }}>
                <a
                  href={latestAnswer.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="bv-btn-pastel"
                  style={{ textDecoration: 'none', padding: '6px 12px', fontSize: '0.88rem' }}
                >
                  <ExternalLink size={15} /> {t.openOfficial}
                </a>
                {latestAnswer.fallback_url && (
                  <a
                    href={latestAnswer.fallback_url}
                    target="_blank"
                    rel="noreferrer"
                    className="bv-btn-outline"
                    style={{ textDecoration: 'none', padding: '6px 12px', fontSize: '0.88rem' }}
                  >
                    <ExternalLink size={15} /> {t.openFallback}
                  </a>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {/* 2. Auto-Filled Application Form */}
      {autofill && (
        <div className="bv-card">
          <div className="bv-question-header">
            <div>
              <h2 style={{ margin: '0 0 6px', fontSize: '1.35rem', display: 'flex', alignItems: 'center', gap: 10 }}>
                <FileText size={22} color="var(--accent-blue-dark)" />
                {t.autofillTitle}
              </h2>
              <p style={{ margin: 0, color: 'var(--text-muted)' }}>
                <strong>{autofill.scheme_name}</strong> — {t.autofillSubtitle}
              </p>
            </div>
            <button
              type="button"
              className="bv-speak-btn no-print"
              title={t.listen}
              onClick={() => speakText(`${t.autofillTitle}. ${autofill.scheme_name}`, language)}
            >
              <Volume2 size={20} />
            </button>
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))',
              gap: 12,
              marginTop: 16,
            }}
          >
            {editableFields.map((field, idx) => (
              <div key={field.field_name} className="bv-pastel-box" style={{ padding: 12 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 6 }}>
                  <span style={{ fontWeight: 600, fontSize: '0.92rem' }}>{field.field_name}</span>
                  <span
                    style={{
                      fontSize: '0.76rem',
                      fontWeight: 700,
                      padding: '2px 8px',
                      borderRadius: 999,
                      background: field.auto_filled ? 'var(--success-bg)' : '#ffffff',
                      color: field.auto_filled ? 'var(--success-text)' : 'var(--text-muted)',
                      border: '1px solid var(--border-pastel)',
                    }}
                  >
                    {field.auto_filled ? t.autoFilledTag : t.fillRemainingTag}
                  </span>
                </div>
                <input
                  type="text"
                  value={field.value || ''}
                  onChange={(e) => {
                    const updated = [...editableFields];
                    updated[idx] = { ...updated[idx], value: e.target.value };
                    setEditableFields(updated);
                  }}
                  style={{
                    width: '100%',
                    padding: '8px 10px',
                    borderRadius: 10,
                    border: '1px solid var(--border-pastel)',
                    background: '#ffffff',
                    fontSize: '0.95rem',
                    fontFamily: 'inherit',
                  }}
                />
              </div>
            ))}
          </div>

          <div className="no-print" style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 18 }}>
            <a
              href={autofill.official_url}
              target="_blank"
              rel="noreferrer"
              className="bv-btn-primary"
              style={{ textDecoration: 'none' }}
            >
              <ExternalLink size={18} /> {t.openOfficial}
            </a>
            <button type="button" className="bv-btn-pastel" onClick={handleCopyForm}>
              {copied ? <ClipboardCheck size={18} /> : <Copy size={18} />}
              {copied ? t.copied : t.copyForm}
            </button>
            <button type="button" className="bv-btn-outline" onClick={() => window.print()}>
              <Printer size={18} /> {t.printForm}
            </button>
          </div>
        </div>
      )}

      {/* 3. Step-by-Step Scheme Cards */}
      <div
        className="no-print"
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          margin: '24px 0 14px',
        }}
      >
        <div>
          <h2 style={{ margin: 0, fontSize: '1.35rem' }}>{t.schemesSectionTitle}</h2>
          {queryFocused && displayList.length > 0 && (
            <p style={{ margin: '4px 0 0', color: 'var(--text-muted)', fontSize: '0.94rem' }}>
              {t.showingAskedScheme}
            </p>
          )}
        </div>
        {queryFocused && (
          <button type="button" className="bv-btn-pastel" onClick={onShowAllSchemes} disabled={isBusy}>
            {t.showAllSchemes}
          </button>
        )}
      </div>
      {displayList.map((scheme) => {
        const title = scheme.scheme_name_local || scheme.scheme_name;
        const benefits = scheme.benefits_local || scheme.benefits || scheme.details;
        const steps = scheme.steps_local || scheme.steps || [];
        const docs = scheme.documents_local || scheme.documents || [];
        const elig = scheme.eligibility_result || {};
        const isSelected = selectedSlug === scheme.slug;

        return (
          <div
            key={scheme.slug}
            className="bv-card"
            style={{
              borderColor: isSelected ? 'var(--accent-blue)' : 'var(--border-pastel)',
            }}
          >
            <div className="bv-question-header">
              <div>
                <div style={{ marginBottom: 8 }}>
                  {elig.status === 'eligible' ? (
                    <span className="bv-badge-eligible">
                      <CheckCircle2 size={15} /> {t.eligibleBadge}
                    </span>
                  ) : (
                    <span className="bv-badge-check">{t.checkBadge}</span>
                  )}
                </div>
                <h3 style={{ margin: 0, fontSize: '1.25rem' }}>{title}</h3>
              </div>
              <button
                type="button"
                className="bv-speak-btn no-print"
                title={t.listen}
                onClick={() =>
                  speakText(
                    `${title}. ${benefits}. ${steps.map((s, i) => `Step ${i + 1}: ${s}`).join(' ')}`,
                    language
                  )
                }
              >
                <Volume2 size={20} />
              </button>
            </div>

            <div className="bv-pastel-box" style={{ marginTop: 12 }}>
              <div style={{ fontWeight: 700, marginBottom: 4 }}>{t.benefitsLabel}</div>
              <div style={{ fontSize: '0.96rem' }}>{benefits}</div>
            </div>

            {docs.length > 0 && (
              <div style={{ marginTop: 14 }}>
                <div style={{ fontWeight: 700, marginBottom: 6 }}>{t.docsLabel}</div>
                <ul style={{ margin: 0, paddingLeft: 20 }}>
                  {docs.map((doc, i) => (
                    <li key={i} style={{ marginBottom: 4 }}>
                      {doc}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {steps.length > 0 && (
              <div style={{ marginTop: 16 }}>
                <div style={{ fontWeight: 700, marginBottom: 6 }}>{t.stepsLabel}</div>
                <ol className="bv-step-list">
                  {steps.map((step, i) => (
                    <li key={i} className="bv-step-item">
                      <span className="bv-step-num">{i + 1}</span>
                      <span>{step}</span>
                    </li>
                  ))}
                </ol>
              </div>
            )}

            <div className="no-print" style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 16 }}>
              <button
                type="button"
                className="bv-btn-primary"
                onClick={() => onSelectScheme(scheme.slug)}
              >
                <FileText size={18} /> {t.useForAutofill}
              </button>
              <a
                href={scheme.official_url}
                target="_blank"
                rel="noreferrer"
                className="bv-btn-pastel"
                style={{ textDecoration: 'none' }}
              >
                <ExternalLink size={17} /> {t.openOfficial}
              </a>
              <a
                href={scheme.fallback_url}
                target="_blank"
                rel="noreferrer"
                className="bv-btn-outline"
                style={{ textDecoration: 'none' }}
              >
                <ExternalLink size={17} /> {t.openFallback}
              </a>
            </div>
          </div>
        );
      })}
    </div>
  );
}
