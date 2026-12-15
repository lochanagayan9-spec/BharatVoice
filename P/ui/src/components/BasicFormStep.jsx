import React, { useEffect, useRef, useState } from 'react';
import { CheckCircle2, Mic, MicOff, Volume2 } from 'lucide-react';
import { NON_WORKING_VALUES, UI_TEXT } from '../i18n/translations';
import { speakText, startVoiceInput } from '../utils/speech';

function VoiceTextQuestion({
  fieldKey,
  label,
  placeholder,
  value,
  onChange,
  language,
  inputType = 'text',
  t,
}) {
  const [recording, setRecording] = useState(false);
  const [status, setStatus] = useState('idle');
  const [micLevel, setMicLevel] = useState(0);
  const [micError, setMicError] = useState('');
  const stopRef = useRef(null);

  const toggleMic = () => {
    setMicError('');
    if (recording && stopRef.current) {
      stopRef.current();
      return;
    }
    setRecording(true);
    setStatus('recording');
    stopRef.current = startVoiceInput({
      language,
      onStatus: (st) => setStatus(st),
      onLevel: (lvl) => setMicLevel(lvl),
      onInterim: (partial) => {
        if (inputType !== 'number') onChange(partial);
      },
      onTranscript: async (transcript) => {
        try {
          const res = await fetch('/api/voice-field', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ field_name: fieldKey, transcript, language }),
          });
          if (res.ok) {
            const data = await res.json();
            onChange(data.value || transcript);
            return;
          }
        } catch {
          // Fall back to raw transcript
        }
        onChange(transcript);
      },
      onStop: () => {
        setRecording(false);
        setStatus('idle');
      },
      onError: (msg) => {
        setMicError(msg || 'Could not capture voice.');
        setRecording(false);
        setStatus('idle');
      },
    });
  };

  return (
    <div className="bv-question-block">
      <div className="bv-question-header">
        <label className="bv-question-label" htmlFor={`field-${fieldKey}`}>
          {label}
        </label>
        <button
          type="button"
          className="bv-speak-btn"
          title={t.listen}
          onClick={() => speakText(label, language)}
        >
          <Volume2 size={18} />
        </button>
      </div>
      <div className="bv-input-row">
        <input
          id={`field-${fieldKey}`}
          type={inputType}
          className="bv-input"
          value={value ?? ''}
          onChange={(e) => onChange(e.target.value)}
          placeholder={placeholder}
        />
        <button
          type="button"
          className={`bv-mic-btn ${recording ? 'recording' : ''}`}
          onClick={toggleMic}
          title={recording ? t.listening : t.tapMic}
        >
          {recording ? <MicOff size={20} /> : <Mic size={20} />}
        </button>
      </div>
      {recording && status === 'recording' && (
        <div style={{ marginTop: 6 }}>
          <div style={{ color: '#dc2626', fontSize: '0.88rem' }}>{t.listening}</div>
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
      {status === 'transcribing' && (
        <div style={{ color: 'var(--accent-blue-dark)', fontSize: '0.88rem', marginTop: 6 }}>
          Converting speech to text...
        </div>
      )}
      {micError && (
        <div style={{ color: '#b45309', fontSize: '0.88rem', marginTop: 6 }}>{micError}</div>
      )}
    </div>
  );
}

function ChoiceQuestion({ label, options, value, onChange, language, t }) {
  return (
    <div className="bv-question-block">
      <div className="bv-question-header">
        <span className="bv-question-label">{label}</span>
        <button
          type="button"
          className="bv-speak-btn"
          title={t.listen}
          onClick={() => speakText(label, language)}
        >
          <Volume2 size={18} />
        </button>
      </div>
      <div className="bv-choice-grid">
        {options.map((opt) => (
          <button
            key={opt.value}
            type="button"
            className={`bv-choice-pill ${value === opt.value ? 'selected' : ''}`}
            onClick={() => onChange(opt.value)}
          >
            {opt.label}
          </button>
        ))}
      </div>
    </div>
  );
}

export default function BasicFormStep({
  language,
  voiceAuto,
  suppressAutoIntro,
  profile,
  onChangeProfile,
  onSubmitForm,
  isSubmitted,
  isBusy,
}) {
  const t = UI_TEXT[language] || UI_TEXT.en;
  const knownOccupations = new Set(t.occupationOptions.map((o) => o.value));
  const isCustomOccupation =
    Boolean(profile.occupation) && !knownOccupations.has(profile.occupation);
  const selectedOccChoice = isCustomOccupation ? 'Other' : profile.occupation || '';
  const showStudyLevel =
    NON_WORKING_VALUES.has(profile.occupation) || NON_WORKING_VALUES.has(selectedOccChoice);

  useEffect(() => {
    if (voiceAuto && !isSubmitted && !suppressAutoIntro) {
      speakText(`${t.formTitle}. ${t.formDesc} ${t.qName}`, language);
    }
  }, [language, voiceAuto, isSubmitted, suppressAutoIntro, t.formTitle, t.formDesc, t.qName]);

  const updateField = (key, val) => {
    const next = { ...profile, [key]: val };
    if (key === 'occupation' && !NON_WORKING_VALUES.has(val)) {
      next.study_level = '';
    }
    onChangeProfile(next);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    onSubmitForm(profile);
  };

  return (
    <div className="bv-card">
      <div className="bv-question-header">
        <div>
          <h2 style={{ margin: '0 0 6px', fontSize: '1.38rem' }}>{t.formTitle}</h2>
          <p style={{ margin: 0, color: 'var(--text-muted)' }}>{t.formDesc}</p>
        </div>
        <button
          type="button"
          className="bv-speak-btn"
          title={t.listen}
          onClick={() => speakText(`${t.formTitle}. ${t.formDesc}`, language)}
        >
          <Volume2 size={20} />
        </button>
      </div>

      <div
        className="bv-pastel-box"
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          marginTop: 12,
          marginBottom: 20,
          fontSize: '0.94rem',
          color: 'var(--accent-blue-dark)',
        }}
      >
        <CheckCircle2 size={18} />
        <span>{t.rememberedNote}</span>
      </div>

      <form onSubmit={handleSubmit}>
        <VoiceTextQuestion
          fieldKey="name"
          label={t.qName}
          placeholder={t.pName}
          value={profile.name}
          onChange={(v) => updateField('name', v)}
          language={language}
          t={t}
        />

        <VoiceTextQuestion
          fieldKey="age"
          label={t.qAge}
          placeholder={t.pAge}
          value={profile.age}
          onChange={(v) => updateField('age', v)}
          language={language}
          inputType="number"
          t={t}
        />

        <VoiceTextQuestion
          fieldKey="income"
          label={t.qIncome}
          placeholder={t.pIncome}
          value={profile.income}
          onChange={(v) => updateField('income', v)}
          language={language}
          inputType="number"
          t={t}
        />

        <ChoiceQuestion
          label={t.qSex}
          options={t.sexOptions}
          value={profile.sex || ''}
          onChange={(v) => updateField('sex', v)}
          language={language}
          t={t}
        />

        <ChoiceQuestion
          label={t.qNationality}
          options={t.nationalityOptions}
          value={profile.nationality || ''}
          onChange={(v) => updateField('nationality', v)}
          language={language}
          t={t}
        />

        <VoiceTextQuestion
          fieldKey="state"
          label={t.qState}
          placeholder={t.pState}
          value={profile.state}
          onChange={(v) => updateField('state', v)}
          language={language}
          t={t}
        />

        <VoiceTextQuestion
          fieldKey="address"
          label={t.qAddress}
          placeholder={t.pAddress}
          value={profile.address}
          onChange={(v) => updateField('address', v)}
          language={language}
          t={t}
        />

        <ChoiceQuestion
          label={t.qOccupation}
          options={t.occupationOptions}
          value={selectedOccChoice}
          onChange={(v) => {
            if (v === 'Other') {
              updateField('occupation', isCustomOccupation ? profile.occupation : 'Other');
            } else {
              updateField('occupation', v);
            }
          }}
          language={language}
          t={t}
        />

        {selectedOccChoice === 'Other' && (
          <VoiceTextQuestion
            fieldKey="occupation"
            label={t.pOccupationOther}
            placeholder={t.pOccupationOther}
            value={profile.occupation === 'Other' ? '' : profile.occupation}
            onChange={(v) => updateField('occupation', v)}
            language={language}
            t={t}
          />
        )}

        {showStudyLevel && (
          <ChoiceQuestion
            label={t.qStudyLevel}
            options={t.studyOptions}
            value={profile.study_level || ''}
            onChange={(v) => updateField('study_level', v)}
            language={language}
            t={t}
          />
        )}

        <button
          type="submit"
          className="bv-btn-primary"
          style={{ width: '100%', marginTop: 8 }}
          disabled={isBusy}
        >
          {isSubmitted ? t.saveChanges : t.submitForm}
        </button>
      </form>
    </div>
  );
}
