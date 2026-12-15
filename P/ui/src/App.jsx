import React, { useEffect, useState } from 'react';
import { Globe, Mic, Volume2, VolumeX } from 'lucide-react';
import LanguageStep from './components/LanguageStep';
import BasicFormStep from './components/BasicFormStep';
import SchemeGuidancePanel from './components/SchemeGuidancePanel';
import { UI_TEXT } from './i18n/translations';
import { speakText, stopSpeaking } from './utils/speech';

const STORAGE_KEY_SESSION = 'bharatvoice_session_id';
const STORAGE_KEY_STATE = 'bharatvoice_cached_state';

function getOrCreateSessionId() {
  let sid = localStorage.getItem(STORAGE_KEY_SESSION);
  if (!sid) {
    sid = `bv_${Math.random().toString(36).slice(2, 10)}_${Date.now()}`;
    localStorage.setItem(STORAGE_KEY_SESSION, sid);
  }
  return sid;
}

export default function App() {
  const [sessionId] = useState(getOrCreateSessionId);
  const [step, setStep] = useState('language'); // 'language' | 'form' | 'guidance'
  const [language, setLanguage] = useState('en');
  const [voiceAuto, setVoiceAuto] = useState(true);
  const [profile, setProfile] = useState({
    name: '',
    age: '',
    income: '',
    sex: '',
    nationality: 'Indian',
    state: 'Karnataka',
    address: '',
    occupation: '',
    study_level: '',
  });
  const [schemes, setSchemes] = useState([]);
  const [autofill, setAutofill] = useState(null);
  const [selectedSlug, setSelectedSlug] = useState('');
  const [latestAnswer, setLatestAnswer] = useState(null);
  const [queryFocused, setQueryFocused] = useState(false);
  const [isBusy, setIsBusy] = useState(false);

  // Restore saved state immediately from localStorage & sync with SQLite backend on page load/refresh
  useEffect(() => {
    try {
      const cachedRaw = localStorage.getItem(STORAGE_KEY_STATE);
      if (cachedRaw) {
        const cached = JSON.parse(cachedRaw);
        if (cached.language) setLanguage(cached.language);
        if (cached.step) setStep(cached.step === 'ask' ? 'form' : cached.step);
        if (cached.profile) setProfile((prev) => ({ ...prev, ...cached.profile }));
        if (cached.selectedSlug) setSelectedSlug(cached.selectedSlug);
      }
    } catch {
      // Ignore corrupt localStorage
    }

    fetch(`/api/session/${sessionId}`)
      .then((r) => r.json())
      .then((data) => {
        const sess = data.session;
        if (sess) {
          if (sess.language) setLanguage(sess.language);
          if (sess.current_step) {
            setStep(sess.current_step === 'ask' ? 'form' : sess.current_step);
          }
          if (sess.profile && Object.keys(sess.profile).length > 0) {
            setProfile((prev) => ({ ...prev, ...sess.profile }));
          }
          if (sess.selected_scheme_slug) setSelectedSlug(sess.selected_scheme_slug);
        }
        if (data.recommended_schemes) setSchemes(data.recommended_schemes);
        if (data.autofill) setAutofill(data.autofill);
      })
      .catch(() => {
        // Offline fallback keeps cached localStorage values
      });
  }, [sessionId]);

  // Persist locally on every change so page refresh never loses progress
  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY_STATE,
        JSON.stringify({ step, language, profile, selectedSlug })
      );
    } catch {
      // Ignore storage quota errors
    }
  }, [step, language, profile, selectedSlug]);

  const syncSession = async (patch) => {
    setIsBusy(true);
    try {
      const res = await fetch(`/api/session/${sessionId}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.recommended_schemes) setSchemes(data.recommended_schemes);
        if (data.autofill) setAutofill(data.autofill);
        if (data.session?.profile) {
          setProfile((prev) => ({ ...prev, ...data.session.profile }));
        }
        if (data.session?.selected_scheme_slug) {
          setSelectedSlug(data.session.selected_scheme_slug);
        }
      }
    } finally {
      setIsBusy(false);
    }
  };

  // Step 1 -> Step 2 (Basic Questions Form comes BEFORE Scheme Query box & Mic button)
  const handleSelectLanguage = async (langCode) => {
    setLanguage(langCode);
    setStep('form');
    await syncSession({ language: langCode, current_step: 'form' });
  };

  // Step 2 -> Step 3 (Same-page Scheme Query Box + Mic Button + Auto-Fill + Step-by-Step Guidance)
  const handleSubmitForm = async (submittedProfile) => {
    setQueryFocused(false);
    setStep('guidance');
    await syncSession({
      language,
      profile: submittedProfile,
      current_step: 'guidance',
    });
  };

  const handleShowAllSchemes = async () => {
    setQueryFocused(false);
    setLatestAnswer(null);
    await syncSession({ language, profile, selected_scheme_slug: '' });
  };

  const handleSelectScheme = async (slug) => {
    setSelectedSlug(slug);
    await syncSession({ selected_scheme_slug: slug, profile });
    window.scrollTo({ top: 320, behavior: 'smooth' });
  };

  const handleSchemeChat = async (text) => {
    setIsBusy(true);
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: sessionId,
          message: text,
          language,
          speak_response: false,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        const replyLang = data.language || language;
        setLanguage(replyLang);
        setQueryFocused(true);
        setLatestAnswer({
          query: text,
          text: data.reply,
          language: replyLang,
          source_url: data.source_url,
          fallback_url: data.fallback_url,
        });
        if (data.session?.profile) setProfile((prev) => ({ ...prev, ...data.session.profile }));
        setSchemes(data.schemes || []);
        setAutofill(data.autofill || null);
        if (data.schemes?.[0]?.slug) setSelectedSlug(data.schemes[0].slug);
        if (voiceAuto && data.reply) {
          speakText(data.reply, replyLang);
        }
      }
    } finally {
      setIsBusy(false);
    }
  };

  const t = UI_TEXT[language] || UI_TEXT.en;
  const stepOrder = ['language', 'form', 'guidance'];
  const currentIdx = stepOrder.indexOf(step);

  return (
    <div className="bv-container">
      {/* Simple White & Pastel Blue Header */}
      <header className="bv-header no-print">
        <div className="bv-brand">
          <div className="bv-logo">
            <Mic size={22} />
          </div>
          <div>
            <h1 className="bv-title">{t.brandTitle}</h1>
            <p className="bv-subtitle">{t.brandSubtitle}</p>
          </div>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          <button
            type="button"
            className="bv-btn-outline"
            onClick={() => {
              const next = !voiceAuto;
              setVoiceAuto(next);
              if (!next) stopSpeaking();
            }}
          >
            {voiceAuto ? <Volume2 size={17} /> : <VolumeX size={17} />}
            {voiceAuto ? t.voiceAutoOn : t.voiceAutoOff}
          </button>

          <button
            type="button"
            className="bv-btn-pastel"
            onClick={() => {
              setStep('language');
              syncSession({ current_step: 'language' });
            }}
          >
            <Globe size={17} /> {t.changeLang}
          </button>
        </div>
      </header>

      {/* Visual Step Progress */}
      <div className="bv-progress no-print" aria-hidden="true">
        {stepOrder.map((s, i) => (
          <div key={s} className={`bv-progress-bar ${i <= currentIdx ? 'done' : ''}`} />
        ))}
      </div>

      {/* Step 1: Language Selection */}
      {step === 'language' && (
        <LanguageStep currentLang={language} onSelectLanguage={handleSelectLanguage} />
      )}

      {/* Step 2 (Basic Questions) & Step 3 (Same-Page Query Box + Auto-Fill + Step-by-Step Guidance) */}
      {(step === 'form' || step === 'guidance') && (
        <>
          <BasicFormStep
            language={language}
            voiceAuto={voiceAuto}
            suppressAutoIntro={false}
            profile={profile}
            onChangeProfile={setProfile}
            onSubmitForm={handleSubmitForm}
            isSubmitted={step === 'guidance'}
            isBusy={isBusy}
          />

          {step === 'guidance' && (
            <SchemeGuidancePanel
              language={language}
              schemes={schemes}
              autofill={autofill}
              selectedSlug={selectedSlug}
              queryFocused={queryFocused}
              onShowAllSchemes={handleShowAllSchemes}
              onSelectScheme={handleSelectScheme}
              latestAnswer={latestAnswer}
              onSendChat={handleSchemeChat}
              isBusy={isBusy}
            />
          )}
        </>
      )}
    </div>
  );
}
