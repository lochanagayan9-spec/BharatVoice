import React from 'react';
import { Volume2 } from 'lucide-react';
import { speakText } from '../utils/speech';
import { UI_TEXT } from '../i18n/translations';

const LANGUAGES = [
  {
    code: 'en',
    nativeName: 'English',
    sub: 'Continue in English',
    greeting: 'Welcome to BharatVoice. Tap English to continue.',
  },
  {
    code: 'kn',
    nativeName: 'ಕನ್ನಡ',
    sub: 'ಕನ್ನಡದಲ್ಲಿ ಮುಂದುವರಿಯಿರಿ',
    greeting: 'ಭಾರತ್ ವಾಯ್ಸ್ ಗೆ ಸ್ವಾಗತ. ಕನ್ನಡದಲ್ಲಿ ಮುಂದುವರಿಯಲು ಒತ್ತಿ.',
  },
  {
    code: 'hi',
    nativeName: 'हिन्दी',
    sub: 'हिन्दी में आगे बढ़ें',
    greeting: 'भारतवॉइस में आपका स्वागत है। हिन्दी में आगे बढ़ने के लिए दबाएं।',
  },
];

export default function LanguageStep({ currentLang, onSelectLanguage }) {
  const t = UI_TEXT[currentLang] || UI_TEXT.en;

  return (
    <div className="bv-card">
      <div className="bv-question-header">
        <div>
          <h2 style={{ margin: '0 0 6px', fontSize: '1.45rem' }}>{t.step1Title}</h2>
          <p style={{ margin: 0, color: 'var(--text-muted)' }}>{t.step1Desc}</p>
        </div>
        <button
          type="button"
          className="bv-speak-btn"
          title={t.listen}
          onClick={() => speakText(`${t.step1Title}. ${t.step1Desc}`, currentLang)}
        >
          <Volume2 size={20} />
        </button>
      </div>

      <div className="bv-lang-grid">
        {LANGUAGES.map((lang) => (
          <div
            key={lang.code}
            role="button"
            tabIndex={0}
            className={`bv-lang-card ${currentLang === lang.code ? 'active' : ''}`}
            onClick={() => onSelectLanguage(lang.code)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') onSelectLanguage(lang.code);
            }}
          >
            <div style={{ fontSize: '1.6rem', fontWeight: 700, color: 'var(--accent-blue-dark)' }}>
              {lang.nativeName}
            </div>
            <div style={{ marginTop: 6, color: 'var(--text-muted)', fontSize: '0.96rem' }}>
              {lang.sub}
            </div>
            <button
              type="button"
              className="bv-btn-pastel"
              style={{ marginTop: 14, padding: '6px 12px', fontSize: '0.86rem' }}
              onClick={(e) => {
                e.stopPropagation();
                speakText(lang.greeting, lang.code);
              }}
            >
              <Volume2 size={16} /> {UI_TEXT[lang.code].listen}
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
