const BROWSER_LANG_CODE = {
  en: 'en-IN',
  kn: 'kn-IN',
  hi: 'hi-IN',
};

let currentAudio = null;
let speechSeq = 0;
let browserSpeechBlocked = false;

export function stopSpeaking() {
  speechSeq += 1;
  if (currentAudio) {
    try {
      currentAudio.pause();
      currentAudio.src = '';
    } catch {
      // ignore
    }
    currentAudio = null;
  }
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // ignore
    }
  }
}

function cleanSpeechText(raw) {
  return (raw || '')
    .replace(/https?:\/\/\S+/g, '')
    .replace(/(?:^|\n)\s*\d+\.\s+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export async function speakText(text, language = 'en') {
  const clean = cleanSpeechText(text);
  if (!clean) return;
  stopSpeaking();
  const mySeq = speechSeq;

  // 1. Primary: Backend TTS (Sarvam AI when credits available, or neural Edge-TTS for en/kn/hi)
  try {
    const res = await fetch('/api/speech/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: clean.slice(0, 1500), language }),
    });
    if (mySeq !== speechSeq) return;
    if (res.ok) {
      const data = await res.json();
      if (data.audio_base64) {
        const audio = new Audio(
          `data:${data.mime_type || 'audio/mpeg'};base64,${data.audio_base64}`
        );
        currentAudio = audio;
        try {
          await audio.play();
          return;
        } catch {
          // Autoplay blocked without click gesture; fall back silently to browser TTS
        }
      }
    }
  } catch {
    // Fall back to browser SpeechSynthesis
  }

  if (mySeq !== speechSeq) return;

  // 2. Fallback: Browser Web SpeechSynthesis
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    setTimeout(() => {
      if (mySeq !== speechSeq) return;
      const utter = new SpeechSynthesisUtterance(clean);
      utter.lang = BROWSER_LANG_CODE[language] || 'en-IN';
      utter.rate = 0.95;
      window.__bvActiveUtterance = utter;
      utter.onend = () => {
        if (window.__bvActiveUtterance === utter) {
          window.__bvActiveUtterance = null;
        }
      };
      window.speechSynthesis.speak(utter);
    }, 60);
  }
}

function encodeWav16k(floatChunks, inputSampleRate) {
  const totalLen = floatChunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const chunk of floatChunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  // Downsample linearly to 16000 Hz for fast, lossless Faster-Whisper / Sarvam decoding
  const targetRate = 16000;
  const ratio = inputSampleRate / targetRate;
  const outLen = Math.max(1, Math.floor(merged.length / ratio));
  const full16k = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = merged[idx] || 0;
    const s1 = merged[Math.min(idx + 1, merged.length - 1)] || s0;
    full16k[i] = s0 + (s1 - s0) * frac;
  }

  // Trim leading/trailing silence (keep 160ms padding) to shrink audio sent to STT
  const pad = Math.floor(targetRate * 0.16);
  let firstActive = 0;
  let lastActive = full16k.length - 1;
  while (firstActive < full16k.length && Math.abs(full16k[firstActive]) < 0.008) firstActive++;
  while (lastActive > firstActive && Math.abs(full16k[lastActive]) < 0.008) lastActive--;
  const startIdx = firstActive < lastActive ? Math.max(0, firstActive - pad) : 0;
  const endIdx = firstActive < lastActive ? Math.min(full16k.length, lastActive + pad) : full16k.length;
  const resampled = full16k.subarray(startIdx, endIdx);
  const trimmedLen = Math.max(1, resampled.length);

  const buffer = new ArrayBuffer(44 + trimmedLen * 2);
  const view = new DataView(buffer);
  const writeStr = (off, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + trimmedLen * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, trimmedLen * 2, true);

  let byteOff = 44;
  for (let i = 0; i < trimmedLen; i++) {
    const s = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(byteOff, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    byteOff += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

/**
 * Reliable mic capture across Chrome, Edge, Firefox, and embedded webviews.
 * Uses browser SpeechRecognition when available & working, otherwise records 16kHz PCM WAV
 * with automatic silence detection and sends to /api/speech/stt (Sarvam or Faster-Whisper).
 */
export function startVoiceInput({ language = 'en', onTranscript, onError, onStop, onStatus }) {
  const SpeechRecognition =
    typeof window !== 'undefined' && (window.SpeechRecognition || window.webkitSpeechRecognition);

  let audioStream = null;
  let audioCtx = null;
  let processor = null;
  let sourceNode = null;
  let recognition = null;
  let fallingBackToRecorder = false;
  let stopped = false;
  let recorderStopFn = null;

  const releaseAudio = () => {
    if (processor) {
      try {
        processor.disconnect();
      } catch {
        // ignore
      }
      processor = null;
    }
    if (sourceNode) {
      try {
        sourceNode.disconnect();
      } catch {
        // ignore
      }
      sourceNode = null;
    }
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch {
        // ignore
      }
      audioCtx = null;
    }
    if (audioStream) {
      audioStream.getTracks().forEach((t) => t.stop());
      audioStream = null;
    }
  };

  const finish = () => {
    if (stopped) return;
    stopped = true;
    releaseAudio();
    if (onStatus) onStatus('idle');
    if (onStop) onStop();
  };

  async function startWavRecorderStt() {
    if (!navigator.mediaDevices?.getUserMedia) {
      if (onError) onError('Microphone access is not available in this browser. Please type your answer.');
      finish();
      return;
    }
    try {
      audioStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      if (stopped) {
        releaseAudio();
        return;
      }

      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioContextCls();
      sourceNode = audioCtx.createMediaStreamSource(audioStream);
      processor = audioCtx.createScriptProcessor(4096, 1, 1);

      const chunks = [];
      const sampleRate = audioCtx.sampleRate || 48000;
      const startTime = Date.now();
      let heardSpeech = false;
      let lastSpeechAt = Date.now();
      let submitting = false;

      const submitAudio = async () => {
        if (submitting || stopped) return;
        submitting = true;
        const captured = chunks.slice();
        releaseAudio();

        if (captured.length === 0) {
          if (onError) onError('No audio was captured. Please tap the mic and speak.');
          finish();
          return;
        }
        if (onStatus) onStatus('transcribing');
        try {
          const wavBlob = encodeWav16k(captured, sampleRate);
          const fd = new FormData();
          fd.append('file', wavBlob, 'voice.wav');
          fd.append('language', language);
          const sttRes = await fetch('/api/speech/stt', { method: 'POST', body: fd });
          if (sttRes.ok) {
            const payload = await sttRes.json();
            if (payload.transcript && onTranscript) {
              onTranscript(payload.transcript);
              finish();
              return;
            }
          }
          if (onError) onError('Could not catch words clearly. Please speak closer to the mic or type.');
        } catch {
          if (onError) onError('Speech transcription failed. Please try again.');
        }
        finish();
      };

      recorderStopFn = submitAudio;

      processor.onaudioprocess = (ev) => {
        if (submitting || stopped) return;
        const input = ev.inputBuffer.getChannelData(0);
        chunks.push(new Float32Array(input));

        // Compute RMS energy for automatic silence stop
        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);
        const now = Date.now();
        if (rms > 0.015) {
          heardSpeech = true;
          lastSpeechAt = now;
        }
        // Stop automatically ~1.0s after speech finishes, or after 12s max
        if ((heardSpeech && now - lastSpeechAt > 1000) || now - startTime > 12000) {
          submitAudio();
        }
      };

      sourceNode.connect(processor);
      processor.connect(audioCtx.destination);
      if (onStatus) onStatus('recording');
    } catch (err) {
      releaseAudio();
      const msg =
        err?.name === 'NotAllowedError'
          ? 'Microphone permission was blocked. Please allow mic access in your browser.'
          : 'No working microphone was detected on this device.';
      if (onError) onError(msg);
      finish();
    }
  }

  function startBrowserRecognition() {
    if (!SpeechRecognition || browserSpeechBlocked) {
      startWavRecorderStt();
      return;
    }
    try {
      recognition = new SpeechRecognition();
      recognition.lang = BROWSER_LANG_CODE[language] || 'en-IN';
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;
      if (onStatus) onStatus('recording');

      recognition.onresult = (event) => {
        const transcript = event.results?.[0]?.[0]?.transcript || '';
        if (transcript && onTranscript) onTranscript(transcript);
      };
      recognition.onerror = (ev) => {
        if (ev.error === 'not-allowed') {
          if (onError) {
            onError('Microphone permission was blocked. Please allow mic access in your browser.');
          }
          finish();
          return;
        }
        // Embedded webview / network Web Speech failure -> hand off cleanly to WAV + Faster-Whisper
        browserSpeechBlocked = true;
        fallingBackToRecorder = true;
        try {
          recognition.stop();
        } catch {
          // ignore
        }
        startWavRecorderStt();
      };
      recognition.onend = () => {
        if (!fallingBackToRecorder) {
          finish();
        }
      };
      recognition.start();
    } catch {
      browserSpeechBlocked = true;
      startWavRecorderStt();
    }
  }

  fetch('/api/health')
    .then((r) => r.json())
    .then((health) => {
      if (stopped) return;
      if (health?.cloud_stt_ready) {
        startWavRecorderStt();
      } else {
        startBrowserRecognition();
      }
    })
    .catch(() => startBrowserRecognition());

  return () => {
    if (recorderStopFn) {
      recorderStopFn();
    } else if (recognition && !fallingBackToRecorder) {
      try {
        recognition.stop();
      } catch {
        finish();
      }
    } else {
      finish();
    }
  };
}
