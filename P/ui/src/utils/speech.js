const BROWSER_LANG_CODE = {
  en: 'en-IN',
  kn: 'kn-IN',
  hi: 'hi-IN',
};

let currentAudio = null;
let speechSeq = 0;
let browserSpeechBlocked = false;
let cachedHealth = null;
let cachedHealthAt = 0;
const ttsClientCache = new Map();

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

function splitSpeechChunks(text, maxLen = 200) {
  const sentences = text.split(/(?<=[.!?।])\s+/);
  const chunks = [];
  let cur = '';
  for (const s of sentences) {
    if (!s) continue;
    if (cur && cur.length + s.length + 1 > maxLen) {
      chunks.push(cur.trim());
      cur = s;
    } else {
      cur = cur ? `${cur} ${s}` : s;
    }
  }
  if (cur.trim()) chunks.push(cur.trim());

  // Further split any overly long single sentence by words
  const finalChunks = [];
  for (const ch of chunks) {
    if (ch.length <= maxLen) {
      finalChunks.push(ch);
      continue;
    }
    const words = ch.split(' ');
    let buf = '';
    for (const w of words) {
      if (buf && buf.length + w.length + 1 > maxLen) {
        finalChunks.push(buf.trim());
        buf = w;
      } else {
        buf = buf ? `${buf} ${w}` : w;
      }
    }
    if (buf.trim()) finalChunks.push(buf.trim());
  }
  return finalChunks.slice(0, 10);
}

async function fetchTtsChunk(chunkText, language) {
  const cacheKey = `${language}:${chunkText}`;
  if (ttsClientCache.has(cacheKey)) {
    return ttsClientCache.get(cacheKey);
  }
  try {
    const res = await fetch('/api/speech/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: chunkText, language }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.audio_base64) {
        const url = `data:${data.mime_type || 'audio/mpeg'};base64,${data.audio_base64}`;
        ttsClientCache.set(cacheKey, url);
        return url;
      }
    }
  } catch {
    // ignore and let caller fall back
  }
  return null;
}

function playAudioUrl(dataUrl, mySeq) {
  return new Promise((resolve) => {
    if (mySeq !== speechSeq) {
      resolve('cancelled');
      return;
    }
    const audio = new Audio(dataUrl);
    currentAudio = audio;
    audio.onended = () => resolve('ended');
    audio.onerror = () => resolve('error');
    audio.play().catch(() => resolve('blocked'));
  });
}

export async function speakText(text, language = 'en') {
  const clean = cleanSpeechText(text);
  if (!clean) return;
  stopSpeaking();
  const mySeq = speechSeq;

  const chunks = splitSpeechChunks(clean, 200);
  if (chunks.length === 0) return;

  // Fetch chunk 0 immediately and pre-fetch chunk 1 in parallel so playback starts fast
  let nextPromise = fetchTtsChunk(chunks[0], language);
  for (let i = 0; i < chunks.length; i++) {
    if (mySeq !== speechSeq) return;
    const dataUrl = await nextPromise;
    if (mySeq !== speechSeq) return;

    if (i + 1 < chunks.length) {
      nextPromise = fetchTtsChunk(chunks[i + 1], language);
    }

    if (dataUrl) {
      const status = await playAudioUrl(dataUrl, mySeq);
      if (status === 'cancelled' || status === 'blocked') return;
    } else if (i === 0 && typeof window !== 'undefined' && 'speechSynthesis' in window) {
      // Browser fallback only if backend TTS failed completely on first chunk
      setTimeout(() => {
        if (mySeq !== speechSeq) return;
        const utter = new SpeechSynthesisUtterance(clean);
        utter.lang = BROWSER_LANG_CODE[language] || 'en-IN';
        utter.rate = 0.95;
        window.__bvActiveUtterance = utter;
        window.speechSynthesis.speak(utter);
      }, 60);
      return;
    }
  }
}

async function encodeWav16kClean(floatChunks, inputSampleRate) {
  const totalLen = floatChunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const chunk of floatChunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  const targetRate = 16000;
  let full16k;
  // Use browser-native anti-aliased sinc resampling via OfflineAudioContext when available
  if (typeof OfflineAudioContext !== 'undefined' && totalLen > 0) {
    try {
      const targetLen = Math.max(1, Math.ceil((totalLen * targetRate) / inputSampleRate));
      const offline = new OfflineAudioContext(1, targetLen, targetRate);
      const buf = offline.createBuffer(1, totalLen, inputSampleRate);
      buf.copyToChannel(merged, 0);
      const src = offline.createBufferSource();
      src.buffer = buf;
      src.connect(offline.destination);
      src.start(0);
      const rendered = await offline.startRendering();
      full16k = rendered.getChannelData(0);
    } catch {
      full16k = null;
    }
  }

  if (!full16k) {
    const ratio = inputSampleRate / targetRate;
    const outLen = Math.max(1, Math.floor(merged.length / ratio));
    full16k = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      full16k[i] = merged[Math.min(Math.floor(i * ratio), merged.length - 1)] || 0;
    }
  }

  // Remove DC offset so laptop/USB mic electrical bias doesn't distort levels
  let mean = 0;
  for (let i = 0; i < full16k.length; i++) mean += full16k[i];
  mean /= Math.max(1, full16k.length);
  const centered = new Float32Array(full16k.length);
  let peak = 0;
  for (let i = 0; i < full16k.length; i++) {
    const v = full16k[i] - mean;
    centered[i] = v;
    const av = Math.abs(v);
    if (av > peak) peak = av;
  }

  // Silence guard: avoid sending pure digital silence to Whisper (prevents hallucinations)
  if (peak < 0.004) {
    return null;
  }

  // Normalize soft speech gently (up to 10x gain) so 16-bit PCM stays crisp
  if (peak < 0.75) {
    const gain = Math.min(10.0, 0.8 / peak);
    for (let i = 0; i < centered.length; i++) {
      centered[i] = Math.max(-1, Math.min(1, centered[i] * gain));
    }
  }

  // Trim dead silence relative to peak with 220ms padding so word edges aren't clipped
  const trimThresh = Math.max(0.015, Math.min(0.06, (peak < 0.75 ? 0.8 : peak) * 0.04));
  const pad = Math.floor(targetRate * 0.22);
  let firstActive = 0;
  let lastActive = centered.length - 1;
  while (firstActive < centered.length && Math.abs(centered[firstActive]) < trimThresh) firstActive++;
  while (lastActive > firstActive && Math.abs(centered[lastActive]) < trimThresh) lastActive--;
  const startIdx = firstActive < lastActive ? Math.max(0, firstActive - pad) : 0;
  const endIdx = firstActive < lastActive ? Math.min(centered.length, lastActive + pad) : centered.length;
  const resampled = centered.subarray(startIdx, endIdx);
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
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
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

function downsampleToLinear16(floatData, inputSampleRate, targetRate = 16000) {
  const ratio = inputSampleRate / targetRate;
  const outLen = Math.max(1, Math.floor(floatData.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(floatData.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += floatData[j];
      count++;
    }
    const sample = count > 0 ? sum / count : floatData[start] || 0;
    const clamped = Math.max(-1, Math.min(1, sample));
    out[i] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
  }
  return out;
}

/**
 * Reliable mic capture across Chrome, Edge, Firefox, and embedded webviews.
 * Uses Sarvam saaras:v4 Realtime WebSocket (linear16 16kHz, stream_type=fast) when active,
 * otherwise streams live Chrome/Edge Web Speech API or falls back to WAV + REST/Faster-Whisper.
 */
export function startVoiceInput({
  language = 'en',
  onTranscript,
  onInterim,
  onLevel,
  onError,
  onStop,
  onStatus,
}) {
  const SpeechRecognition =
    typeof window !== 'undefined' && (window.SpeechRecognition || window.webkitSpeechRecognition);

  let audioStream = null;
  let audioCtx = null;
  let processor = null;
  let sourceNode = null;
  let muteGain = null;
  let recognition = null;
  let ws = null;
  let fallingBackToRecorder = false;
  let stopped = false;
  let recorderStopFn = null;

  // Stop any playing TTS so the microphone never hears the app speaking
  stopSpeaking();

  const releaseAudio = () => {
    if (processor) {
      try {
        processor.disconnect();
      } catch {
        // ignore
      }
      processor = null;
    }
    if (muteGain) {
      try {
        muteGain.disconnect();
      } catch {
        // ignore
      }
      muteGain = null;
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
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (stopped) {
        releaseAudio();
        return;
      }

      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      try {
        audioCtx = new AudioContextCls({ sampleRate: 16000 });
      } catch {
        audioCtx = new AudioContextCls();
      }
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      sourceNode = audioCtx.createMediaStreamSource(audioStream);
      processor = audioCtx.createScriptProcessor(2048, 1, 1);
      // Route through zero-gain node so mic audio never echoes through speakers
      muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;

      const chunks = [];
      const sampleRate = audioCtx.sampleRate || 48000;
      const startTime = Date.now();
      let noiseFloor = 0.005;
      let speechFrames = 0;
      let heardSpeech = false;
      let lastSpeechAt = Date.now();
      let submitting = false;

      const submitAudio = async () => {
        if (submitting || stopped) return;
        submitting = true;
        const captured = chunks.slice();
        releaseAudio();
        if (onLevel) onLevel(0);

        if (captured.length === 0 || !heardSpeech) {
          if (onError) onError('No speech detected. Please tap the mic and speak clearly.');
          finish();
          return;
        }
        if (onStatus) onStatus('transcribing');
        try {
          const wavBlob = await encodeWav16kClean(captured, sampleRate);
          if (!wavBlob) {
            if (onError) onError('Your voice sounded too quiet. Please speak closer to the mic.');
            finish();
            return;
          }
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

        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);
        if (onLevel) onLevel(Math.min(1, rms * 12));

        const now = Date.now();
        // Adaptive noise floor so background fan hum never traps the recorder for 15s
        const speechThreshold = Math.max(0.012, noiseFloor * 2.5);
        if (rms < speechThreshold) {
          noiseFloor = noiseFloor * 0.92 + rms * 0.08;
        }

        if (now - startTime > 180 && rms > speechThreshold) {
          speechFrames += 1;
          if (speechFrames >= 2) {
            heardSpeech = true;
            lastSpeechAt = now;
          }
        } else {
          speechFrames = 0;
        }

        if (
          (heardSpeech && now - lastSpeechAt > 900) ||
          (!heardSpeech && now - startTime > 6500) ||
          now - startTime > 15000
        ) {
          submitAudio();
        }
      };

      sourceNode.connect(processor);
      processor.connect(muteGain);
      muteGain.connect(audioCtx.destination);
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
      recognition.interimResults = true;
      recognition.continuous = false;
      recognition.maxAlternatives = 1;
      if (onStatus) onStatus('recording');

      let finalText = '';
      recognition.onresult = (event) => {
        let interim = '';
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const txt = event.results[i]?.[0]?.transcript || '';
          if (event.results[i].isFinal) {
            finalText += (finalText ? ' ' : '') + txt;
          } else {
            interim += txt;
          }
        }
        if (interim && onInterim) onInterim(interim.trim());
        if (finalText && onTranscript) onTranscript(finalText.trim());
      };

      recognition.onerror = (ev) => {
        if (ev.error === 'not-allowed') {
          if (onError) {
            onError('Microphone permission was blocked. Please allow mic access in your browser.');
          }
          finish();
          return;
        }
        if (ev.error === 'no-speech') {
          if (onError) {
            onError('No speech heard. Please tap the mic and speak right away.');
          }
          finish();
          return;
        }
        // Only fall back to local WAV+Whisper if Google Web Speech service is unavailable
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

  async function startSarvamRealtimeStt() {
    if (!navigator.mediaDevices?.getUserMedia) {
      startBrowserRecognition();
      return;
    }
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/api/speech/stt/ws?language=${encodeURIComponent(language)}`;

    let latestPartial = '';
    let finalDelivered = false;
    let stoppingWs = false;
    let capturedFallbackChunks = [];
    let sampleRate = 48000;

    try {
      audioStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (stopped) {
        releaseAudio();
        return;
      }

      ws = new WebSocket(wsUrl);
      ws.binaryType = 'arraybuffer';

      await new Promise((resolve, reject) => {
        const timer = setTimeout(() => reject(new Error('ws_timeout')), 4000);
        ws.onopen = () => {
          clearTimeout(timer);
          resolve();
        };
        ws.onerror = () => {
          clearTimeout(timer);
          reject(new Error('ws_error'));
        };
      });

      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioContextCls();
      if (audioCtx.state === 'suspended') {
        await audioCtx.resume();
      }
      sampleRate = audioCtx.sampleRate || 48000;
      sourceNode = audioCtx.createMediaStreamSource(audioStream);
      processor = audioCtx.createScriptProcessor(2048, 1, 1);
      muteGain = audioCtx.createGain();
      muteGain.gain.value = 0;

      const startTime = Date.now();
      let heardSpeech = false;
      let lastSpeechAt = Date.now();

      const stopStreaming = () => {
        if (stoppingWs || stopped) return;
        stoppingWs = true;
        if (onStatus) onStatus('transcribing');
        try {
          if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ event: 'stop' }));
          }
        } catch {
          // ignore
        }
        releaseAudio();
        // Safety timeout if final transcript doesn't arrive within 2.5s
        setTimeout(() => {
          if (!finalDelivered && !stopped) {
            if (latestPartial && onTranscript) {
              finalDelivered = true;
              onTranscript(latestPartial);
            } else if (!latestPartial && onError) {
              onError('Could not catch words clearly. Please speak again.');
            }
            try {
              ws?.close();
            } catch {
              // ignore
            }
            finish();
          }
        }, 2500);
      };

      recorderStopFn = stopStreaming;

      ws.onmessage = (ev) => {
        if (stopped) return;
        try {
          const data = JSON.parse(ev.data);
          if (data.event === 'fallback') {
            try {
              ws.close();
            } catch {
              // ignore
            }
            releaseAudio();
            startWavRecorderStt();
            return;
          }
          if (data.event === 'transcript.partial' && data.text) {
            latestPartial = data.text;
            if (onInterim) onInterim(latestPartial);
          } else if (data.event === 'transcript.final') {
            const finalTxt = (data.text || latestPartial || '').trim();
            if (finalTxt && onTranscript && !finalDelivered) {
              finalDelivered = true;
              onTranscript(finalTxt);
              try {
                ws.close();
              } catch {
                // ignore
              }
              finish();
            }
          }
        } catch {
          // ignore malformed event
        }
      };

      ws.onclose = () => {
        if (!finalDelivered && !stopped) {
          if (latestPartial && onTranscript) {
            finalDelivered = true;
            onTranscript(latestPartial);
            finish();
          } else if (stoppingWs) {
            finish();
          }
        }
      };

      processor.onaudioprocess = (ev) => {
        if (stoppingWs || stopped) return;
        const input = ev.inputBuffer.getChannelData(0);
        capturedFallbackChunks.push(new Float32Array(input));
        const pcm16 = downsampleToLinear16(input, sampleRate, 16000);
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(pcm16.buffer);
        }

        let sumSq = 0;
        for (let i = 0; i < input.length; i++) sumSq += input[i] * input[i];
        const rms = Math.sqrt(sumSq / input.length);
        const now = Date.now();
        if (rms > 0.01) {
          heardSpeech = true;
          lastSpeechAt = now;
        }
        if ((heardSpeech && now - lastSpeechAt > 900) || now - startTime > 12000) {
          stopStreaming();
        }
      };

      sourceNode.connect(processor);
      processor.connect(muteGain);
      muteGain.connect(audioCtx.destination);
      if (onStatus) onStatus('recording');
    } catch {
      try {
        ws?.close();
      } catch {
        // ignore
      }
      releaseAudio();
      startWavRecorderStt();
    }
  }

  const routeStt = (health) => {
    if (stopped) return;
    if (health?.realtime_ws_ready) {
      startSarvamRealtimeStt();
    } else if (health?.server_stt_ready) {
      startWavRecorderStt();
    } else {
      startBrowserRecognition();
    }
  };

  if (cachedHealth && Date.now() - cachedHealthAt < 5000) {
    routeStt(cachedHealth);
  } else {
    fetch('/api/health')
      .then((r) => r.json())
      .then((health) => {
        cachedHealth = health;
        cachedHealthAt = Date.now();
        routeStt(health);
      })
      .catch(() => startBrowserRecognition());
  }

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
