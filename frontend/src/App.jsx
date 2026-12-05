import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowRight, AudioLines, BadgeCheck, BrainCircuit, Camera, CameraOff,
  Check, ChevronRight, CircleHelp, Clock3, FileText, Headphones,
  LoaderCircle, Mic, MicOff, Radio, ShieldCheck, Sparkles, UploadCloud,
  Volume2, VolumeX, Waves, X
} from 'lucide-react';

const API_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

async function api(path, options = {}) {
  const started = performance.now();
  const { timeoutMs = 180000, ...fetchOptions } = options;
  console.info(`[FRONTEND API] -> ${path}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...fetchOptions, signal: fetchOptions.signal || controller.signal });
  } catch (error) {
    if (error.name === 'AbortError') throw new Error('The request took longer than 3 minutes. Check the backend terminal for the exact stage.');
    throw new Error('Cannot reach the backend. Confirm FastAPI is running and VITE_API_BASE_URL is correct.');
  } finally {
    window.clearTimeout(timeout);
  }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    console.error(`[FRONTEND API] <- ${path} HTTP ${response.status}`, payload);
    throw new Error(payload.detail || 'Something went wrong. Please try again.');
  }
  console.info(`[FRONTEND API] <- ${path} HTTP ${response.status} in ${((performance.now() - started) / 1000).toFixed(2)}s`);
  return payload;
}

function App() {
  const [phase, setPhase] = useState('setup');
  const [file, setFile] = useState(null);
  const [profile, setProfile] = useState(null);
  const [strategy, setStrategy] = useState(null);
  const [session, setSession] = useState(null);
  const [question, setQuestion] = useState(null);
  const [progress, setProgress] = useState({ current: 0, total: 18 });
  const [answer, setAnswer] = useState('');
  const [evaluation, setEvaluation] = useState(null);
  const [summary, setSummary] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [cameraOn, setCameraOn] = useState(false);
  const [listening, setListening] = useState(false);
  const [recording, setRecording] = useState(false);
  const [muted, setMuted] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [stageMessage, setStageMessage] = useState('Ready to prepare your interview');
  const videoRef = useRef(null);
  const cameraStreamRef = useRef(null);
  const recorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const recognitionRef = useRef(null);
  const recognitionTranscriptRef = useRef('');
  const recognitionErrorRef = useRef('');
  const audioRef = useRef(null);
  const speechUtteranceRef = useRef(null);
  const submittingRef = useRef(false);
  const sessionRef = useRef(null);
  const questionRef = useRef(null);

  const stopCamera = useCallback(() => {
    cameraStreamRef.current?.getTracks().forEach(track => track.stop());
    cameraStreamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
  }, []);

  const stopLiveSession = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.abort();
      recognitionRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      recorderRef.current.stop();
    }
    recorderRef.current?.stream?.getTracks().forEach(track => track.stop());
    recorderRef.current = null;
    audioRef.current?.pause();
    if (audioRef.current?.src?.startsWith('blob:')) URL.revokeObjectURL(audioRef.current.src);
    audioRef.current = null;
    window.speechSynthesis?.cancel();
    speechUtteranceRef.current = null;
    cameraStreamRef.current?.getTracks().forEach(track => track.stop());
    cameraStreamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
    setListening(false);
    setRecording(false);
  }, []);

  useEffect(() => () => {
    recognitionRef.current?.abort();
    recorderRef.current?.stream?.getTracks().forEach(track => track.stop());
    cameraStreamRef.current?.getTracks().forEach(track => track.stop());
    audioRef.current?.pause();
    window.speechSynthesis?.cancel();
  }, []);

  const enableCamera = async () => {
    setCameraError('');
    try {
      const cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: false,
      });
      cameraStreamRef.current = cameraStream;
      if (videoRef.current) videoRef.current.srcObject = cameraStream;
      setCameraOn(true);
    } catch {
      setCameraError('Camera access was blocked. Allow camera permission in your browser settings.');
    }
  };

  const analyzeResume = async () => {
    if (!file) return;
    setBusy(true); setError('');
    try {
      const body = new FormData();
      body.append('file', file);
      const result = await api('/api/v1/candidates/analyze', { method: 'POST', body });
      setProfile(result.candidate_profile);
      setStrategy(result.interview_strategy);
      setPhase('ready');
    } catch (err) { setError(err.message); }
    finally { setBusy(false); }
  };

  const speakWithBrowser = text => new Promise((resolve, reject) => {
    if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) {
      reject(new Error('Browser speech synthesis is not available.'));
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.lang = 'en-US';
    utterance.volume = muted ? 0 : 1;
    utterance.rate = 1;
    const preferredVoice = window.speechSynthesis.getVoices()
      .find(voice => voice.lang?.toLowerCase().startsWith('en-us'));
    if (preferredVoice) utterance.voice = preferredVoice;
    utterance.onend = () => {
      speechUtteranceRef.current = null;
      resolve();
    };
    utterance.onerror = event => {
      speechUtteranceRef.current = null;
      reject(new Error(event.error || 'Browser speech synthesis failed.'));
    };
    speechUtteranceRef.current = utterance;
    window.speechSynthesis.speak(utterance);
  });

  // Use browser-native speech as the primary TTS engine. Piper's native
  // eSpeak bridge can be blocked by Windows Smart App Control on some PCs.
  const speakQuestion = async text => {
    if (!text) return;
    setStageMessage('Preparing the next question with your device voice...');
    try {
      await speakWithBrowser(text);
      setStageMessage('Question ready. Record your answer when you are ready.');
    } catch (speechError) {
      console.error('[TTS] Browser speech synthesis failed:', speechError);
      throw new Error(`Device speech is unavailable: ${speechError.message}. Try the latest Chrome or Edge and check your system audio settings.`);
    }
  };

  // Chromium's Web Speech API avoids the blocked CTranslate2 native extension.
  // In Chrome/Edge this recognition service may process audio online.
  const startRecording = async () => {
    if (busy || recording) return;
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setError('Speech recognition is not supported in this browser. Please use the latest Google Chrome or Microsoft Edge.');
      return;
    }

    setError('');
    recognitionTranscriptRef.current = '';
    recognitionErrorRef.current = '';
    const recognition = new SpeechRecognition();
    recognition.lang = 'en-US';
    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onresult = event => {
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        if (event.results[i].isFinal) {
          recognitionTranscriptRef.current += ` ${event.results[i][0].transcript}`;
        }
      }
    };

    recognition.onerror = event => {
      recognitionErrorRef.current = event.error || 'Speech recognition failed.';
      if (event.error === 'not-allowed' || event.error === 'service-not-allowed') {
        recognitionErrorRef.current = 'Microphone or speech recognition permission was denied. Allow microphone access and try again.';
      } else if (event.error === 'network') {
        recognitionErrorRef.current = 'Browser speech recognition needs an internet connection. Check your connection and try again.';
      } else if (event.error === 'no-speech') {
        recognitionErrorRef.current = 'No speech was detected. Please try recording again.';
      }
    };

    recognition.onend = async () => {
      if (recognitionRef.current !== recognition) return;
      recognitionRef.current = null;
      setRecording(false);
      setListening(false);
      const transcript = recognitionTranscriptRef.current.trim();
      if (recognitionErrorRef.current) {
        setError(recognitionErrorRef.current);
        setStageMessage('Speech recognition stopped');
        return;
      }
      if (!transcript) {
        setError('No speech was detected. Please try recording again.');
        return;
      }

      setBusy(true);
      setStageMessage('Submitting your recognized answer...');
      setAnswer(transcript);
      try {
        await submitAnswer(transcript);
      } catch (err) {
        setError(err.message);
      } finally {
        setBusy(false);
      }
    };

    recognitionRef.current = recognition;
    try {
      recognition.start();
      setRecording(true);
      setListening(true);
      setStageMessage('Listening. Speak your answer, then select Stop to submit it.');
    } catch (err) {
      recognitionRef.current = null;
      setRecording(false);
      setListening(false);
      setError(err.message || 'Could not start browser speech recognition.');
    }
  };
  const stopRecording = () => {
    if (recognitionRef.current) recognitionRef.current.stop();
  };

  const beginInterview = async () => {
    if (!profile) return;
    setStageMessage('Preparing your first interview question with the local Ollama...');
    setBusy(true); setError('');
    try {
      const result = await api('/api/v1/interviews/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ candidate_profile: profile }),
      });
      sessionRef.current = result.session_id;
      questionRef.current = result.current_question;
      setSession(result.session_id);
      setQuestion(result.current_question);
      setProgress(result.progress);
      setEvaluation(null);
      setAnswer('');
      setPhase('interview');
      await speakQuestion(result.current_question?.question);
      setListening(false);
    } catch (err) {
      console.error('[INTERVIEW] Start failed:', err);
      stopLiveSession();
      setError(err.message);
      setStageMessage('Interview setup failed');
    } finally { setBusy(false); }
  };

  async function submitAnswer(spokenAnswer) {
    const finalAnswer = (spokenAnswer || '').trim();
    const activeSession = sessionRef.current;
    if (!finalAnswer || !activeSession || submittingRef.current) return;
    submittingRef.current = true;
    setBusy(true); setListening(false); setError('');
    console.info('[INTERVIEW] Submitting browser transcript', {
      question: questionRef.current?.id,
      characters: finalAnswer.length,
    });
    try {
      const result = await api('/api/v1/interviews/' + activeSession + '/answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ answer: finalAnswer }),
        timeoutMs: 1800000,
      });
      setProgress(result.progress || progress);
      setAnswer('');
      setEvaluation(null);
      if (result.status === 'completed') {
        setSummary(result.interview_summary);
        questionRef.current = null;
        setQuestion(null);
        setPhase('done');
        stopLiveSession();
      } else {
        questionRef.current = result.current_question;
        setQuestion(result.current_question);
        await speakQuestion(result.current_question?.question);
      }
    } catch (err) {
      console.error('[INTERVIEW] Answer submission failed:', err);
      setError(err.message);
    } finally {
      submittingRef.current = false;
      setBusy(false);
    }
  }

  const restart = () => {
    stopLiveSession();
    sessionRef.current = null;
    questionRef.current = null;
    setPhase('setup'); setFile(null); setProfile(null); setStrategy(null);
    setSession(null); setQuestion(null); setEvaluation(null); setSummary(null);
    setProgress({ current: 0, total: 18 }); setAnswer(''); setError('');
    setMuted(false);
  };

  const candidateName = profile?.name || profile?.candidate_name || 'Candidate';
  const percent = progress.total ? Math.round((progress.current / progress.total) * 100) : 0;

  return (
    <main className="app-shell">
      <div className="ambient ambient-one" /><div className="ambient ambient-two" />
      <header className="topbar">
        <a className="brand" href="#" onClick={e => e.preventDefault()}>
          <span className="brand-mark"><AudioLines size={21} /></span>
          <span>vox<span className="brand-accent">hire</span></span>
        </a>
        <div className="topbar-right">
          <span className="secure-pill"><ShieldCheck size={14} /> AI interview session</span>
          <span className="avatar-small">VH</span>
        </div>
      </header>

      {phase === 'setup' && <section className="welcome-layout">
        <div className="welcome-copy">
          <div className="eyebrow"><span className="eyebrow-dot" /> YOUR NEXT CAREER MOVE STARTS HERE</div>
          <h1>Meet your next<br /><span className="gradient-text">AI interviewer.</span></h1>
          <p className="hero-subtitle">A focused, voice-first interview built around your experience. No awkward avatars. Just you, your camera, and a thoughtful conversation.</p>
          <div className="feature-row">
            <div><span className="feature-icon"><BrainCircuit size={17} /></span><span><b>Resume-aware</b><small>Questions tailored to you</small></span></div>
            <div><span className="feature-icon"><Waves size={17} /></span><span><b>Voice-first</b><small>Speak naturally, answer freely</small></span></div>
            <div><span className="feature-icon"><ShieldCheck size={17} /></span><span><b>Private</b><small>Your interview stays yours</small></span></div>
          </div>
        </div>
        <div className="glass-card upload-card">
          <div className="card-kicker"><Sparkles size={15} /> LET'S GET YOU READY</div>
          <h2>Start with your resume</h2>
          <p className="muted">Upload a PDF and we'll shape the interview around your skills, projects, and experience.</p>
          <label className={`dropzone ${file ? 'has-file' : ''}`}>
            <input type="file" accept="application/pdf,.pdf" onChange={e => { setFile(e.target.files?.[0] || null); setError(''); }} />
            <span className="upload-icon">{file ? <FileText size={25} /> : <UploadCloud size={25} />}</span>
            <b>{file ? file.name : 'Drop your resume here'}</b>
            <small>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB · PDF selected` : 'or click to browse · PDF up to 10 MB'}</small>
            {file && <span className="file-ready"><Check size={13} /> Ready to upload</span>}
          </label>
          <button className="primary-btn full-btn" disabled={!file || busy} onClick={analyzeResume}>
            {busy ? <><LoaderCircle className="spin" size={17} /> Analyzing resume...</> : <>Analyze my resume <ArrowRight size={17} /></>}
          </button>
          {error && <p className="error-text"><CircleHelp size={15} /> {error}</p>}
          <div className="card-foot"><ShieldCheck size={14} /> Your resume is used to personalize this session.</div>
        </div>
      </section>}

      {phase === 'ready' && <section className="ready-layout">
        <div className="ready-icon"><BadgeCheck size={28} /></div>
        <div className="eyebrow">PROFILE READY</div>
        <h1>You're all set, <span className="gradient-text">{candidateName.split(' ')[0]}.</span></h1>
        <p className="muted ready-description">We've reviewed your resume. Here's the plan for your interview.</p>
        <div className="glass-card profile-card">
          <div className="profile-top"><div><span className="section-label">CANDIDATE PROFILE</span><h3>{candidateName}</h3></div><span className="status-chip"><Check size={13} /> Analyzed</span></div>
          <div className="skill-list">{(profile?.skills || profile?.technical_skills || []).slice(0, 8).map((skill, i) => <span key={i} className="skill-chip">{typeof skill === 'string' ? skill : skill.name || skill.skill}</span>)}</div>
          <div className="interview-plan">
            <div><span className="plan-number">03</span><span><b>HR questions</b><small>Background, journey & goals</small></span></div>
            <div><span className="plan-number">15</span><span><b>Technical questions</b><small>Adapted to your answers and projects</small></span></div>
            <div><span className="plan-number"><Clock3 size={21} /></span><span><b>Local voice interview</b><small>Ollama and browser speech recognition</small></span></div>
          </div>
        </div>
        <button className="primary-btn start-btn" onClick={beginInterview} disabled={busy}>{busy ? <><LoaderCircle className="spin" size={17} /> Preparing your interview...</> : <>Enter interview room <ArrowRight size={17} /></>}</button>
        {busy && <p className="muted stage-message">{stageMessage} Your next question will adapt to your answers.</p>}
        <button className="text-btn" onClick={restart}><X size={14} /> Choose another resume</button>
        {error && <p className="error-text">{error}</p>}
      </section>}

      {phase === 'interview' && <section className="interview-layout">
        <div className="interview-heading">
          <div><div className="eyebrow"><span className="live-dot" /> LIVE INTERVIEW SESSION</div><h2>You're in the room.</h2></div>
          <div className="progress-wrap"><div className="progress-meta"><span>INTERVIEW PROGRESS</span><b>{progress.current} <i>/</i> {progress.total}</b></div><div className="progress-track"><span style={{ width: `${percent}%` }} /></div></div>
        </div>
        <div className="room-grid">
          <div className="glass-card video-card">
            <div className="video-top"><span><span className="live-dot" /> YOUR CAMERA</span><span className="video-label">CANDIDATE</span></div>
            <div className="video-stage">
              <video ref={videoRef} autoPlay muted playsInline className={cameraOn ? 'visible' : ''} />
              {!cameraOn && <div className="camera-placeholder"><div className="camera-placeholder-icon"><Camera size={30} /></div><b>Your camera is off</b><small>Turn it on when you're ready</small><button className="outline-btn" onClick={enableCamera}><Camera size={15} /> Enable camera</button></div>}
              <div className="video-name">{candidateName}</div>
            </div>
            {cameraError && <p className="error-text">{cameraError}</p>}
            <div className="media-controls">
              <button className={cameraOn ? 'control-btn active' : 'control-btn'} onClick={cameraOn ? stopCamera : enableCamera} aria-label="Toggle camera">{cameraOn ? <Camera size={17} /> : <CameraOff size={17} />}</button>
              <span className="control-caption">Camera preview is optional and stays in your browser.</span>
            </div>
          </div>
          <div className="right-column">
            <div className="glass-card interviewer-card">
              <div className="audio-orb-wrap"><div className="orb-ring ring-a" /><div className="orb-ring ring-b" /><div className="audio-orb"><AudioLines size={32} /></div><span className="orb-status"><span className="live-dot" /> {busy ? 'PROCESSING ANSWER' : listening ? 'MICROPHONE LIVE' : 'INTERVIEWER'}</span></div>
              <h3>Your interviewer</h3><p className="muted">Local Ollama · Browser voice input/output</p>
              <div className="sound-bars">{Array.from({ length: 25 }, (_, i) => <i key={i} style={{ '--i': i }} />)}</div>
              <div className="voice-actions"><button className="voice-action" onClick={() => { const next = !muted; setMuted(next); if (audioRef.current) audioRef.current.muted = next; if (speechUtteranceRef.current) speechUtteranceRef.current.volume = next ? 0 : 1; }}><span>{muted ? <VolumeX size={16} /> : <Volume2 size={16} />}</span>{muted ? 'Unmute voice' : 'Mute interviewer'}</button><span className="voice-separator" /><span className="voice-action static"><Mic size={16} /> Voice answers only</span></div>
            </div>
            <div className="glass-card question-card">
              <div className="question-top"><span className="section-label">CURRENT QUESTION</span><span className="question-category">{question?.category || 'INTERVIEW'}</span></div>
              <h3>{question?.question}</h3>
              <p className="question-hint"><AudioLines size={14} /> {busy ? 'Please wait while I prepare the next question.' : listening ? 'Record your answer when you are ready, then stop to submit it.' : 'Speech is recognized by your browser. Chrome/Edge may use an online recognition service.'}</p>
              <div className="voice-answer-status">
                <span className={listening ? 'record-dot active' : 'voice-ready-dot'} />
                <span>{busy ? 'Processing your answer…' : recording ? 'Recording your answer' : 'Ready to record'}</span>
              </div>
              <button className="outline-btn" onClick={recording ? stopRecording : startRecording} disabled={busy || (phase !== 'interview')}>
                {recording ? <><MicOff size={15} /> Stop recording & submit</> : <><Mic size={15} /> Record answer</>}
              </button>
              {error && <p className="error-text">{error}</p>}
            </div>
          </div>
        </div>
        {error && <p className="error-text room-error">{error}</p>}
        <div className="room-footer"><span><ShieldCheck size={14} /> Browser voice input · Device voice output</span><span>Speak your answer, then stop to submit the recognized text. Camera preview is optional.</span></div>
      </section>}

      {phase === 'done' && <section className="ready-layout done-layout">
        <div className="ready-icon"><BadgeCheck size={30} /></div><div className="eyebrow">INTERVIEW COMPLETE</div>
        <h1>Well done, <span className="gradient-text">{candidateName.split(' ')[0]}.</span></h1>
        <p className="muted ready-description">You've completed your AI interview. Here's a snapshot of your session.</p>
        <div className="glass-card result-card"><span className="section-label">SESSION COMPLETE</span><h2 style={{fontFamily:'Manrope', margin:'16px 0 8px'}}>Thank you for speaking with us.</h2><p className="muted">Your responses have been evaluated for this interview session.</p></div>
        <button className="primary-btn start-btn" onClick={restart}>Back to home <ArrowRight size={17} /></button>
      </section>}

      <footer className="site-footer"><span>© 2026 VoxHire</span><span>Thoughtful interviews. Better opportunities.</span><span className="footer-status"><span className="live-dot" /> SYSTEM OPERATIONAL</span></footer>
    </main>
  );
}

export default App;
