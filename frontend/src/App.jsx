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
  console.info(`[FRONTEND API] -> ${path}`);
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 180000);
  let response;
  try {
    response = await fetch(`${API_BASE}${path}`, { ...options, signal: options.signal || controller.signal });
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
  const [muted, setMuted] = useState(false);
  const [cameraError, setCameraError] = useState('');
  const [voiceSupported, setVoiceSupported] = useState(true);
  const [stageMessage, setStageMessage] = useState('Ready to prepare your interview');
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const recognitionRef = useRef(null);
  const spokenQuestionRef = useRef('');
  const transcriptRef = useRef('');
  const submittingRef = useRef(false);

  const stopListening = useCallback(() => {
    try { recognitionRef.current?.stop(); } catch { /* already stopped */ }
    setListening(false);
  }, []);

  const stopCamera = useCallback(() => {
    streamRef.current?.getTracks().forEach(track => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraOn(false);
  }, []);

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach(track => track.stop());
    try { recognitionRef.current?.stop(); } catch { /* no-op */ }
    window.speechSynthesis?.cancel();
  }, []);

  const enableCamera = async () => {
    setCameraError('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      streamRef.current = stream;
      if (videoRef.current) videoRef.current.srcObject = stream;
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

  const beginInterview = async () => {
    if (!profile) return;
    console.info('[INTERVIEW] Stage 1/3: requesting question generation');
    setStageMessage('Generating 3 HR and 15 technical questions...');
    setBusy(true); setError('');
    try {
      const result = await api('/api/v1/interviews/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ candidate_profile: profile })
      });
      console.info('[INTERVIEW] Stage 2/3: session created', result.session_id);
      setStageMessage('Interview session created. Preparing camera and voice...');
      setSession(result.session_id);
      setQuestion(result.current_question);
      setProgress(result.progress);
      setEvaluation(null);
      setAnswer('');
      setPhase('interview');
      await enableCamera();
      console.info('[INTERVIEW] Stage 3/3: interview room ready');
      setStageMessage('Interview room ready');
    } catch (err) {
      console.error('[INTERVIEW] Start failed:', err);
      setError(err.message);
      setStageMessage('Interview setup failed');
    } finally { setBusy(false); }
  };

  function startVoiceAnswer() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setVoiceSupported(false);
      setError('Voice recognition is not supported in this browser. Please use the latest Chrome or Edge.');
      return;
    }
    if (busy || submittingRef.current) return;
    transcriptRef.current = '';
    setAnswer('');
    const recognition = new SpeechRecognition();
    recognition.lang = 'en-IN';
    recognition.continuous = false;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    recognition.onstart = () => { console.info('[VOICE] Candidate microphone active'); setListening(true); };
    recognition.onresult = event => {
      const spoken = Array.from(event.results).map(result => result[0]?.transcript || '').join(' ').trim();
      transcriptRef.current = spoken;
      setAnswer(spoken);
      console.info('[VOICE] Candidate response captured', { characters: spoken.length });
    };
    recognition.onerror = event => {
      console.error('[VOICE] Recognition error:', event.error);
      setListening(false);
      if (event.error !== 'no-speech' && event.error !== 'aborted') setError('We could not hear you clearly. Please check microphone permission and try again.');
    };
    recognition.onend = () => {
      setListening(false);
      const spoken = transcriptRef.current.trim();
      if (spoken && !submittingRef.current) submitAnswer(spoken);
      else if (!spoken) console.info('[VOICE] No answer detected; waiting for the next attempt');
    };
    recognitionRef.current = recognition;
    try { recognition.start(); }
    catch (err) { console.error('[VOICE] Could not start recognition:', err); setListening(false); setError('Could not activate the microphone. Check browser permissions.'); }
  }

  useEffect(() => {
    if (phase !== 'interview' || !question) return;
    if (muted) {
      window.speechSynthesis?.cancel();
      spokenQuestionRef.current = '';
      return;
    }
    const key = question.id || question.question;
    if (spokenQuestionRef.current === key) return;
    spokenQuestionRef.current = key;
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
      const voices = window.speechSynthesis.getVoices();
      const preferredVoice = voices.find(voice => /Google|Microsoft.*(Natural|Online|Neural)/i.test(voice.name) && /en-IN|en-US|en-GB/i.test(voice.lang))
        || voices.find(voice => /en-IN/i.test(voice.lang))
        || voices.find(voice => /en-US|en-GB/i.test(voice.lang))
        || voices[0];
      console.info('[VOICE] Available browser voices:', voices.map(voice => ({ name: voice.name, lang: voice.lang, default: voice.default })));
      console.info('[VOICE] Speaking question:', { question: question.question, selectedVoice: preferredVoice?.name, language: preferredVoice?.lang });
      const utterance = new SpeechSynthesisUtterance(question.question);
      if (preferredVoice) utterance.voice = preferredVoice;
      utterance.lang = preferredVoice?.lang || 'en-IN';
      utterance.rate = 0.92;
      utterance.pitch = 0.98;
      utterance.volume = 1;
      utterance.onstart = () => console.info('[VOICE] Playback started');
      utterance.onend = () => {
        console.info('[VOICE] Playback finished; activating candidate microphone');
        window.setTimeout(() => startVoiceAnswer(), 350);
      };
      utterance.onerror = event => console.error('[VOICE] Playback error:', event.error);
      window.speechSynthesis.speak(utterance);
    } else {
      console.warn('[VOICE] Speech synthesis is unavailable in this browser');
    }
  }, [phase, question, muted]);

  async function submitAnswer(spokenAnswer = transcriptRef.current) {
    const finalAnswer = spokenAnswer.trim();
    if (!finalAnswer || !session || submittingRef.current) return;
    submittingRef.current = true;
    stopListening(); setBusy(true); setError('');
    console.info('[INTERVIEW] Submitting voice answer', { question: question?.id, characters: finalAnswer.length });
    try {
      const result = await api(`/api/v1/interviews/${session}/answer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ answer: finalAnswer })
      });
      setProgress(result.progress || progress);
      setAnswer('');
      transcriptRef.current = '';
      setEvaluation(null);
      if (result.status === 'completed') {
        setSummary(result.interview_summary);
        setQuestion(null);
        setPhase('done');
        stopCamera();
        const closing = new SpeechSynthesisUtterance('Thank you for your time today. That brings our interview to a close. We appreciate your interest, and wish you all the best.');
        closing.rate = 0.92;
        closing.pitch = 0.98;
        window.speechSynthesis?.speak(closing);
      } else {
        setQuestion(result.current_question);
      }
    } catch (err) {
      console.error('[INTERVIEW] Voice answer submission failed:', err);
      setError(err.message);
    } finally {
      submittingRef.current = false;
      setBusy(false);
    }
  }

  const restart = () => {
    stopCamera(); window.speechSynthesis?.cancel();
    setPhase('setup'); setFile(null); setProfile(null); setStrategy(null);
    setSession(null); setQuestion(null); setEvaluation(null); setSummary(null);
    setProgress({ current: 0, total: 18 }); setAnswer(''); setError('');
    spokenQuestionRef.current = '';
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
          <span className="secure-pill"><ShieldCheck size={14} /> Private session</span>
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
            <div><span className="plan-number">15</span><span><b>Technical questions</b><small>Based on your skills & projects</small></span></div>
            <div><span className="plan-number"><Clock3 size={21} /></span><span><b>Adaptive conversation</b><small>One question at a time, with follow-ups</small></span></div>
          </div>
        </div>
        <button className="primary-btn start-btn" onClick={beginInterview} disabled={busy}>{busy ? <><LoaderCircle className="spin" size={17} /> Preparing your interview...</> : <>Enter interview room <ArrowRight size={17} /></>}</button>
        {busy && <p className="muted stage-message">{stageMessage} Keep this page open; question generation can take a little time.</p>}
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
              <span className="control-caption">Your camera preview is visible only in this browser.</span>
            </div>
          </div>
          <div className="right-column">
            <div className="glass-card interviewer-card">
              <div className="audio-orb-wrap"><div className="orb-ring ring-a" /><div className="orb-ring ring-b" /><div className="audio-orb"><AudioLines size={32} /></div><span className="orb-status"><span className="live-dot" /> {listening ? 'CANDIDATE SPEAKING' : busy ? 'THINKING' : 'INTERVIEWER'}</span></div>
              <h3>Your interviewer</h3><p className="muted">Voice-only mode · Powered by AI</p>
              <div className="sound-bars">{Array.from({ length: 25 }, (_, i) => <i key={i} style={{ '--i': i }} />)}</div>
              <div className="voice-actions"><button className="voice-action" onClick={() => { setMuted(!muted); if (!muted) window.speechSynthesis?.cancel(); }}><span>{muted ? <VolumeX size={16} /> : <Volume2 size={16} />}</span>{muted ? 'Unmute voice' : 'Mute interviewer'}</button><span className="voice-separator" /><span className="voice-action static"><Mic size={16} /> Voice answers only</span></div>
            </div>
            <div className="glass-card question-card">
              <div className="question-top"><span className="section-label">CURRENT QUESTION</span><span className="question-category">{question?.category || 'INTERVIEW'}</span></div>
              <h3>{question?.question}</h3>
              <p className="question-hint"><AudioLines size={14} /> {busy ? 'Please wait while I prepare the next question.' : listening ? 'I’m listening. Take your time and speak naturally.' : 'Your microphone will activate automatically after the question.'}</p>
              <div className="voice-answer-status">
                <span className={listening ? 'record-dot active' : 'voice-ready-dot'} />
                <span>{busy ? 'Preparing your next question…' : listening ? 'Listening to your answer' : 'Waiting for the interviewer'}</span>
              </div>
              {error && <p className="error-text">{error}</p>}
              {!voiceSupported && <small className="muted">Please use a supported browser such as Chrome or Edge to complete this voice interview.</small>}
            </div>
          </div>
        </div>
        {error && <p className="error-text room-error">{error}</p>}
        <div className="room-footer"><span><ShieldCheck size={14} /> Session is private</span><span>Speak naturally. Your answer is submitted automatically.</span></div>
      </section>}

      {phase === 'done' && <section className="ready-layout done-layout">
        <div className="ready-icon"><BadgeCheck size={30} /></div><div className="eyebrow">INTERVIEW COMPLETE</div>
        <h1>Well done, <span className="gradient-text">{candidateName.split(' ')[0]}.</span></h1>
        <p className="muted ready-description">You've completed your AI interview. Here's a snapshot of your session.</p>
        <div className="glass-card result-card"><span className="section-label">YOUR INTERVIEW SNAPSHOT</span><div className="score-number">{summary?.average_score ?? '—'}<small>/10</small></div><p className="muted">Average answer score</p><div className="result-stats"><div><b>{summary?.main_questions ?? 18}</b><small>Main questions</small></div><div><b>{summary?.answered_items ?? '—'}</b><small>Answers evaluated</small></div></div></div>
        <button className="primary-btn start-btn" onClick={restart}>Back to home <ArrowRight size={17} /></button>
      </section>}

      <footer className="site-footer"><span>© 2026 VoxHire</span><span>Thoughtful interviews. Better opportunities.</span><span className="footer-status"><span className="live-dot" /> SYSTEM OPERATIONAL</span></footer>
    </main>
  );
}

export default App;
