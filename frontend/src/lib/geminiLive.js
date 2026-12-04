const LIVE_WS = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1alpha.GenerativeService.BidiGenerateContentConstrained';

function toBase64(bytes) {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  return btoa(binary);
}

function downsampleTo16k(samples, inputRate) {
  if (inputRate === 16000) return samples;
  const ratio = inputRate / 16000;
  const output = new Float32Array(Math.floor(samples.length / ratio));
  for (let i = 0; i < output.length; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(Math.floor((i + 1) * ratio), samples.length);
    let sum = 0;
    for (let j = start; j < end; j += 1) sum += samples[j];
    output[i] = sum / Math.max(1, end - start);
  }
  return output;
}

function floatToPcm16(samples) {
  const pcm = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i += 1) {
    const value = Math.max(-1, Math.min(1, samples[i]));
    pcm[i] = value < 0 ? value * 0x8000 : value * 0x7fff;
  }
  return new Uint8Array(pcm.buffer);
}

export function connectGeminiLive({ token, model, mediaStream, videoElement, onStatus, onTranscript, onTurnComplete, onError }) {
  return new Promise((resolve, reject) => {
    let socket = null;
    let inputContext = null;
    let outputContext = null;
    let processor = null;
    let source = null;
    let silentGain = null;
    let videoTimer = null;
    let outputCursor = 0;
    let closed = false;
    let resolved = false;
    let mediaPumpsStarted = false;
    let outputMuted = false;
    let currentTranscript = '';
    let sessionHandle = null;
    let reconnectRequested = false;
    let reconnectAttempts = 0;
    const activeAudioSources = new Set();

    const send = payload => {
      if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(payload));
    };

    const cleanup = () => {
      if (closed) return;
      closed = true;
      window.clearInterval(videoTimer);
      try { processor?.disconnect(); source?.disconnect(); silentGain?.disconnect(); } catch { /* already disconnected */ }
      activeAudioSources.forEach(node => { try { node.stop(); } catch { /* already stopped */ } });
      activeAudioSources.clear();
      inputContext?.close().catch(() => {});
      outputContext?.close().catch(() => {});
      if (socket && socket.readyState < WebSocket.CLOSING) socket.close(1000, 'Interview ended');
    };

    const sendText = text => send({ realtimeInput: { text } });

    const startMediaPumps = async () => {
      inputContext = new AudioContext();
      outputContext = new AudioContext();
      await Promise.all([inputContext.resume(), outputContext.resume()]);
      source = inputContext.createMediaStreamSource(mediaStream);
      processor = inputContext.createScriptProcessor(4096, 1, 1);
      silentGain = inputContext.createGain();
      silentGain.gain.value = 0;
      processor.onaudioprocess = event => {
        if (socket?.readyState !== WebSocket.OPEN) return;
        const samples = downsampleTo16k(event.inputBuffer.getChannelData(0), inputContext.sampleRate);
        send({
          realtimeInput: {
            audio: {
              data: toBase64(floatToPcm16(samples)),
              mimeType: 'audio/pcm;rate=16000',
            },
          },
        });
      };
      source.connect(processor);
      processor.connect(silentGain);
      silentGain.connect(inputContext.destination);

      const canvas = document.createElement('canvas');
      canvas.width = 640;
      canvas.height = 480;
      const context = canvas.getContext('2d');
      videoTimer = window.setInterval(() => {
        if (socket?.readyState !== WebSocket.OPEN || !videoElement || videoElement.readyState < 2) return;
        if (!mediaStream.getVideoTracks().some(track => track.readyState === 'live' && track.enabled)) return;
        context.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
        const encoded = canvas.toDataURL('image/jpeg', 0.62).split(',')[1];
        send({ realtimeInput: { video: { data: encoded, mimeType: 'image/jpeg' } } });
      }, 1000);
      mediaPumpsStarted = true;
    };

    const playPcm = async base64 => {
      if (outputMuted || !outputContext || !base64) return;
      const binary = atob(base64);
      const pcm = new Int16Array(binary.length / 2);
      for (let i = 0; i < pcm.length; i += 1) {
        const offset = i * 2;
        pcm[i] = (binary.charCodeAt(offset) & 0xff) | (binary.charCodeAt(offset + 1) << 8);
      }
      const buffer = outputContext.createBuffer(1, pcm.length, 24000);
      const channel = buffer.getChannelData(0);
      for (let i = 0; i < pcm.length; i += 1) channel[i] = pcm[i] / 32768;
      const node = outputContext.createBufferSource();
      node.buffer = buffer;
      node.connect(outputContext.destination);
      const startAt = Math.max(outputContext.currentTime + 0.02, outputCursor);
      outputCursor = startAt + buffer.duration;
      activeAudioSources.add(node);
      node.onended = () => activeAudioSources.delete(node);
      node.start(startAt);
    };

    const connectSocket = resumeHandle => {
      if (closed) return;
      const ws = new WebSocket(LIVE_WS + '?access_token=' + encodeURIComponent(token));
      socket = ws;
      ws.onopen = () => {
        onStatus?.(resumeHandle ? 'Restoring Gemini Live connection…' : 'Connecting to Gemini Live…');
        const setup = {
          model: 'models/' + model,
          generationConfig: {
            responseModalities: ['AUDIO'],
            speechConfig: { voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Puck' } } },
          },
          inputAudioTranscription: {},
          outputAudioTranscription: {},
          contextWindowCompression: { slidingWindow: {} },
          sessionResumption: resumeHandle ? { handle: resumeHandle } : {},
          systemInstruction: {
            parts: [{
              text: [
                'You are VoxHire, a professional and friendly human-style interviewer.',
                'The application controls the interview question sequence. Follow the exact question text sent by the application.',
                'When the application sends a message beginning with ASK_QUESTION, speak the supplied question naturally and exactly once, then stop and wait.',
                'When the candidate answers, give only a short neutral acknowledgement such as Thank you or I understand. Do not evaluate, score, critique, coach, or ask follow-up questions.',
                'Never invent, skip, reorder, or add interview questions. Never answer your own questions.',
                'Use clear, natural English with a calm professional tone. Keep acknowledgements brief.',
                'Candidate camera frames are visual context only. Do not infer protected traits or make hiring decisions from appearance.',
              ].join(' '),
            }],
          },
        };
        ws.send(JSON.stringify({ setup }));
      };

      ws.onmessage = async event => {
        try {
          const raw = typeof event.data === 'string' ? event.data : await event.data.text();
          const message = JSON.parse(raw);
          if (message.setupComplete) {
            if (!mediaPumpsStarted) await startMediaPumps();
            reconnectAttempts = 0;
            onStatus?.(resumeHandle ? 'Gemini Live connection restored' : 'Connected · microphone and camera streaming');
            if (!resolved) {
              resolved = true;
              resolve({
                sendText,
                close: cleanup,
                muteOutput: muted => {
                  outputMuted = muted;
                  if (muted) {
                    activeAudioSources.forEach(node => { try { node.stop(); } catch { /* no-op */ } });
                    activeAudioSources.clear();
                    outputCursor = outputContext?.currentTime || 0;
                  }
                },
              });
            }
            return;
          }
          if (message.sessionResumptionUpdate?.resumable && message.sessionResumptionUpdate?.newHandle) {
            sessionHandle = message.sessionResumptionUpdate.newHandle;
          }
          if (message.goAway) {
            reconnectRequested = true;
            onStatus?.('Refreshing secure live connection…');
          }
          if (message.serverContent) {
            const content = message.serverContent;
            if (content.inputTranscription?.text) {
              currentTranscript = (currentTranscript + ' ' + content.inputTranscription.text).trim();
              onTranscript?.(currentTranscript);
            }
            if (content.modelTurn?.parts) {
              for (const part of content.modelTurn.parts) {
                if (part.inlineData?.mimeType?.startsWith('audio/pcm')) await playPcm(part.inlineData.data);
              }
            }
            if (content.interrupted) {
              activeAudioSources.forEach(node => { try { node.stop(); } catch { /* no-op */ } });
              activeAudioSources.clear();
              outputCursor = outputContext?.currentTime || 0;
            }
            if (content.turnComplete) {
              const completedTranscript = currentTranscript.trim();
              currentTranscript = '';
              onTurnComplete?.(completedTranscript);
            }
          }
          if (message.error) {
            const detail = message.error.message || JSON.stringify(message.error);
            console.error('[Gemini Live] Server rejected the session setup:', message.error);
            if (!resolved) reject(new Error('Gemini Live setup rejected: ' + detail));
            onError?.(detail);
          }
        } catch (error) {
          onError?.(error.message || 'Could not process a Gemini Live message.');
        }
      };

      ws.onerror = () => {
        const message = 'Gemini Live WebSocket connection failed. Check your API key, model access, and network.';
        if (!resolved) reject(new Error(message));
        else onError?.(message);
      };

      ws.onclose = event => {
        console.error('[Gemini Live] WebSocket closed', {
          code: event.code,
          reason: event.reason,
          wasClean: event.wasClean,
          model,
          readyState: ws.readyState,
        });
        if (closed || socket !== ws) return;
        if ((reconnectRequested || event.code !== 1000) && sessionHandle && reconnectAttempts < 2) {
          reconnectRequested = false;
          reconnectAttempts += 1;
          connectSocket(sessionHandle);
          return;
        }
        if (!resolved) reject(new Error(
          'Gemini Live disconnected before the session was ready (code ' +
          event.code + (event.reason ? ', reason: ' + event.reason : '') + ').'
        ));
        else if (event.code !== 1000 || reconnectRequested) onError?.('Gemini Live disconnected and could not restore the session. Please restart the interview.');
      };
    };

    connectSocket(null);
  });
}
