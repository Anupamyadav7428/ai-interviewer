const LIVE_WS = 'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContentConstrained';

function toBase64(bytes) {
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

function downsampleTo16k(floatSamples, inputRate) {
  if (inputRate === 16000) return floatSamples;
  const ratio = inputRate / 16000;
  const outputLength = Math.floor(floatSamples.length / ratio);
  const output = new Float32Array(outputLength);
  for (let i = 0; i < outputLength; i += 1) {
    const start = Math.floor(i * ratio);
    const end = Math.min(Math.floor((i + 1) * ratio), floatSamples.length);
    let total = 0;
    for (let j = start; j < end; j += 1) total += floatSamples[j];
    output[i] = total / Math.max(1, end - start);
  }
  return output;
}

function floatToPcm16(samples) {
  const pcm = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
  }
  return new Uint8Array(pcm.buffer);
}

export function connectGeminiLive({ token, model, mediaStream, videoElement, onStatus, onTranscript, onTurnComplete, onError }) {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(`${LIVE_WS}?access_token=${encodeURIComponent(token)}`);
    let inputContext;
    let outputContext;
    let processor;
    let source;
    let silentGain;
    let videoTimer;
    let outputCursor = 0;
    let closed = false;
    let currentTranscript = '';
    const activeAudioSources = new Set();

    const cleanup = () => {
      if (closed) return;
      closed = true;
      window.clearInterval(videoTimer);
      try { processor?.disconnect(); source?.disconnect(); silentGain?.disconnect(); } catch { /* already disconnected */ }
      activeAudioSources.forEach(node => { try { node.stop(); } catch { /* already stopped */ } });
      activeAudioSources.clear();
      inputContext?.close().catch(() => {});
      outputContext?.close().catch(() => {});
      socket.close();
    };

    const send = payload => {
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(payload));
    };

    const sendText = text => send({ realtimeInput: { text } });

    const startMediaPumps = async () => {
      inputContext = new AudioContext({ sampleRate: 16000 });
      outputContext = new AudioContext({ sampleRate: 24000 });
      await Promise.all([inputContext.resume(), outputContext.resume()]);
      source = inputContext.createMediaStreamSource(mediaStream);
      processor = inputContext.createScriptProcessor(4096, 1, 1);
      silentGain = inputContext.createGain();
      silentGain.gain.value = 0;
      processor.onaudioprocess = event => {
        if (socket.readyState !== WebSocket.OPEN) return;
        const samples = downsampleTo16k(event.inputBuffer.getChannelData(0), inputContext.sampleRate);
        const pcmBytes = floatToPcm16(samples);
        send({
          realtimeInput: {
            audio: {
              data: toBase64(pcmBytes),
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
        if (socket.readyState !== WebSocket.OPEN || !videoElement || videoElement.readyState < 2) return;
        context.drawImage(videoElement, 0, 0, canvas.width, canvas.height);
        const encoded = canvas.toDataURL('image/jpeg', 0.62).split(',')[1];
        send({ realtimeInput: { video: { data: encoded, mimeType: 'image/jpeg' } } });
      }, 1000);
    };

    const playPcm = async base64 => {
      if (!outputContext || !base64) return;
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

    socket.onopen = () => {
      onStatus?.('Connecting to Gemini Live…');
      send({
        setup: {
          model: `models/${model}`,
          generationConfig: {
            responseModalities: ['AUDIO'],
            speechConfig: {
              voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Puck' } },
            },
          },
          inputAudioTranscription: {},
          outputAudioTranscription: {},
          systemInstruction: {
            parts: [{
              text: [
                'You are VoxHire, a professional and friendly human-style interviewer.',
                'The application controls the interview question sequence. You must follow the exact question text sent by the application.',
                'When the application sends a message beginning with ASK_QUESTION, speak the supplied question naturally and exactly once, then stop and wait.',
                'When the candidate answers, give only a short neutral acknowledgement such as Thank you or I understand. Do not evaluate, score, critique, coach, or ask follow-up questions.',
                'Never invent, skip, reorder, or add interview questions. Never answer your own questions.',
                'Use clear, natural English with a calm professional tone. Keep acknowledgements brief.',
                'The candidate camera frames are visual context only. Do not infer protected traits or make hiring decisions from appearance.',
              ].join(' '),
            }],
          },
        },
      });
    };

    socket.onmessage = async event => {
      try {
        const messageText = typeof event.data === 'string' ? event.data : await event.data.text();
        const message = JSON.parse(messageText);
        if (message.setupComplete) {
          await startMediaPumps();
          onStatus?.('Connected · microphone and camera streaming');
          resolve({
            sendText,
            close: cleanup,
            muteOutput: muted => {
              if (muted) {
                activeAudioSources.forEach(node => { try { node.stop(); } catch { /* no-op */ } });
                activeAudioSources.clear();
                outputCursor = outputContext?.currentTime || 0;
              }
            },
          });
          return;
        }
        if (message.serverContent) {
          const serverContent = message.serverContent;
          if (serverContent.inputTranscription?.text) {
            currentTranscript = `${currentTranscript} ${serverContent.inputTranscription.text}`.trim();
            onTranscript?.(currentTranscript);
          }
          if (serverContent.modelTurn?.parts) {
            for (const part of serverContent.modelTurn.parts) {
              if (part.inlineData?.mimeType?.startsWith('audio/pcm')) await playPcm(part.inlineData.data);
            }
          }
          if (serverContent.interrupted) {
            activeAudioSources.forEach(node => { try { node.stop(); } catch { /* no-op */ } });
            activeAudioSources.clear();
            outputCursor = outputContext?.currentTime || 0;
          }
          if (serverContent.turnComplete) {
            const completedTranscript = currentTranscript.trim();
            currentTranscript = '';
            onTurnComplete?.(completedTranscript);
          }
        }
        if (message.error) {
          const detail = message.error.message || 'Gemini Live returned an error.';
          onError?.(detail);
          if (socket.readyState === WebSocket.CONNECTING) reject(new Error(detail));
        }
      } catch (error) {
        onError?.(error.message || 'Could not process a Gemini Live message.');
      }
    };

    socket.onerror = () => {
      const error = new Error('Gemini Live WebSocket connection failed. Check your API key, model access, and network.');
      onError?.(error.message);
      if (socket.readyState === WebSocket.CONNECTING) reject(error);
    };
    socket.onclose = event => {
      if (!closed && event.code !== 1000) onError?.(`Gemini Live disconnected (code ${event.code}). Please restart the interview.`);
      if (!closed) cleanup();
    };
  });
}
