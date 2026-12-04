# VoxHire Frontend

A React + Vite voice-first AI interview interface with a dark glassmorphism design.

## Requirements

- Node.js 18+
- The FastAPI backend running locally
- Ollama running with the model configured by the backend

## Setup (Windows PowerShell)

```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally http://localhost:5173).

Set `VITE_API_BASE_URL` in `.env` if your FastAPI server uses a different address.

## Interview flow

1. Upload a selectable-text PDF resume.
2. The frontend calls `POST /api/v1/candidates/analyze`.
3. Review the generated candidate profile and start the interview.
4. The browser requests camera access and displays a local candidate preview.
5. The interviewer reads questions using browser text-to-speech.
6. Candidate answers can be dictated with browser speech recognition or typed manually.
7. Answers are sent to the existing FastAPI interview session endpoint and the returned score/feedback is shown.

## Browser capabilities

Camera preview uses `getUserMedia`. Question audio uses the Web Speech API's speech synthesis. Dictation uses the browser Speech Recognition API (best supported in Chromium-based browsers). If dictation is unavailable, the text answer field remains available.

The current backend interview session is in-memory. Restarting the backend will invalidate active sessions. This UI is a voice-only interviewer experience; it does not stream candidate video to the backend or provide a remote human/AI video feed.
