# English Interpreter App

A local bilingual interpreter practice app.

The app supports turn-by-turn interpreting:

1. Speak one English sentence and pause.
2. The app translates it into Chinese and reads it aloud.
3. Speak one Chinese sentence and pause.
4. The app translates it into English and reads it aloud.

## Features

- Conversation mode for English speaking practice.
- Turn-by-turn EN <-> ZH interpreter mode.
- Browser speech recognition by default.
- Optional backend speech-to-text through an ASR provider.
- Browser TTS playback with selectable Chinese and English voices.
- Configurable text and ASR models through environment variables.

## Privacy

Do not commit secrets to GitHub.

Never commit:

- `.env`
- `node_modules/`
- Real API keys, tokens, passwords, account IDs, or private local paths.
- Generated logs or temporary files.

This repo includes `.env.example` only as a template. Put real credentials in your local `.env` file.

## Install

```bash
npm install
```

## Configure

Copy the example environment file:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` with your own provider settings:

```env
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://your-provider.example/v1
OPENAI_MODEL=your-text-model

# Optional: comma-separated translation models shown in the UI.
# OPENAI_MODELS=your-text-model,another-text-model

# Optional: dedicated ASR provider for backend speech recognition.
# ASR_API_KEY=your_asr_api_key_here
# ASR_BASE_URL=https://your-asr-provider.example/v1
# ASR_MODEL=your-transcription-model
# ASR_MODELS=your-transcription-model,another-transcription-model

PORT=3000
```

If backend ASR is not configured, the app can still use browser speech recognition.

## Run

```bash
npm start
```

Open:

```text
http://localhost:3000
```

Windows users can also run:

```powershell
.\run-app.ps1
```

or:

```cmd
run-app.cmd
```

## Usage

- `Conversation`: English conversation practice with AI voice replies.
- `Turn-by-turn EN <-> ZH`: speak one English sentence, pause for Chinese interpretation, then speak one Chinese sentence, pause for English interpretation.
- `Recognition`: choose browser STT or backend ASR.
- `Translate model`: choose a configured text model.
- `Ear AI model`: choose a configured backend ASR model.
- `Chinese voice` / `English voice`: choose a browser or system TTS voice.

## Before Pushing To GitHub

Run:

```bash
git status
git ls-files
```

Confirm that `.env`, `node_modules/`, logs, and machine-specific files are not listed.
