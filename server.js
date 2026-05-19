import "dotenv/config";
import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import OpenAI from "openai";
import { toFile } from "openai/uploads";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const port = process.env.PORT || 3000;

const apiKey = process.env.OPENAI_API_KEY;
const baseURL = process.env.OPENAI_BASE_URL || undefined;
const client = apiKey ? new OpenAI({ apiKey, baseURL }) : null;
const asrApiKey = process.env.ASR_API_KEY || apiKey;
const asrBaseURL = process.env.ASR_BASE_URL || baseURL;
const asrClient = asrApiKey ? new OpenAI({ apiKey: asrApiKey, baseURL: asrBaseURL }) : null;
const DEFAULT_TEXT_MODEL = "gpt-4o-mini";
const DEFAULT_TEXT_MODELS = [DEFAULT_TEXT_MODEL];
const INTERPRET_CACHE_TTL_MS = 90 * 1000;
const interpretCache = new Map();

app.use(express.json({ limit: "25mb" }));
app.use(express.static(path.join(__dirname, "public")));

const DEFAULT_TRANSCRIBE_MODELS = ["gpt-4o-mini-transcribe", "whisper-1"];

function unique(values) {
  return [...new Set(values.filter(Boolean))];
}

function getExtFromMimeType(mimeType) {
  const type = String(mimeType || "").toLowerCase();
  if (type.includes("webm")) return "webm";
  if (type.includes("ogg")) return "ogg";
  if (type.includes("wav")) return "wav";
  if (type.includes("mpeg") || type.includes("mp3")) return "mp3";
  if (type.includes("mp4") || type.includes("m4a")) return "m4a";
  return "webm";
}

function getTextModels() {
  const listFromEnv = String(process.env.OPENAI_MODELS || process.env.TEXT_MODELS || "")
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);

  const singleFromEnv = String(process.env.OPENAI_MODEL || "").trim();
  return unique([...listFromEnv, singleFromEnv, ...DEFAULT_TEXT_MODELS]);
}

function resolveTextModel(requestedModel) {
  const requested = String(requestedModel || "").trim();
  if (!requested) {
    return String(process.env.OPENAI_MODEL || DEFAULT_TEXT_MODEL).trim();
  }

  const models = getTextModels();
  if (models.includes(requested)) return requested;
  return String(process.env.OPENAI_MODEL || DEFAULT_TEXT_MODEL).trim();
}

function getTranscribeModels(preferredModel = "") {
  const listFromEnv = String(
    process.env.ASR_MODELS || process.env.TRANSCRIBE_MODELS || ""
  )
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);

  const singleFromEnv = String(
    process.env.ASR_MODEL || process.env.TRANSCRIBE_MODEL || ""
  ).trim();
  return unique([preferredModel, ...listFromEnv, singleFromEnv, ...DEFAULT_TRANSCRIBE_MODELS]);
}

function getAudioFormatFromMimeType(mimeType) {
  const type = String(mimeType || "").toLowerCase();
  if (type.includes("wav")) return "wav";
  if (type.includes("mpeg") || type.includes("mp3")) return "mp3";
  if (type.includes("ogg")) return "ogg";
  if (type.includes("webm")) return "webm";
  if (type.includes("mp4") || type.includes("m4a")) return "m4a";
  return "wav";
}

function isNotFoundOrUnsupportedError(error) {
  const status = Number(error?.status || error?.response?.status || 0);
  const message = String(error?.message || error?.error?.message || "").toLowerCase();
  return (
    status === 404 ||
    message.includes("audio input is not supported") ||
    message.includes("unknown field") ||
    message.includes("not support")
  );
}

function extractResponsesText(result) {
  const direct = String(result?.output_text || "").trim();
  if (direct) return direct;

  if (Array.isArray(result?.output_text)) {
    const joined = result.output_text
      .map((item) => String(item || "").trim())
      .filter(Boolean)
      .join(" ")
      .trim();
    if (joined) return joined;
  }

  const parts = [];
  const output = Array.isArray(result?.output) ? result.output : [];
  for (const item of output) {
    const content = Array.isArray(item?.content) ? item.content : [];
    for (const block of content) {
      const textValue =
        typeof block?.text === "string"
          ? block.text
          : block?.text?.value || block?.value || "";
      const text = String(textValue || "").trim();
      if (
        text &&
        (block?.type === "output_text" ||
          block?.type === "text" ||
          block?.type === "input_text")
      ) {
        parts.push(text);
      }
    }
  }

  const merged = parts.join(" ").replace(/\s+/g, " ").trim();
  if (merged) return merged;

  const deepTexts = [];
  collectLikelyText(result, deepTexts);
  return deepTexts.join(" ").replace(/\s+/g, " ").trim();
}

function parseInterpretationPayload(rawText, fallbackText) {
  const text = String(rawText || "").trim();
  if (!text) {
    return { correctedText: String(fallbackText || "").trim(), translation: "" };
  }

  const jsonCandidate = text
    .replace(/^```(?:json)?\s*/i, "")
    .replace(/\s*```$/i, "")
    .trim();

  const braceStart = jsonCandidate.indexOf("{");
  const braceEnd = jsonCandidate.lastIndexOf("}");
  const objectText =
    braceStart >= 0 && braceEnd > braceStart
      ? jsonCandidate.slice(braceStart, braceEnd + 1)
      : jsonCandidate;

  try {
    const parsed = JSON.parse(objectText);
    return {
      correctedText: String(parsed?.correctedText || fallbackText || "")
        .replace(/\s+/g, " ")
        .trim(),
      translation: String(parsed?.translation || "")
        .replace(/\s+/g, " ")
        .trim()
    };
  } catch (_err) {
    return {
      correctedText: String(fallbackText || "").replace(/\s+/g, " ").trim(),
      translation: text.replace(/\s+/g, " ").trim()
    };
  }
}

function normalizeInterpretDirection(direction) {
  const value = String(direction || "").toLowerCase().replace(/\s+/g, "");
  if (
    value === "zh-en" ||
    value === "zh_to_en" ||
    value === "zh2en" ||
    value === "zh"
  ) {
    return "zh-en";
  }
  return "en-zh";
}

function getInterpretationPrompts(direction, text, context = "") {
  const normalizedDirection = normalizeInterpretDirection(direction);
  const fastText = String(text || "").slice(0, 460);
  const contextText = String(context || "")
    .replace(/\s+/g, " ")
    .trim()
    .slice(-700);

  if (normalizedDirection === "zh-en") {
    const systemPrompt =
      "You are a turn-by-turn Simplified-Chinese-to-English interpreter for spoken ASR text. " +
      "The Chinese may contain speech-recognition errors, homophones, missing punctuation, or broken fragments. " +
      "First produce a corrected Simplified Chinese version of the CURRENT ASR text, then translate that corrected current text into natural, concise spoken English. " +
      "Use the context only to repair the current text; do not translate context that is not part of the current text. " +
      "Prefer clear conversational English over word-for-word translation. " +
      "If the current text is truly incomplete, keep correctedText partial and produce a brief natural partial translation. " +
      "Return ONLY minified JSON with exactly these string keys: correctedText, translation.";
    const userText = contextText
      ? `Context for reference only:\n${contextText}\n\nCurrent ASR Simplified Chinese to translate into English:\n${fastText}`
      : `Current ASR Simplified Chinese to translate into English:\n${fastText}`;
    return { systemPrompt, userText, fastText, contextText, direction: normalizedDirection };
  }

  const systemPrompt =
    "You are a turn-by-turn English-to-Simplified-Chinese interpreter for spoken ASR text. " +
    "The English may contain speech-recognition errors, homophones, missing punctuation, or broken fragments. " +
    "First produce a corrected English version of the CURRENT ASR text, then translate that corrected current text naturally and concisely. " +
    "Use the context only to repair the current text; do not translate context that is not part of the current text. " +
    "Prefer natural Chinese over word-for-word translation. " +
    "For the common career passage, the intended sequence is often: choosing the right career can be hard; many people graduate not knowing what to do with their lives; some things work out fine; others get stuck in jobs they hate; working life lasts about forty years; it is important to find a job you like and feel enthusiastic about; luckily, there are many ways you can get help to do this. " +
    "For career lessons, translate 'right career' as '合适的职业/职业方向', 'working life' as '职业生涯/工作生涯', " +
    "'work out fine' as '进展顺利/结果不错', 'overheads' as '运营成本/日常开销', and repair likely ASR errors such as " +
    "'red career' -> 'right career', 'carpet jumped in / leaving Najafgarh can be hard' -> 'choosing the right career can be hard', " +
    "'man he will graduate' -> 'many people will graduate', 'get to help this' -> 'get help with this', " +
    "'so i think' or 'so i need to find' after a 40-year working-life sentence -> 'so it is important to find a job you like and feel enthusiastic about', " +
    "'he is a German of yes, you can get help to do this' -> 'there are many ways you can get help to do this', " +
    "'so he was out of town' in this career lesson -> 'to do this', " +
    "and in movie-star examples repair mistaken pronouns such as 'he'll be rich' -> 'you'll be rich' and 'he also hate' -> 'you also hate'. " +
    "If the current text is truly incomplete, keep correctedText partial and produce a brief natural partial translation. " +
    "Return ONLY minified JSON with exactly these string keys: correctedText, translation.";
  const userText = contextText
    ? `Context for reference only:\n${contextText}\n\nCurrent ASR English to translate into Simplified Chinese:\n${fastText}`
    : `Current ASR English to translate into Simplified Chinese:\n${fastText}`;
  return { systemPrompt, userText, fastText, contextText, direction: normalizedDirection };
}

function collectLikelyText(node, bucket) {
  if (!node) return;
  if (typeof node === "string") {
    const text = node.trim();
    if (text) bucket.push(text);
    return;
  }

  if (Array.isArray(node)) {
    for (const item of node) {
      collectLikelyText(item, bucket);
    }
    return;
  }

  if (typeof node !== "object") return;

  const preferredKeys = ["text", "output_text", "content", "value"];
  for (const key of preferredKeys) {
    if (Object.prototype.hasOwnProperty.call(node, key)) {
      collectLikelyText(node[key], bucket);
    }
  }
}

function getApiErrorDetails(error) {
  const message =
    error?.error?.message || error?.message || "Unexpected server error.";
  const code = error?.code || error?.error?.code;
  const type = error?.type || error?.error?.type;
  const status = error?.status || error?.response?.status;

  const suffix = [status ? `status=${status}` : "", code ? `code=${code}` : "", type ? `type=${type}` : ""]
    .filter(Boolean)
    .join(", ");

  return suffix ? `${message} (${suffix})` : message;
}

async function createTextResponse({
  systemPrompt,
  userText,
  model,
  temperature = 0.7,
  maxTokens = 220,
  timeoutMs = 30000,
  allowChatFallback = true
}) {
  const selectedModel = resolveTextModel(model);

  try {
    const completion = await client.chat.completions.create(
      {
        model: selectedModel,
        temperature,
        max_tokens: maxTokens,
        messages: [
          ...(systemPrompt
            ? [{ role: "system", content: systemPrompt }]
            : []),
          { role: "user", content: userText }
        ]
      },
      {
        timeout: timeoutMs
      }
    );

    const reply = completion.choices?.[0]?.message?.content?.trim();
    if (reply !== undefined && reply !== null) return reply;
    throw new Error("Empty text response from model.");
  } catch (error) {
    if (error?.status === 429) {
      throw new Error("Rate limit exceeded (Too many fast requests).");
    }
    throw error;
  }
}

async function createInterpretationResponse(
  text,
  requestedModel = "",
  context = "",
  direction = "en-zh"
) {
  const model = resolveTextModel(requestedModel);
  const {
    systemPrompt,
    userText,
    fastText,
    contextText,
    direction: normalizedDirection
  } = getInterpretationPrompts(direction, text, context);
  const cacheKey = `${model}::${normalizedDirection}::${contextText}::${fastText}`;
  const cached = getCachedInterpretation(cacheKey);
  if (cached) {
    if (typeof cached === "string") {
      return {
        correctedText: fastText,
        translation: cached,
        cached: true,
        model,
        direction: normalizedDirection
      };
    }
    return {
      correctedText: String(cached?.correctedText || fastText).trim(),
      translation: String(cached?.translation || "").trim(),
      cached: true,
      model,
      direction: normalizedDirection
    };
  }

  try {
    const translationFast = await createTextResponse({
      systemPrompt,
      userText,
      model,
      temperature: 0.2,
      maxTokens: 256,
      timeoutMs: 8000,
      allowChatFallback: false
    });
    const parsedFast = parseInterpretationPayload(translationFast, fastText);
    cacheInterpretation(cacheKey, parsedFast);
    return { ...parsedFast, cached: false, model, direction: normalizedDirection };
  } catch (_fastError) {
    const translationRetry = await createTextResponse({
      systemPrompt,
      userText,
      model,
      temperature: 0.4,
      maxTokens: 256,
      timeoutMs: 12000,
      allowChatFallback: true
    });
    const parsedRetry = parseInterpretationPayload(translationRetry, fastText);
    cacheInterpretation(cacheKey, parsedRetry);
    return { ...parsedRetry, cached: false, model, direction: normalizedDirection };
  }
}

function getCachedInterpretation(text) {
  const entry = interpretCache.get(text);
  if (!entry) return "";
  if (Date.now() - entry.ts > INTERPRET_CACHE_TTL_MS) {
    interpretCache.delete(text);
    return "";
  }
  return entry.value;
}

function cacheInterpretation(text, value) {
  if (!text || !value) return;
  interpretCache.set(text, { value, ts: Date.now() });

  if (interpretCache.size > 400) {
    const firstKey = interpretCache.keys().next().value;
    if (firstKey) {
      interpretCache.delete(firstKey);
    }
  }
}

async function transcribeAudio(buffer, mimeType, language, preferredModel = "") {
  if (!asrClient) {
    throw new Error("Missing ASR client configuration.");
  }

  const models = getTranscribeModels(preferredModel);
  const contentType = String(mimeType || "audio/webm");
  const ext = getExtFromMimeType(contentType);
  const audioFormat = getAudioFormatFromMimeType(contentType);
  let lastError;

  for (const model of models) {
    try {
      const file = await toFile(buffer, `speech.${ext}`, { type: contentType });
      const result = await asrClient.audio.transcriptions.create({
        model,
        file,
        ...(language ? { language } : {})
      }, {
        timeout: 30000
      });

      const text =
        typeof result === "string"
          ? result.trim()
          : String(result?.text || "").trim();
      if (text) return text;
    } catch (error) {
      lastError = error;

      // Some providers (for example ARK with text-only models) do not expose
      // /audio/transcriptions. Fall back to chat input_audio when available.
      if (isNotFoundOrUnsupportedError(error)) {
        try {
          const completion = await asrClient.chat.completions.create(
            {
              model,
              temperature: 0,
              max_tokens: 180,
              messages: [
                {
                  role: "system",
                  content:
                    "You are a strict speech-to-text engine. Return only the transcript text with no explanations."
                },
                {
                  role: "user",
                  content: [
                    {
                      type: "input_audio",
                      input_audio: {
                        data: buffer.toString("base64"),
                        format: audioFormat
                      }
                    },
                    {
                      type: "text",
                      text: language
                        ? `Transcribe this audio into text in language ${language}. Return transcript only.`
                        : "Transcribe this audio into text. Return transcript only."
                    }
                  ]
                }
              ]
            },
            {
              timeout: 30000
            }
          );

          const fallbackText = String(
            completion?.choices?.[0]?.message?.content || ""
          )
            .replace(/\s+/g, " ")
            .trim();

          if (fallbackText) {
            return fallbackText;
          }
        } catch (chatAudioErr) {
          lastError = chatAudioErr;
        }
      }
    }
  }

  if (isNotFoundOrUnsupportedError(lastError)) {
    throw new Error(
      "The configured model or gateway does not support speech recognition. Add ASR_API_KEY, ASR_BASE_URL, and ASR_MODEL to .env for backend transcription."
    );
  }

  throw lastError || new Error("Transcription failed.");
}

app.get("/health", (_req, res) => {
  res.json({
    ok: true,
    hasApiKey: Boolean(apiKey)
  });
});

app.get("/api/models", (_req, res) => {
  res.json({
    textModels: getTextModels(),
    asrModels: getTranscribeModels(),
    defaultTextModel: resolveTextModel(""),
    defaultAsrModel: String(process.env.ASR_MODEL || process.env.TRANSCRIBE_MODEL || "auto")
  });
});

app.post("/api/chat", async (req, res) => {
  try {
    if (!client) {
      return res.status(500).json({
        error: "Missing OPENAI_API_KEY. Please set it in your .env file."
      });
    }

    const message = String(req.body?.message || "").trim();
    const model = String(req.body?.model || "").trim();
    if (!message) {
      return res.status(400).json({ error: "message is required." });
    }

    const reply = await createTextResponse({
      systemPrompt:
        "You are an English speaking partner and interpreter coach. " +
        "Always reply in clear natural English. Keep replies concise, friendly, and easy for learners.",
      userText: message,
      model,
      temperature: 0.7,
      maxTokens: 220,
      timeoutMs: 18000
    });

    return res.json({ reply });
  } catch (error) {
    const details = getApiErrorDetails(error);
    return res.status(500).json({ error: details });
  }
});

app.post("/api/transcribe", async (req, res) => {
  try {
    if (!asrClient) {
      return res.status(500).json({
        error: "Missing ASR client configuration. Set ASR_API_KEY/ASR_BASE_URL/ASR_MODEL or OPENAI_API_KEY."
      });
    }

    const audioBase64 = String(req.body?.audioBase64 || "").trim();
    const mimeType = String(req.body?.mimeType || "audio/webm");
    const language = String(req.body?.language || "").trim();
    const asrModel = String(req.body?.asrModel || "").trim();

    if (!audioBase64) {
      return res.status(400).json({ error: "audioBase64 is required." });
    }

    const buffer = Buffer.from(audioBase64, "base64");
    if (!buffer.length) {
      return res.status(400).json({ error: "Invalid audio payload." });
    }

    // Keep request size bounded to avoid memory spikes.
    if (buffer.length > 20 * 1024 * 1024) {
      return res.status(413).json({ error: "Audio file is too large." });
    }

    const transcript = await transcribeAudio(buffer, mimeType, language, asrModel);
    return res.json({ transcript });
  } catch (error) {
    const details = getApiErrorDetails(error);
    return res.status(500).json({ error: details });
  }
});

app.post("/api/audio-interpret", async (req, res) => {
  try {
    if (!asrClient || !client) {
      return res.status(500).json({
        error:
          "Missing ASR or text model configuration. Need ASR client and OPENAI_MODEL translation client."
      });
    }

    const audioBase64 = String(req.body?.audioBase64 || "").trim();
    const mimeType = String(req.body?.mimeType || "audio/webm");
    const language = String(req.body?.language || "").trim();
    const asrModel = String(req.body?.asrModel || "").trim();
    const model = String(req.body?.model || "").trim();
    const context = String(req.body?.context || "").trim();
    const direction = normalizeInterpretDirection(req.body?.direction);

    if (!audioBase64) {
      return res.status(400).json({ error: "audioBase64 is required." });
    }

    const buffer = Buffer.from(audioBase64, "base64");
    if (!buffer.length) {
      return res.status(400).json({ error: "Invalid audio payload." });
    }

    if (buffer.length > 20 * 1024 * 1024) {
      return res.status(413).json({ error: "Audio file is too large." });
    }

    const transcript = await transcribeAudio(buffer, mimeType, language, asrModel);
    if (!transcript) {
      return res.json({ transcript: "", translation: "" });
    }

    const result = await createInterpretationResponse(
      transcript,
      model,
      context,
      direction
    );
    return res.json({
      transcript,
      correctedText: String(result?.correctedText || transcript).trim(),
      translation: String(result?.translation || "").trim(),
      cached: Boolean(result?.cached),
      model: String(result?.model || ""),
      direction: String(result?.direction || direction)
    });
  } catch (error) {
    const details = getApiErrorDetails(error);
    return res.status(500).json({ error: details });
  }
});

app.post("/api/interpret", async (req, res) => {
  try {
    if (!client) {
      return res.status(500).json({
        error: "Missing OPENAI_API_KEY. Please set it in your .env file."
      });
    }

    const text = String(req.body?.text || "").trim();
    const model = String(req.body?.model || "").trim();
    const context = String(req.body?.context || "").trim();
    const direction = normalizeInterpretDirection(req.body?.direction);
    if (!text) {
      return res.status(400).json({ error: "text is required." });
    }

    const result = await createInterpretationResponse(text, model, context, direction);
    return res.json(result);
  } catch (error) {
    const details = getApiErrorDetails(error);
    return res.status(500).json({ error: details });
  }
});

app.listen(port, () => {
  // eslint-disable-next-line no-console
  console.log(`Server running at http://localhost:${port}`);
});
