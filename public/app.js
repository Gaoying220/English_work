const chatEl = document.getElementById("chat");
const messageInput = document.getElementById("messageInput");
const sendBtn = document.getElementById("sendBtn");
const micBtn = document.getElementById("micBtn");
const statusEl = document.getElementById("status");
const autoSpeakToggle = document.getElementById("autoSpeakToggle");
const langSelect = document.getElementById("langSelect");
const modeSelect = document.getElementById("modeSelect");
const asrModeSelect = document.getElementById("asrModeSelect");
const modelSelect = document.getElementById("modelSelect");
const asrModelSelect = document.getElementById("asrModelSelect");
const zhVoiceSelect = document.getElementById("zhVoiceSelect");
const enVoiceSelect = document.getElementById("enVoiceSelect");
const modeHint = document.getElementById("modeHint");
const micLevelBar = document.getElementById("micLevelBar");
const micLevelText = document.getElementById("micLevelText");

const SpeechRecognition =
  window.SpeechRecognition || window.webkitSpeechRecognition;
const AudioContextClass = window.AudioContext || window.webkitAudioContext;
const supportsRecorderFallback =
  typeof window.MediaRecorder !== "undefined" &&
  Boolean(navigator.mediaDevices?.getUserMedia);
const LIVE_INTERPRET_DEBOUNCE_MS = 260;
const RECORDER_TIMESLICE_MS = 650;
const RECORDER_QUEUE_MAX_CHUNKS = 12;
const SERVER_INTERPRET_MERGE_WINDOW_MS = 12000;
const CLIENT_INTERPRET_MERGE_WINDOW_MS = 14000;
const INTERPRET_CONTEXT_MAX_ITEMS = 5;
const ZH_SPEECH_STUCK_EXTRA_MS = 2500;
const ZH_SPEECH_MAX_MS = 14000;
const INTERPRET_EN_SENTENCE_SILENCE_MS = 1150;
const INTERPRET_ZH_SENTENCE_SILENCE_MS = 780;
const INTERPRET_EN_INTERIM_COMMIT_MS = 1650;
const INTERPRET_ZH_INTERIM_COMMIT_MS = 1050;
const INTERPRET_MIN_COMMIT_CHARS = 34;
const INTERPRET_MIN_COMMIT_WORDS = 7;
const VOLUME_THRESHOLD = 0.1;
const INTERIM_FORCE_COMMIT_MAX_MS = 320;
const INTERIM_FORCE_COMMIT_MIN_MS = 140;
const INTERPRET_HARD_COMMIT_WORDS = 18;
const INTERPRET_HARD_COMMIT_CHARS = 110;
const CHAT_SENTENCE_SILENCE_MS = 280;
const CHAT_MIN_COMMIT_WORDS = 3;
const CHAT_MIN_COMMIT_CHARS = 16;
const INCOMPLETE_TAIL_TERMS = new Set([
  "a",
  "an",
  "and",
  "about",
  "after",
  "around",
  "as",
  "at",
  "before",
  "because",
  "but",
  "by",
  "daily",
  "for",
  "from",
  "if",
  "in",
  "into",
  "of",
  "on",
  "or",
  "part",
  "parts",
  "so",
  "take",
  "that",
  "the",
  "their",
  "themselves",
  "these",
  "this",
  "those",
  "through",
  "to",
  "up",
  "use",
  "what",
  "when",
  "where",
  "which",
  "while",
  "who",
  "with"
]);

let recognition = null;
let isListening = false;
let shouldKeepListening = false;
let manualStop = false;
let restartTimer = null;
let interimStableTimer = null;
let micPermissionChecked = false;
let latestInterim = "";
let lastDispatchText = "";
let lastDispatchAt = 0;
let maxVolumeSinceLastCommit = 0;
let chatDraftText = "";
let chatCommitTimer = null;

let meterStream = null;
let meterAudioContext = null;
let meterSource = null;
let meterAnalyser = null;
let meterDataArray = null;
let meterRaf = 0;
let meterSmoothed = 0;

let useServerTranscribe = false;
let noSpeechStreak = 0;
let recorderStream = null;
let mediaRecorder = null;
let transcribeBusy = false;
let recorderQueue = [];
let recorderFlushTimer = null;
let interpretQueue = [];
let interpretBusy = false;
let liveInterpretTimer = null;
let liveInterpretInput = "";
let liveInterpretInFlight = false;
let liveInterpretAbortController = null;
let liveInterpretSource = "";
let liveInterpretMessage = null;
let liveInterpretTranslatedText = "";
let liveInterpretTranslatedZh = "";
let lastInterpretErrorAt = 0;
let interpretDraftFinal = "";
let interpretCommitTimer = null;
let interpretDirection = "en-zh";
let interpretInputPaused = false;
let zhSpeechQueue = [];
let zhSpeechUtterance = null;
let zhSpeechRunning = false;
let zhSpeechWatchdogTimer = null;
let activeInterpretEnNode = null;
let activeInterpretZhNode = null;
let activeInterpretMessageKey = "";
let activeInterpretMessageAt = 0;
let activeInterpretSlot = null;
let lastQueuedInterpretKey = "";
let lastQueuedInterpretAt = 0;
let lastCompletedInterpretKey = "";
let lastCompletedInterpretAt = 0;
let activeInterpretText = "";
let activeInterpretKey = "";
let activeInterpretDirection = "";
let pendingActiveExtension = null;
let recentInterpretContext = [];
let lastServerInterpretKey = "";
let lastServerInterpretAt = 0;
let lastServerInterpretEnNode = null;
let lastServerInterpretZhNode = null;

function normalizeCompareText(text) {
  return String(text || "")
    .toLowerCase()
    .replace(/[\s.,!?;:'"()[\]{}\-_/\\]+/g, "")
    .trim();
}

function normalizeSpokenText(text) {
  return String(text || "").replace(/\s+/g, " ").trim();
}

function normalizeAsrToken(token) {
  const value = String(token || "")
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");

  const aliases = {
    for: "four",
    fore: "four",
    free: "three",
    ice: "eight",
    nigh: "nine",
    oh: "zero",
    to: "two",
    too: "two",
    won: "one"
  };

  return aliases[value] || value;
}

function getNormalizedTokens(text) {
  return normalizeSpokenText(text)
    .split(/\s+/)
    .map(normalizeAsrToken)
    .filter(Boolean);
}

function isNumericSequenceText(text) {
  const tokens = getNormalizedTokens(text);
  if (!tokens.length) return false;

  const numberWords = new Set([
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten"
  ]);

  const numericCount = tokens.filter((token) => numberWords.has(token) || /^\d+$/.test(token)).length;
  return numericCount >= 2 && numericCount / tokens.length >= 0.7;
}

function mergeSpokenSegments(baseText, newText) {
  const left = normalizeSpokenText(baseText);
  const right = normalizeSpokenText(newText);
  if (!left) return right;
  if (!right) return left;
  if (left.endsWith(right)) return left;
  if (right.startsWith(left)) return right;

  const leftWords = left.split(/\s+/).filter(Boolean);
  const rightWords = right.split(/\s+/).filter(Boolean);
  const maxOverlap = Math.min(leftWords.length, rightWords.length);

  for (let overlap = maxOverlap; overlap >= 1; overlap -= 1) {
    const leftTail = leftWords.slice(-overlap).join(" ").toLowerCase();
    const rightHead = rightWords.slice(0, overlap).join(" ").toLowerCase();
    if (leftTail === rightHead) {
      return [...leftWords, ...rightWords.slice(overlap)].join(" ").trim();
    }
  }

  return `${left} ${right}`.replace(/\s+/g, " ").trim();
}

function mergeRecognitionChunk(text) {
  return normalizeSpokenText(text);
}

function mergeCurrentSentenceDraft(previousText, nextText) {
  const previous = normalizeSpokenText(previousText);
  const next = normalizeSpokenText(nextText);
  if (!previous) return next;
  if (!next) return previous;
  if (isNumericSequenceText(next) || isNumericSequenceText(previous)) {
    return next;
  }

  if (isLikelySameInterpretation(next, previous)) {
    return next.length >= previous.length ? next : previous;
  }

  return mergeSpokenSegments(previous, next);
}

function markRecognitionCommitted(text) {
  return normalizeSpokenText(text);
}

function clearRecognitionCommitted() {
  return "";
}

function clearInterpretBufferState() {
  interpretQueue = [];
  lastQueuedInterpretKey = "";
  lastQueuedInterpretAt = 0;
  lastCompletedInterpretKey = "";
  lastCompletedInterpretAt = 0;
  activeInterpretText = "";
  activeInterpretKey = "";
  activeInterpretDirection = "";
  pendingActiveExtension = null;
  recentInterpretContext = [];
  activeInterpretEnNode = null;
  activeInterpretZhNode = null;
  activeInterpretMessageKey = "";
  activeInterpretMessageAt = 0;
  activeInterpretSlot = null;
  clearServerInterpretState();
}

function clearServerInterpretState() {
  lastServerInterpretKey = "";
  lastServerInterpretAt = 0;
  lastServerInterpretEnNode = null;
  lastServerInterpretZhNode = null;
}

function getInterpretKey(text) {
  return normalizeCompareText(text);
}

function isLikelySameInterpretation(newText, oldText) {
  const nextKey = getInterpretKey(newText);
  const oldKey = getInterpretKey(oldText);
  if (!nextKey || !oldKey) return false;
  if (isNumericSequenceText(newText) && isNumericSequenceText(oldText)) return true;
  return nextKey === oldKey || nextKey.startsWith(oldKey) || oldKey.startsWith(nextKey);
}

function sentenceLooksComplete(text) {
  const value = normalizeSpokenText(text);
  if (!value) return false;
  return /[.!?。！？…]$/.test(value);
}

function clearInterpretCommitTimer() {
  if (interpretCommitTimer) {
    clearTimeout(interpretCommitTimer);
    interpretCommitTimer = null;
  }
}

function clearChatCommitTimer() {
  if (chatCommitTimer) {
    clearTimeout(chatCommitTimer);
    chatCommitTimer = null;
  }
}

function getWordCount(text) {
  const value = normalizeSpokenText(text);
  if (!value) return 0;
  return value.split(/\s+/).filter(Boolean).length;
}

function endsWithIncompleteTail(text) {
  const words = normalizeSpokenText(text)
    .toLowerCase()
    .replace(/[.!?。！？…]+$/g, "")
    .split(/\s+/)
    .filter(Boolean);
  if (!words.length) return false;

  const lastWord = words[words.length - 1];
  const lastTwoWords = words.slice(-2).join(" ");
  const lastThreeWords = words.slice(-3).join(" ");

  return (
    INCOMPLETE_TAIL_TERMS.has(lastWord) ||
    lastTwoWords === "has to" ||
    lastTwoWords === "have to" ||
    lastTwoWords === "needs to" ||
    lastTwoWords === "deal with" ||
    lastTwoWords === "find themselves" ||
    lastTwoWords === "keeping up" ||
    lastTwoWords === "thinking about" ||
    lastTwoWords === "work out" ||
    lastTwoWords === "you use" ||
    lastTwoWords === "to do" ||
    lastThreeWords === "can you use" ||
    lastThreeWords === "has to take" ||
    lastThreeWords === "have to take" ||
    lastThreeWords === "not knowing what" ||
    lastThreeWords === "to do with" ||
    lastThreeWords === "really thinking about" ||
    lastThreeWords === "keeping up to"
  );
}

function shouldCommitInterpretText(text, options = {}) {
  const value = normalizeSpokenText(text);
  if (!value) return false;

  const wordCount = getWordCount(value);
  const hasEndingPunctuation = sentenceLooksComplete(value);
  const isCjk = containsCjk(value);
  const longEnough = isCjk
    ? value.length >= 2
    : wordCount >= 1 || value.length >= 2;

  if (hasEndingPunctuation) return true;
  if (endsWithIncompleteTail(value)) return false;
  if (options.forceSoftCommit) return longEnough;
  return false;
}

function shouldCommitChatText(text, options = {}) {
  const value = normalizeSpokenText(text);
  if (!value) return false;

  if (sentenceLooksComplete(value)) return true;

  const wordCount = getWordCount(value);
  const longEnough =
    wordCount >= CHAT_MIN_COMMIT_WORDS || value.length >= CHAT_MIN_COMMIT_CHARS;

  if (options.forceSoftCommit) return longEnough;
  return longEnough && !endsWithIncompleteTail(value);
}

function shouldForceFlushText(text) {
  const value = normalizeSpokenText(text);
  if (!value) return false;
  if (endsWithIncompleteTail(value) && !sentenceLooksComplete(value)) {
    if (/\bcan you use$/i.test(value)) return false;
    return getWordCount(value) >= 6 || value.length >= 34;
  }
  return getWordCount(value) >= 2 || value.length >= 12;
}

function hasSpeechEnergy(level = Math.max(meterSmoothed, maxVolumeSinceLastCommit)) {
  return Number(level || 0) >= VOLUME_THRESHOLD;
}

function isLikelyNoiseTranscript(text) {
  const value = normalizeSpokenText(text).toLowerCase();
  if (!value) return true;
  const tokens = value.match(/[a-z]+/g) || [];
  const pinyinTokens = new Set([
    "ai",
    "an",
    "ang",
    "ao",
    "ba",
    "bai",
    "ban",
    "bao",
    "bei",
    "ben",
    "bi",
    "bian",
    "biao",
    "bie",
    "bin",
    "bing",
    "bo",
    "bu",
    "ca",
    "cai",
    "can",
    "cao",
    "ce",
    "cen",
    "cha",
    "chai",
    "chan",
    "chang",
    "chao",
    "che",
    "chen",
    "cheng",
    "chi",
    "chong",
    "chou",
    "chu",
    "chua",
    "chuai",
    "chuan",
    "chuang",
    "chui",
    "chun",
    "chuo",
    "ci",
    "cong",
    "cou",
    "cu",
    "cuan",
    "cui",
    "cun",
    "cuo",
    "da",
    "dai",
    "dan",
    "dang",
    "dao",
    "de",
    "dei",
    "den",
    "deng",
    "di",
    "dia",
    "dian",
    "diao",
    "die",
    "ding",
    "diu",
    "dong",
    "dou",
    "du",
    "duan",
    "dui",
    "dun",
    "duo",
    "e",
    "en",
    "er",
    "fa",
    "fan",
    "fang",
    "fei",
    "fen",
    "feng",
    "fo",
    "fou",
    "fu",
    "ga",
    "gai",
    "gan",
    "gang",
    "gao",
    "ge",
    "gei",
    "gen",
    "geng",
    "gong",
    "gou",
    "gu",
    "gua",
    "guai",
    "guan",
    "guang",
    "gui",
    "gun",
    "guo",
    "ha",
    "hai",
    "han",
    "hang",
    "hao",
    "he",
    "hei",
    "hen",
    "heng",
    "hong",
    "hou",
    "hu",
    "hua",
    "huai",
    "huan",
    "huang",
    "hui",
    "hun",
    "huo",
    "ji",
    "jia",
    "jian",
    "jiang",
    "jiao",
    "jie",
    "jin",
    "jing",
    "jiong",
    "jiu",
    "ju",
    "juan",
    "jue",
    "jun",
    "ka",
    "kai",
    "kan",
    "kang",
    "kao",
    "ke",
    "ken",
    "keng",
    "kong",
    "kou",
    "ku",
    "kua",
    "kuai",
    "kuan",
    "kuang",
    "kui",
    "kun",
    "kuo",
    "la",
    "lai",
    "lan",
    "lang",
    "lao",
    "le",
    "lei",
    "leng",
    "li",
    "lia",
    "lian",
    "liang",
    "liao",
    "lie",
    "lin",
    "ling",
    "liu",
    "long",
    "lou",
    "lu",
    "luan",
    "lue",
    "lun",
    "luo",
    "ma",
    "mai",
    "man",
    "mang",
    "mao",
    "me",
    "mei",
    "men",
    "meng",
    "mi",
    "mian",
    "miao",
    "mie",
    "min",
    "ming",
    "miu",
    "mo",
    "mou",
    "mu",
    "na",
    "nai",
    "nan",
    "nang",
    "nao",
    "ne",
    "nei",
    "nen",
    "neng",
    "ni",
    "nian",
    "niang",
    "niao",
    "nie",
    "nin",
    "ning",
    "niu",
    "nong",
    "nou",
    "nu",
    "nuan",
    "nue",
    "nuo",
    "o",
    "ou",
    "pa",
    "pai",
    "pan",
    "pang",
    "pao",
    "pei",
    "pen",
    "peng",
    "pi",
    "pian",
    "piao",
    "pie",
    "pin",
    "ping",
    "po",
    "pou",
    "pu",
    "qi",
    "qia",
    "qian",
    "qiang",
    "qiao",
    "qie",
    "qin",
    "qing",
    "qiong",
    "qiu",
    "qu",
    "quan",
    "que",
    "qun",
    "ran",
    "rang",
    "rao",
    "re",
    "ren",
    "reng",
    "ri",
    "rong",
    "rou",
    "ru",
    "ruan",
    "rui",
    "run",
    "ruo",
    "sa",
    "sai",
    "san",
    "sang",
    "sao",
    "se",
    "sen",
    "seng",
    "sha",
    "shai",
    "shan",
    "shang",
    "shao",
    "she",
    "shen",
    "sheng",
    "shi",
    "shou",
    "shu",
    "shua",
    "shuai",
    "shuan",
    "shuang",
    "shui",
    "shun",
    "shuo",
    "si",
    "song",
    "sou",
    "su",
    "suan",
    "sui",
    "sun",
    "suo",
    "ta",
    "tai",
    "tan",
    "tang",
    "tao",
    "te",
    "teng",
    "ti",
    "tian",
    "tiao",
    "tie",
    "ting",
    "tong",
    "tou",
    "tu",
    "tuan",
    "tui",
    "tun",
    "tuo",
    "wa",
    "wai",
    "wan",
    "wang",
    "wei",
    "wen",
    "weng",
    "wo",
    "wu",
    "xi",
    "xia",
    "xian",
    "xiang",
    "xiao",
    "xie",
    "xin",
    "xing",
    "xiong",
    "xiu",
    "xu",
    "xuan",
    "xue",
    "xun",
    "ya",
    "yan",
    "yang",
    "yao",
    "ye",
    "yi",
    "yin",
    "ying",
    "yo",
    "yong",
    "you",
    "yu",
    "yuan",
    "yue",
    "yun",
    "za",
    "zai",
    "zan",
    "zang",
    "zao",
    "ze",
    "zei",
    "zen",
    "zeng",
    "zha",
    "zhai",
    "zhan",
    "zhang",
    "zhao",
    "zhe",
    "zhen",
    "zheng",
    "zhi",
    "zhong",
    "zhou",
    "zhu",
    "zhua",
    "zhuai",
    "zhuan",
    "zhuang",
    "zhui",
    "zhun",
    "zhuo",
    "zi",
    "zong",
    "zou",
    "zu",
    "zuan",
    "zui",
    "zun",
    "zuo"
  ]);
  const pinyinCount = tokens.filter((token) => pinyinTokens.has(token)).length;
  if (tokens.length >= 8 && pinyinCount / tokens.length >= 0.65) return true;

  return (
    /\bcopy to a child\b/.test(value) ||
    /\bhola\b/.test(value) ||
    /\bthank you for watching\b/.test(value) ||
    /\bsubscribe\b/.test(value)
  );
}

function shouldAcceptRecorderChunk() {
  // If meter is unavailable, avoid hard-blocking recorder mode.
  if (!meterAnalyser || !meterDataArray) return true;
  return hasSpeechEnergy(meterSmoothed);
}

function getInterpretationContext(currentText = "") {
  const currentKey = getInterpretKey(currentText);
  return recentInterpretContext
    .filter((item) => item.key && item.key !== currentKey)
    .map((item) => item.text)
    .join(" ");
}

function rememberInterpretationContext(text) {
  const normalized = normalizeSpokenText(text);
  const key = getInterpretKey(normalized);
  if (!normalized || !key) return;

  recentInterpretContext = recentInterpretContext.filter((item) => {
    if (!item.key) return false;
    if (item.key === key) return false;
    return !(key.startsWith(item.key) || item.key.startsWith(key));
  });

  recentInterpretContext.push({ text: normalized, key });
  if (recentInterpretContext.length > INTERPRET_CONTEXT_MAX_ITEMS) {
    recentInterpretContext = recentInterpretContext.slice(-INTERPRET_CONTEXT_MAX_ITEMS);
  }
}

function getLiveMatchedTranslation(text) {
  const currentTranslation = String(liveInterpretTranslatedZh || "").trim();
  if (!currentTranslation) return "";

  const normalizedTarget = normalizeCompareText(text);
  const normalizedLive = normalizeCompareText(liveInterpretTranslatedText);
  if (!normalizedTarget || !normalizedLive) return "";

  if (
    normalizedTarget === normalizedLive ||
    normalizedTarget.startsWith(normalizedLive) ||
    normalizedLive.startsWith(normalizedTarget)
  ) {
    return currentTranslation;
  }

  return "";
}

function appendMessage(role, text) {
  const item = document.createElement("div");
  item.className = `msg ${role}`;
  item.textContent = text;
  chatEl.appendChild(item);
  chatEl.scrollTop = chatEl.scrollHeight;
  return item;
}

function setStatus(text) {
  statusEl.textContent = text;
}

function setMicButtonState(listening) {
  micBtn.textContent = listening ? "Stop Speaking" : "Start Speaking";
}

function isInterpretMode() {
  return modeSelect?.value === "interpret";
}

function normalizeInterpretDirection(direction) {
  return String(direction || "").toLowerCase() === "zh-en" ? "zh-en" : "en-zh";
}

function getOppositeInterpretDirection(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "zh-en" : "en-zh";
}

function getInterpretSourceLang(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "en-US" : "zh-CN";
}

function getInterpretTargetLang(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "zh-CN" : "en-US";
}

function getInterpretSourceLabel(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "EN" : "中文";
}

function getInterpretTargetLabel(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "中文" : "EN";
}

function getInterpretSourceName(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "English" : "Chinese";
}

function getInterpretTargetName(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh" ? "Chinese" : "English";
}

function getRecognitionLanguage() {
  return isInterpretMode()
    ? getInterpretSourceLang()
    : String(langSelect.value || "en-US").trim();
}

function syncRecognitionLanguage() {
  const language = getRecognitionLanguage();
  if (recognition) {
    recognition.lang = language || "en-US";
  }
  if (isInterpretMode() && langSelect) {
    langSelect.value = language;
  }
}

function setInterpretDirection(direction, options = {}) {
  interpretDirection = normalizeInterpretDirection(direction);
  syncRecognitionLanguage();
  if (options.updateUi !== false) {
    applyModeUi();
  }
}

function getInterpretQueueKey(text, direction = interpretDirection) {
  return `${normalizeInterpretDirection(direction)}:${getInterpretKey(text)}`;
}

function normalizeInterpretQueueItem(item) {
  if (typeof item === "string") {
    return {
      text: normalizeSpokenText(item),
      direction: interpretDirection
    };
  }

  return {
    text: normalizeSpokenText(item?.text),
    direction: normalizeInterpretDirection(item?.direction)
  };
}

function containsCjk(text) {
  return /[\u3400-\u9fff]/.test(String(text || ""));
}

function shouldUseServerTranscribe() {
  return asrModeSelect?.value === "server";
}

function getSelectedModel() {
  return String(modelSelect?.value || "").trim();
}

function getSelectedAsrModel() {
  return String(asrModelSelect?.value || "").trim();
}

function getInterimCommitDelay(text) {
  const value = normalizeSpokenText(text);
  if (!value) return INTERIM_FORCE_COMMIT_MAX_MS;
  if (sentenceLooksComplete(value)) return INTERIM_FORCE_COMMIT_MIN_MS;
  if (getWordCount(value) >= 8 || value.length >= 42) return 220;
  return 420;
}

function applyTranscribeUiState() {
  if (asrModelSelect) {
    asrModelSelect.disabled = !shouldUseServerTranscribe();
  }
}

function fillSelectOptions(selectEl, options, defaultOptionLabel) {
  if (!selectEl) return;

  const previous = String(selectEl.value || "");
  selectEl.innerHTML = "";

  const baseOption = document.createElement("option");
  baseOption.value = "";
  baseOption.textContent = defaultOptionLabel;
  selectEl.appendChild(baseOption);

  options.forEach((item) => {
    const model = String(item || "").trim();
    if (!model) return;
    const option = document.createElement("option");
    option.value = model;
    option.textContent = model;
    selectEl.appendChild(option);
  });

  if (previous && options.includes(previous)) {
    selectEl.value = previous;
  }
}

async function loadModelOptions() {
  if (!modelSelect && !asrModelSelect) return;

  try {
    const res = await fetch("/api/models");
    const data = await res.json();
    if (!res.ok) return;

    const textModels = Array.isArray(data?.textModels) ? data.textModels : [];
    const asrModels = Array.isArray(data?.asrModels) ? data.asrModels : [];

    fillSelectOptions(
      modelSelect,
      textModels,
      `Auto (${String(data?.defaultTextModel || "server default")})`
    );
    fillSelectOptions(
      asrModelSelect,
      asrModels,
      `Auto (${String(data?.defaultAsrModel || "server default")})`
    );
  } catch (_err) {
    // Keep defaults when model list fetch fails.
  }
}

function updateModeHint() {
  if (!modeHint) return;
  modeHint.textContent = isInterpretMode()
    ? `Turn-by-turn interpreting: speak one ${getInterpretSourceName().toLowerCase()} sentence, pause, hear ${getInterpretTargetName().toLowerCase()}, then switch.`
    : "Speak in English, the AI will answer automatically, and read it aloud.";
}

function applyModeUi() {
  updateModeHint();
  applyTranscribeUiState();

  if (isInterpretMode()) {
    sendBtn.textContent = "Interpret";
    messageInput.placeholder = `Type or speak ${getInterpretSourceName()}...`;
    autoSpeakToggle.disabled = false;
    if (langSelect) {
      langSelect.disabled = true;
      langSelect.value = getInterpretSourceLang();
    }
    removeLiveInterpretMessage();
    return;
  }

  sendBtn.textContent = "Send";
  messageInput.placeholder = "Type or speak in English...";
  if (langSelect) {
    langSelect.disabled = false;
  }
  autoSpeakToggle.disabled = false;
}

function setMicLevel(level) {
  const clamped = Math.max(0, Math.min(1, level));
  const percent = Math.round(clamped * 100);
  if (micLevelBar) micLevelBar.style.width = `${percent}%`;
  if (micLevelText) micLevelText.textContent = `${percent}%`;
}

function getListeningStatusText() {
  if (isInterpretMode()) {
    if (interpretInputPaused) {
      return "Speaking translation...";
    }
    const source = getInterpretSourceName();
    const target = getInterpretTargetName();
    return useServerTranscribe
      ? `Listening for ${source}, then ${target}... (server transcription mode)`
      : `Listening for ${source}, then ${target}...`;
  }

  return useServerTranscribe
    ? "Listening... (server transcription mode)"
    : "Listening...";
}

function getTranscribeLanguage() {
  if (isInterpretMode()) {
    return getInterpretSourceLang().split("-")[0].toLowerCase();
  }

  const raw = String(langSelect.value || "").trim();
  if (!raw) return "";
  return raw.split("-")[0].toLowerCase();
}

function getInterpretSentenceSilenceMs(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh"
    ? INTERPRET_EN_SENTENCE_SILENCE_MS
    : INTERPRET_ZH_SENTENCE_SILENCE_MS;
}

function getInterpretInterimCommitMs(direction = interpretDirection) {
  return normalizeInterpretDirection(direction) === "en-zh"
    ? INTERPRET_EN_INTERIM_COMMIT_MS
    : INTERPRET_ZH_INTERIM_COMMIT_MS;
}

function arrayBufferToBase64(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const chunkSize = 0x8000;
  let binary = "";

  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }

  return btoa(binary);
}

async function blobToBase64(blob) {
  const arrayBuffer = await blob.arrayBuffer();
  return arrayBufferToBase64(arrayBuffer);
}

function trimRecorderQueue() {
  if (!isInterpretMode()) return;
  if (recorderQueue.length <= RECORDER_QUEUE_MAX_CHUNKS) return;
  recorderQueue = recorderQueue.slice(-RECORDER_QUEUE_MAX_CHUNKS);
}

function clearRecorderFlushTimer() {
  if (recorderFlushTimer) {
    clearTimeout(recorderFlushTimer);
    recorderFlushTimer = null;
  }
}

function scheduleRecorderFlush() {
  clearRecorderFlushTimer();
  recorderFlushTimer = setTimeout(() => {
    flushRecorderQueue();
  }, getInterpretSentenceSilenceMs());
}

function isServerInterpretFollowUp(nextText, direction = interpretDirection) {
  const key = getInterpretQueueKey(nextText, direction);
  if (!key || !lastServerInterpretKey) return false;
  if (Date.now() - lastServerInterpretAt > SERVER_INTERPRET_MERGE_WINDOW_MS) return false;
  return (
    key === lastServerInterpretKey ||
    key.startsWith(lastServerInterpretKey) ||
    lastServerInterpretKey.startsWith(key)
  );
}

function isClientInterpretFollowUp(nextText, direction = interpretDirection) {
  const key = getInterpretQueueKey(nextText, direction);
  if (!key || !activeInterpretMessageKey) return false;
  if (Date.now() - activeInterpretMessageAt > CLIENT_INTERPRET_MERGE_WINDOW_MS) return false;
  return (
    key === activeInterpretMessageKey ||
    key.startsWith(activeInterpretMessageKey) ||
    activeInterpretMessageKey.startsWith(key)
  );
}

function upsertClientInterpretSource(text, direction = interpretDirection) {
  const transcript = normalizeSpokenText(text);
  const normalizedDirection = normalizeInterpretDirection(direction);
  const key = getInterpretQueueKey(transcript, normalizedDirection);
  if (!transcript || !key) return null;

  const isFollowUp = isClientInterpretFollowUp(transcript, normalizedDirection) &&
    normalizedDirection === activeInterpretDirection;
  if (isFollowUp && key.length < activeInterpretMessageKey.length) {
    return activeInterpretSlot;
  }

  if (isFollowUp && activeInterpretEnNode?.isConnected) {
    activeInterpretEnNode.textContent = `${getInterpretSourceLabel(normalizedDirection)}: ${transcript}`;
  } else {
    activeInterpretEnNode = appendMessage(
      "user",
      `${getInterpretSourceLabel(normalizedDirection)}: ${transcript}`
    );
    activeInterpretZhNode = appendMessage("ai", "");
    activeInterpretZhNode.hidden = true;
  }

  activeInterpretMessageKey = key;
  activeInterpretMessageAt = Date.now();
  activeInterpretDirection = normalizedDirection;
  activeInterpretSlot = {
    key,
    direction: normalizedDirection,
    enNode: activeInterpretEnNode,
    zhNode: activeInterpretZhNode
  };
  return activeInterpretSlot;
}

function upsertClientInterpretTranslation(
  sourceText,
  translationText,
  slot = null,
  direction = interpretDirection
) {
  const normalizedDirection = normalizeInterpretDirection(slot?.direction || direction);
  const translation = normalizeSpokenText(translationText);
  if (!translation) return;

  const targetSlot = slot || upsertClientInterpretSource(sourceText, normalizedDirection);
  if (!targetSlot) return;

  if (targetSlot.enNode?.isConnected) {
    targetSlot.enNode.textContent =
      `${getInterpretSourceLabel(normalizedDirection)}: ${normalizeSpokenText(sourceText)}`;
  }

  if (targetSlot.zhNode?.isConnected) {
    targetSlot.zhNode.textContent =
      `${getInterpretTargetLabel(normalizedDirection)}: ${translation}`;
    targetSlot.zhNode.hidden = false;
  } else {
    targetSlot.zhNode = appendMessage(
      "ai",
      `${getInterpretTargetLabel(normalizedDirection)}: ${translation}`
    );
  }

  enqueueChineseSpeech(translation, {
    key: targetSlot.key || getInterpretQueueKey(sourceText, normalizedDirection),
    lang: getInterpretTargetLang(normalizedDirection),
    direction: normalizedDirection
  });
  rememberInterpretationContext(sourceText);
}

function upsertServerInterpretMessages(
  transcriptText,
  translationText,
  correctedText = "",
  direction = interpretDirection
) {
  const transcript = normalizeSpokenText(correctedText || transcriptText);
  if (!transcript) return;

  const normalizedDirection = normalizeInterpretDirection(direction);
  const translation = normalizeSpokenText(translationText);
  const hasTranslation = Boolean(translation);
  const transcriptKey = getInterpretQueueKey(transcript, normalizedDirection);
  if (!transcriptKey) return;

  const isFollowUp = isServerInterpretFollowUp(transcript, normalizedDirection) &&
    normalizedDirection === activeInterpretDirection;
  if (isFollowUp && transcriptKey.length < lastServerInterpretKey.length) {
    return;
  }
  const speechKey = isFollowUp && lastServerInterpretKey
    ? lastServerInterpretKey
    : transcriptKey;

  if (isFollowUp) {
    if (lastServerInterpretEnNode?.isConnected) {
      lastServerInterpretEnNode.textContent =
        `${getInterpretSourceLabel(normalizedDirection)}: ${transcript}`;
    } else {
      lastServerInterpretEnNode = appendMessage(
        "user",
        `${getInterpretSourceLabel(normalizedDirection)}: ${transcript}`
      );
    }

    if (lastServerInterpretZhNode?.isConnected) {
      if (hasTranslation) {
        lastServerInterpretZhNode.textContent =
          `${getInterpretTargetLabel(normalizedDirection)}: ${translation}`;
      }
    } else {
      lastServerInterpretZhNode = appendMessage(
        "ai",
        `${getInterpretTargetLabel(normalizedDirection)}: ${translation || "(empty)"}`
      );
    }
  } else {
    lastServerInterpretEnNode = appendMessage(
      "user",
      `${getInterpretSourceLabel(normalizedDirection)}: ${transcript}`
    );
    lastServerInterpretZhNode = appendMessage(
      "ai",
      `${getInterpretTargetLabel(normalizedDirection)}: ${translation || "(empty)"}`
    );
  }

  lastServerInterpretKey = transcriptKey;
  lastServerInterpretAt = Date.now();
  activeInterpretDirection = normalizedDirection;

  if (hasTranslation) {
    enqueueChineseSpeech(translation, {
      key: speechKey,
      lang: getInterpretTargetLang(normalizedDirection),
      direction: normalizedDirection
    });
    rememberInterpretationContext(transcript);
  }
}

function getRecorderMimeType() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4"
  ];

  if (typeof MediaRecorder === "undefined") return "";

  for (const type of candidates) {
    if (MediaRecorder.isTypeSupported(type)) {
      return type;
    }
  }

  return "";
}

function stopMicMeter() {
  if (meterRaf) {
    cancelAnimationFrame(meterRaf);
    meterRaf = 0;
  }

  if (meterSource) {
    try {
      meterSource.disconnect();
    } catch (_err) {
      // Ignore disconnect errors.
    }
    meterSource = null;
  }

  if (meterStream) {
    meterStream.getTracks().forEach((track) => track.stop());
    meterStream = null;
  }

  if (meterAudioContext) {
    meterAudioContext.close().catch(() => {});
    meterAudioContext = null;
  }

  meterAnalyser = null;
  meterDataArray = null;
  meterSmoothed = 0;
  setMicLevel(0);
}

function updateMicMeterLoop() {
  if (!meterAnalyser || !meterDataArray) {
    setMicLevel(0);
    return;
  }

  meterAnalyser.getByteFrequencyData(meterDataArray);

  let energy = 0;
  for (let i = 0; i < meterDataArray.length; i += 1) {
    energy += meterDataArray[i];
  }

  const avg = energy / (meterDataArray.length * 255);
  const boosted = Math.min(1, avg * 2.8);
  meterSmoothed = meterSmoothed * 0.72 + boosted * 0.28;
  const visible = meterSmoothed < 0.01 ? 0 : meterSmoothed;
  setMicLevel(visible);

  if (visible > maxVolumeSinceLastCommit) {
    maxVolumeSinceLastCommit = visible;
  }

  meterRaf = requestAnimationFrame(updateMicMeterLoop);
}

async function startMicMeter() {
  if (!AudioContextClass || !navigator.mediaDevices?.getUserMedia) {
    return false;
  }

  if (meterStream && meterAnalyser) {
    if (!meterRaf) updateMicMeterLoop();
    return true;
  }

  try {
    meterStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });

    meterAudioContext = new AudioContextClass();
    if (meterAudioContext.state === "suspended") {
      await meterAudioContext.resume();
    }

    meterSource = meterAudioContext.createMediaStreamSource(meterStream);
    meterAnalyser = meterAudioContext.createAnalyser();
    meterAnalyser.fftSize = 2048;
    meterAnalyser.smoothingTimeConstant = 0.65;
    meterSource.connect(meterAnalyser);
    meterDataArray = new Uint8Array(meterAnalyser.frequencyBinCount);
    updateMicMeterLoop();

    micPermissionChecked = true;
    return true;
  } catch (_err) {
    stopMicMeter();
    return false;
  }
}

function dispatchTranscript(rawText) {
  const text = String(rawText || "").replace(/\s+/g, " ").trim();
  if (!text) return;

  const now = Date.now();
  if (text === lastDispatchText && now - lastDispatchAt < 3000) {
    return;
  }
  if (
    lastDispatchText &&
    now - lastDispatchAt < 5000 &&
    (normalizeCompareText(lastDispatchText).startsWith(normalizeCompareText(text)) ||
      normalizeCompareText(text).startsWith(normalizeCompareText(lastDispatchText)))
  ) {
    return;
  }

  lastDispatchText = text;
  lastDispatchAt = now;
  messageInput.value = text;
  if (isInterpretMode()) {
    enqueueInterpretation(text, interpretDirection);
  } else {
    sendChatMessage(text);
  }
}

function speak(text, options = {}) {
  if (!("speechSynthesis" in window) || !autoSpeakToggle.checked) return;
  const content = String(text || "").trim();
  if (!content) return;

  const lang = options.lang || "en-US";
  const rate = Number(options.rate || 1);
  const interrupt = options.interrupt !== false;

  if (interrupt || (!window.speechSynthesis.speaking && !window.speechSynthesis.pending)) {
    window.speechSynthesis.cancel();
  }

  const utterance = new SpeechSynthesisUtterance(content);
  utterance.lang = lang;
  utterance.rate = Number(options.rate || getSpeechRate(lang) || rate);
  utterance.pitch = Number(options.pitch || getSpeechPitch(lang) || 1);

  const matchedVoice = chooseSpeechVoice(lang);
  if (matchedVoice) {
    utterance.voice = matchedVoice;
  }

  window.speechSynthesis.speak(utterance);
}

function speakChinese(text, interrupt = true) {
  speak(text, { lang: "zh-CN", rate: getSpeechRate("zh-CN"), interrupt });
}

function clearZhSpeechWatchdog() {
  if (!zhSpeechWatchdogTimer) return;
  clearTimeout(zhSpeechWatchdogTimer);
  zhSpeechWatchdogTimer = null;
}

function getZhSpeechWatchdogTimeout(text) {
  const length = normalizeSpokenText(text).length;
  const estimatedMs = containsCjk(text)
    ? Math.round((length / 4) * 1000)
    : Math.round((Math.max(1, getWordCount(text)) / 2.2) * 1000);
  return Math.min(
    ZH_SPEECH_MAX_MS,
    Math.max(3200, estimatedMs + ZH_SPEECH_STUCK_EXTRA_MS)
  );
}

function createZhSpeechItem(text, retries = 0, key = "", lang = "zh-CN", direction = "") {
  return {
    text: normalizeSpokenText(text),
    retries: Number(retries || 0),
    key: String(key || "").trim(),
    lang: String(lang || "zh-CN").trim(),
    direction: normalizeInterpretDirection(direction)
  };
}

function normalizeZhSpeechItem(item) {
  if (typeof item === "string") return createZhSpeechItem(item);
  return createZhSpeechItem(
    item?.text,
    item?.retries,
    item?.key,
    item?.lang,
    item?.direction
  );
}

function pauseInterpretInputForSpeech() {
  if (!isInterpretMode() || interpretInputPaused) return;
  interpretInputPaused = true;
  setStatus(getListeningStatusText());

  if (useServerTranscribe) {
    stopRecorderFallback();
    return;
  }

  if (recognition && isListening) {
    try {
      recognition.stop();
    } catch (_err) {
      // Ignore stop errors.
    }
  }
}

function resumeInterpretInputAfterSpeech(directionToHear) {
  if (!isInterpretMode()) return;
  setInterpretDirection(directionToHear, { updateUi: true });
  interpretInputPaused = false;
  latestInterim = "";
  interpretDraftFinal = "";
  clearInterpretCommitTimer();
  clearRecorderFlushTimer();
  recorderQueue = [];
  messageInput.value = "";

  if (!shouldKeepListening || manualStop) {
    setStatus("Ready.");
    return;
  }

  setStatus(getListeningStatusText());
  if (useServerTranscribe) {
    startRecorderFallback();
    return;
  }

  scheduleRestart(250);
}

function getVoiceOptionValue(voice) {
  return `${voice.name}||${voice.lang}`;
}

function getPreferredVoiceSelect(lang) {
  const langPrefix = String(lang || "").split("-")[0].toLowerCase();
  return langPrefix === "zh" ? zhVoiceSelect : enVoiceSelect;
}

function getNaturalVoiceScore(voice, lang) {
  const name = String(voice?.name || "").toLowerCase();
  const voiceLang = String(voice?.lang || "").toLowerCase();
  const langPrefix = String(lang || "").split("-")[0].toLowerCase();
  if (!voiceLang.startsWith(langPrefix)) return -1000;

  let score = 0;
  if (voice.localService) score += 8;
  if (name.includes("natural")) score += 35;
  if (name.includes("online")) score += 28;
  if (name.includes("neural")) score += 28;
  if (name.includes("microsoft")) score += 12;
  if (name.includes("edge")) score += 12;

  if (langPrefix === "zh") {
    if (voiceLang.includes("zh-cn")) score += 14;
    if (name.includes("xiaoxiao")) score += 32;
    if (name.includes("xiaoyi")) score += 26;
    if (name.includes("yunxi")) score += 22;
    if (name.includes("xiaobei")) score += 18;
    if (name.includes("huihui")) score += 10;
    if (name.includes("kangkang")) score -= 8;
  } else if (langPrefix === "en") {
    if (voiceLang.includes("en-us")) score += 12;
    if (name.includes("aria")) score += 30;
    if (name.includes("jenny")) score += 26;
    if (name.includes("guy")) score += 22;
    if (name.includes("ana")) score += 18;
    if (name.includes("david")) score -= 6;
    if (name.includes("zira")) score -= 6;
  }

  return score;
}

function chooseSpeechVoice(lang) {
  if (!("speechSynthesis" in window)) return null;
  const voices = window.speechSynthesis.getVoices();
  const selectedValue = String(getPreferredVoiceSelect(lang)?.value || "");
  if (selectedValue) {
    const selectedVoice = voices.find((voice) => getVoiceOptionValue(voice) === selectedValue);
    if (selectedVoice) return selectedVoice;
  }

  const langPrefix = String(lang || "").split("-")[0].toLowerCase();
  return voices
    .filter((voice) => String(voice.lang || "").toLowerCase().startsWith(langPrefix))
    .sort((a, b) => getNaturalVoiceScore(b, lang) - getNaturalVoiceScore(a, lang))[0] || null;
}

function getSpeechRate(lang) {
  return String(lang || "").toLowerCase().startsWith("zh") ? 1.04 : 0.96;
}

function getSpeechPitch(lang) {
  return String(lang || "").toLowerCase().startsWith("zh") ? 1.03 : 1;
}

function fillVoiceSelect(selectEl, lang, label) {
  if (!selectEl || !("speechSynthesis" in window)) return;

  const previous = String(selectEl.value || "");
  const voices = window.speechSynthesis
    .getVoices()
    .filter((voice) =>
      String(voice.lang || "")
        .toLowerCase()
        .startsWith(String(lang || "").split("-")[0].toLowerCase())
    )
    .sort((a, b) => getNaturalVoiceScore(b, lang) - getNaturalVoiceScore(a, lang));

  selectEl.innerHTML = "";
  const autoOption = document.createElement("option");
  autoOption.value = "";
  autoOption.textContent = `Auto natural ${label}`;
  selectEl.appendChild(autoOption);

  voices.forEach((voice) => {
    const option = document.createElement("option");
    option.value = getVoiceOptionValue(voice);
    option.textContent = `${voice.name} (${voice.lang})`;
    selectEl.appendChild(option);
  });

  if (previous && voices.some((voice) => getVoiceOptionValue(voice) === previous)) {
    selectEl.value = previous;
  }
}

function stopChineseSpeechQueue() {
  clearZhSpeechWatchdog();
  zhSpeechQueue = [];
  zhSpeechRunning = false;
  zhSpeechUtterance = null;
  interpretInputPaused = false;
  if ("speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

function advanceInterpretTurnAfterSilentOutput(direction) {
  if (!isInterpretMode()) return;
  const nextDirection = getOppositeInterpretDirection(direction);
  setInterpretDirection(nextDirection, { updateUi: true });
  setStatus(shouldKeepListening ? getListeningStatusText() : "Ready.");
}

function flushChineseSpeechQueue() {
  if (!("speechSynthesis" in window) || !autoSpeakToggle.checked) return;
  if (zhSpeechRunning) return;

  const nextItem = normalizeZhSpeechItem(zhSpeechQueue.shift());
  const nextText = nextItem.text;
  if (!nextText) return;

  pauseInterpretInputForSpeech();
  zhSpeechRunning = true;
  const utterance = new SpeechSynthesisUtterance(nextText);
  utterance.lang = nextItem.lang || "zh-CN";
  utterance.rate = getSpeechRate(utterance.lang);
  utterance.pitch = getSpeechPitch(utterance.lang);

  const matchedVoice = chooseSpeechVoice(utterance.lang);
  if (matchedVoice) {
    utterance.voice = matchedVoice;
  }

  let settled = false;
  let started = false;
  let retryAfterWatchdog = false;
  const finishSpeech = (shouldRetry = false) => {
    if (settled) return;
    settled = true;
    clearZhSpeechWatchdog();
    if (zhSpeechUtterance === utterance) {
      zhSpeechUtterance = null;
    }
    zhSpeechRunning = false;
    if (shouldRetry && nextItem.retries < 2) {
      zhSpeechQueue.unshift(
        createZhSpeechItem(
          nextText,
          nextItem.retries + 1,
          nextItem.key,
          nextItem.lang,
          nextItem.direction
        )
      );
    }
    if (zhSpeechQueue.length > 0) {
      flushChineseSpeechQueue();
      return;
    }
    if (isInterpretMode()) {
      resumeInterpretInputAfterSpeech(getOppositeInterpretDirection(nextItem.direction));
    }
  };

  utterance.onstart = () => {
    started = true;
  };

  utterance.onend = () => {
    finishSpeech(false);
  };

  utterance.onerror = (event) => {
    const error = String(event?.error || "");
    finishSpeech(
      retryAfterWatchdog ||
        (!started && error !== "canceled" && error !== "interrupted")
    );
  };

  zhSpeechUtterance = utterance;
  clearZhSpeechWatchdog();
  zhSpeechWatchdogTimer = setTimeout(() => {
    if (!zhSpeechRunning || zhSpeechUtterance !== utterance) return;
    retryAfterWatchdog = !started;
    try {
      window.speechSynthesis.cancel();
    } catch (_err) {
      // Ignore cancellation errors during watchdog recovery.
    }
    finishSpeech(!started);
  }, getZhSpeechWatchdogTimeout(nextText));
  try {
    window.speechSynthesis.resume();
  } catch (_err) {
    // Some browsers throw if resume is called before the engine is ready.
  }
  window.speechSynthesis.speak(utterance);
}

function enqueueChineseSpeech(text, options = {}) {
  const content = normalizeSpokenText(text);
  if (!content) return;
  const itemDirection = normalizeInterpretDirection(options.direction || interpretDirection);
  if (!("speechSynthesis" in window) || !autoSpeakToggle.checked) {
    advanceInterpretTurnAfterSilentOutput(itemDirection);
    return;
  }
  const key = String(options.key || getInterpretKey(content) || "").trim();
  const item = createZhSpeechItem(
    content,
    0,
    key,
    options.lang || "zh-CN",
    itemDirection
  );

  if (key) {
    const existingIndex = zhSpeechQueue.findIndex(
      (queuedItem) => normalizeZhSpeechItem(queuedItem).key === key
    );
    if (existingIndex >= 0) {
      zhSpeechQueue[existingIndex] = item;
      flushChineseSpeechQueue();
      return;
    }
  }

  if (zhSpeechQueue.some((queuedItem) => normalizeZhSpeechItem(queuedItem).text === content)) {
    return;
  }

  zhSpeechQueue.push(item);
  flushChineseSpeechQueue();
}

function warmupSpeechVoices() {
  if (!("speechSynthesis" in window)) return;
  window.speechSynthesis.getVoices();
  fillVoiceSelect(zhVoiceSelect, "zh-CN", "Chinese");
  fillVoiceSelect(enVoiceSelect, "en-US", "English");
}

function removeLiveInterpretMessage() {
  clearTimeout(liveInterpretTimer);
  liveInterpretTimer = null;
  if (liveInterpretAbortController) {
    liveInterpretAbortController.abort();
    liveInterpretAbortController = null;
  }
  liveInterpretInFlight = false;
  liveInterpretInput = "";
  liveInterpretSource = "";
  liveInterpretTranslatedText = "";
  liveInterpretTranslatedZh = "";
  lastInterpretErrorAt = 0;

  if (liveInterpretMessage?.parentNode) {
    liveInterpretMessage.parentNode.removeChild(liveInterpretMessage);
  }
  liveInterpretMessage = null;
}

async function requestInterpretation(text, options = {}) {
  let lastError = null;
  const model = getSelectedModel();
  const context = getInterpretationContext(text);
  const direction = normalizeInterpretDirection(options.direction || interpretDirection);

  for (let attempt = 0; attempt < 2; attempt += 1) {
    const res = await fetch("/api/interpret", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model, context, direction }),
      signal: options.signal
    });

    const data = await res.json();
    const translation = normalizeSpokenText(data.translation);
    const correctedText = normalizeSpokenText(data.correctedText || text);

    if (res.ok && translation) {
      return { correctedText, translation, direction };
    }

    const errMessage = String(
      data.error || (translation ? "" : "Empty text response from model.")
    ).trim();
    const isRetryableEmpty =
      !translation ||
      errMessage.toLowerCase().includes("empty text response from model");

    if (!isRetryableEmpty || attempt > 0) {
      throw new Error(errMessage || "Interpretation failed");
    }

    lastError = new Error(errMessage || "Interpretation failed");
  }

  throw lastError || new Error("Interpretation failed");
}

async function runLiveInterpret() {
  if (!isInterpretMode()) return;
  if (liveInterpretInFlight) return;

  const text = String(liveInterpretInput || "").trim();
  if (!text || text === liveInterpretSource) return;

  liveInterpretInFlight = true;
  const controller = new AbortController();
  liveInterpretAbortController = controller;

  try {
    const result = await requestInterpretation(text, {
      signal: controller.signal,
      direction: interpretDirection
    });
    const translation = result.translation;
    const correctedText = result.correctedText || text;
    if (!isInterpretMode()) return;

    if (!liveInterpretMessage) {
      liveInterpretMessage = document.createElement("div");
      liveInterpretMessage.className = "msg ai live";
      chatEl.appendChild(liveInterpretMessage);
    }

    liveInterpretMessage.textContent =
      `${getInterpretTargetLabel(result.direction)}(preview): ${translation || "..."}`;
    liveInterpretSource = text;
    liveInterpretTranslatedText = correctedText;
    liveInterpretTranslatedZh = translation || "";
    chatEl.scrollTop = chatEl.scrollHeight;
  } catch (err) {
    if (err?.name !== "AbortError") {
      const now = Date.now();
      if (now - lastInterpretErrorAt > 1800) {
        setStatus("Interpreting... (network/model retrying)");
        lastInterpretErrorAt = now;
      }
    }
  } finally {
    if (liveInterpretAbortController === controller) {
      liveInterpretAbortController = null;
    }
    liveInterpretInFlight = false;
    if (
      isInterpretMode() &&
      liveInterpretInput &&
      liveInterpretInput !== liveInterpretSource
    ) {
      runLiveInterpret();
    }
  }
}

function queueLiveInterpret(text) {
  void text;
  removeLiveInterpretMessage();
}

function commitChatDraft(force = false) {
  const text = normalizeSpokenText(chatDraftText);
  if (!text) return;

  if (!shouldCommitChatText(text, { forceSoftCommit: force })) {
    if (force && shouldForceFlushText(text)) {
      chatDraftText = "";
      clearChatCommitTimer();
      dispatchTranscript(text);
      return;
    }
    if (!force) return;
    scheduleChatCommit();
    return;
  }

  chatDraftText = "";
  clearChatCommitTimer();
  dispatchTranscript(text);
}

function scheduleChatCommit() {
  clearChatCommitTimer();
  chatCommitTimer = setTimeout(() => {
    commitChatDraft(false);
  }, CHAT_SENTENCE_SILENCE_MS);
}

function appendChatRecognitionChunk(rawText, options = {}) {
  const text = normalizeSpokenText(rawText);
  if (!text) return;

  chatDraftText = mergeCurrentSentenceDraft(chatDraftText, text);
  messageInput.value = chatDraftText;

  if (shouldCommitChatText(chatDraftText, { forceSoftCommit: options.forceCommit })) {
    commitChatDraft(options.forceCommit);
    return;
  }

  scheduleChatCommit();
}

function commitInterpretDraft(force = false) {
  const text = normalizeSpokenText(interpretDraftFinal);
  if (!text) {
    maxVolumeSinceLastCommit = 0;
    return;
  }
  if (interpretDirection === "en-zh" && isLikelyNoiseTranscript(text)) {
    interpretDraftFinal = "";
    clearInterpretCommitTimer();
    maxVolumeSinceLastCommit = 0;
    removeLiveInterpretMessage();
    return;
  }

  if (!shouldCommitInterpretText(text, { forceSoftCommit: force })) {
    if (force && shouldForceFlushText(text)) {
      markRecognitionCommitted(text);
      interpretDraftFinal = "";
      clearInterpretCommitTimer();
      maxVolumeSinceLastCommit = 0;
      enqueueInterpretation(text, interpretDirection);
      return;
    }
    if (!force) return;
    return;
  }

  markRecognitionCommitted(text);
  interpretDraftFinal = "";
  clearInterpretCommitTimer();
  maxVolumeSinceLastCommit = 0;
  enqueueInterpretation(text, interpretDirection);
}

function scheduleInterpretCommit() {
  clearInterpretCommitTimer();
  interpretCommitTimer = setTimeout(() => {
    commitInterpretDraft(true);
  }, getInterpretSentenceSilenceMs());
}

function appendInterpretFinalChunk(rawText, options = {}) {
  if (interpretInputPaused) return;
  const text = normalizeSpokenText(rawText);
  if (!text) return;
  if (interpretDirection === "en-zh" && isLikelyNoiseTranscript(text)) {
    removeLiveInterpretMessage();
    return;
  }
  if (!hasSpeechEnergy() && !interpretDraftFinal) return;

  interpretDraftFinal = mergeCurrentSentenceDraft(interpretDraftFinal, text);
  messageInput.value = interpretDraftFinal;

  const shouldCommitNow =
    shouldCommitInterpretText(interpretDraftFinal, {
      forceSoftCommit: options.forceCommit
    });

  if (shouldCommitNow) {
    commitInterpretDraft(options.forceCommit);
    return;
  }

  scheduleInterpretCommit();
}

function enqueueInterpretation(rawText, direction = interpretDirection) {
  const text = String(rawText || "").replace(/\s+/g, " ").trim();
  if (!text) return;

  const normalizedDirection = normalizeInterpretDirection(direction);
  if (normalizedDirection === "en-zh" && isLikelyNoiseTranscript(text)) return;
  const key = getInterpretQueueKey(text, normalizedDirection);
  const now = Date.now();
  if (!key) return;

  if (key === lastQueuedInterpretKey && now - lastQueuedInterpretAt < 8000) {
    return;
  }

  if (key === lastCompletedInterpretKey && now - lastCompletedInterpretAt < 12000) {
    return;
  }

  if (
    normalizedDirection === activeInterpretDirection &&
    isLikelySameInterpretation(text, activeInterpretText)
  ) {
    if (key.length > activeInterpretKey.length) {
      pendingActiveExtension = { text, direction: normalizedDirection };
      if (isInterpretMode()) {
        upsertClientInterpretSource(text, normalizedDirection);
      }
    }
    return;
  }

  const lastQueuedItem = normalizeInterpretQueueItem(
    interpretQueue[interpretQueue.length - 1] || null
  );
  const lastQueuedText = lastQueuedItem.text || "";
  if (
    normalizedDirection === lastQueuedItem.direction &&
    isLikelySameInterpretation(text, lastQueuedText)
  ) {
    if (key.length > getInterpretQueueKey(lastQueuedText, lastQueuedItem.direction).length) {
      interpretQueue[interpretQueue.length - 1] = {
        text,
        direction: normalizedDirection
      };
      lastQueuedInterpretKey = key;
      lastQueuedInterpretAt = now;
      pendingActiveExtension = null;
    }
    processInterpretQueue();
    return;
  }

  if (interpretQueue.length > 0) {
    const updatedQueue = [];
    let replaced = false;

    for (const queuedItem of interpretQueue.map(normalizeInterpretQueueItem)) {
      const queuedText = queuedItem.text;
      if (
        normalizedDirection === queuedItem.direction &&
        isLikelySameInterpretation(text, queuedText)
      ) {
        if (!replaced) {
          updatedQueue.push(
            key.length >= getInterpretQueueKey(queuedText, queuedItem.direction).length
              ? { text, direction: normalizedDirection }
              : queuedItem
          );
          replaced = true;
        }
      } else {
        updatedQueue.push(queuedItem);
      }
    }

    if (replaced) {
      interpretQueue = updatedQueue;
      lastQueuedInterpretKey = key;
      lastQueuedInterpretAt = now;
      processInterpretQueue();
      return;
    }
  }

  interpretQueue.push({ text, direction: normalizedDirection });
  lastQueuedInterpretKey = key;
  lastQueuedInterpretAt = now;

  if (interpretQueue.length > 8) {
    interpretQueue = interpretQueue.slice(-8);
  }

  processInterpretQueue();
}

async function processInterpretQueue() {
  if (interpretBusy || !interpretQueue.length) return;
  interpretBusy = true;

  const currentItem = normalizeInterpretQueueItem(interpretQueue.shift());
  const text = currentItem.text;
  const direction = currentItem.direction;
  if (!text) {
    interpretBusy = false;
    processInterpretQueue();
    return;
  }
  activeInterpretText = text;
  activeInterpretKey = getInterpretQueueKey(text, direction);
  activeInterpretDirection = direction;
  let interpretSlot = null;
  if (isInterpretMode()) {
    interpretSlot = upsertClientInterpretSource(text, direction);
  }
  messageInput.value = "";
  setStatus(`Interpreting ${getInterpretSourceName(direction)} to ${getInterpretTargetName(direction)}...`);

  try {
    const liveTranslation = getLiveMatchedTranslation(text);
    const result = liveTranslation
      ? { correctedText: text, translation: liveTranslation, direction }
      : await requestInterpretation(text, { direction });
    const correctedText = result.correctedText || text;
    const translation = result.translation;
    const pendingItem = normalizeInterpretQueueItem(pendingActiveExtension);
    const hasNewerExtension =
      pendingItem.text &&
      pendingItem.direction === direction &&
      isLikelySameInterpretation(pendingItem.text, text) &&
      getInterpretQueueKey(pendingItem.text, direction).length >
        getInterpretQueueKey(text, direction).length;

    removeLiveInterpretMessage();
    if (isInterpretMode() && !hasNewerExtension) {
      upsertClientInterpretTranslation(
        correctedText,
        translation,
        interpretSlot,
        direction
      );
      setStatus(shouldKeepListening ? getListeningStatusText() : "Ready.");
    }
  } catch (err) {
    if (isInterpretMode()) {
      appendMessage("ai", `口译错误: ${err.message}`);
      setStatus("Interpretation failed. Check your API key or network.");
    }
  } finally {
    lastCompletedInterpretKey = getInterpretQueueKey(text, direction);
    lastCompletedInterpretAt = Date.now();
    if (activeInterpretKey === lastCompletedInterpretKey) {
      activeInterpretText = "";
      activeInterpretKey = "";
      activeInterpretDirection = "";
    }
    interpretBusy = false;
    if (pendingActiveExtension) {
      const nextItem = normalizeInterpretQueueItem(pendingActiveExtension);
      pendingActiveExtension = null;
      enqueueInterpretation(nextItem.text, nextItem.direction);
    }
    if (interpretQueue.length > 0) {
      processInterpretQueue();
    } else {
      messageInput.focus();
    }
  }
}

async function sendChatMessage(customText) {
  const text = (customText ?? messageInput.value).trim();
  if (!text) return;

  appendMessage("user", `You: ${text}`);
  messageInput.value = "";
  setStatus("Thinking...");
  sendBtn.disabled = true;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, model: getSelectedModel() })
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Request failed");

    appendMessage("ai", `AI: ${data.reply}`);
    speak(data.reply);
    setStatus(shouldKeepListening ? getListeningStatusText() : "Ready.");
  } catch (err) {
    appendMessage("ai", `AI Error: ${err.message}`);
    setStatus("Error. Check your API key or network.");
  } finally {
    sendBtn.disabled = false;
    messageInput.focus();
  }
}

function sendMessage(customText) {
  const text = (customText ?? messageInput.value).trim();
  if (!text) return;

  if (isInterpretMode()) {
    enqueueInterpretation(text, interpretDirection);
    return;
  }

  sendChatMessage(text);
}

async function ensureMicPermission() {
  if (micPermissionChecked) return true;
  if (!navigator.mediaDevices?.getUserMedia) return true;

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((track) => track.stop());
    micPermissionChecked = true;
    return true;
  } catch (_err) {
    setStatus("Microphone permission denied. Please allow mic for localhost.");
    return false;
  }
}

function scheduleRestart(delayMs = 400) {
  clearTimeout(restartTimer);
  if (
    !shouldKeepListening ||
    manualStop ||
    useServerTranscribe ||
    interpretInputPaused
  ) {
    return;
  }

  restartTimer = setTimeout(() => {
    startListening();
  }, delayMs);
}

function stopRecorderFallback() {
  clearRecorderFlushTimer();
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    try {
      mediaRecorder.stop();
    } catch (_err) {
      // Ignore stop errors.
    }
  }

  mediaRecorder = null;
  transcribeBusy = false;
  recorderQueue = [];
  clearServerInterpretState();

  if (recorderStream) {
    recorderStream.getTracks().forEach((track) => track.stop());
    recorderStream = null;
  }
}

async function flushRecorderQueue() {
  if (
    transcribeBusy ||
    !recorderQueue.length ||
    !shouldKeepListening ||
    interpretInputPaused
  ) {
    return;
  }

  clearRecorderFlushTimer();
  trimRecorderQueue();

  let blob = recorderQueue.shift();
  if (isInterpretMode()) {
    const parts = [blob];
    while (recorderQueue.length > 0) {
      const nextBlob = recorderQueue.shift();
      if (nextBlob) parts.push(nextBlob);
    }
    blob = new Blob(parts, { type: blob.type || "audio/webm" });
  }

  if (!blob) return;

  transcribeBusy = true;
  try {
    const audioBase64 = await blobToBase64(blob);
    const endpoint = isInterpretMode() ? "/api/audio-interpret" : "/api/transcribe";
    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        audioBase64,
        mimeType: blob.type || "audio/webm",
        language: getTranscribeLanguage(),
        model: getSelectedModel(),
        asrModel: getSelectedAsrModel(),
        context: getInterpretationContext(),
        direction: interpretDirection
      })
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Transcription failed.");

    const transcript = String(data.transcript || "").trim();
    if (transcript) {
      if (
        isInterpretMode() &&
        interpretDirection === "en-zh" &&
        isLikelyNoiseTranscript(transcript)
      ) {
        setStatus(shouldKeepListening ? getListeningStatusText() : "Ready.");
        return;
      }
      noSpeechStreak = 0;
      if (isInterpretMode()) {
        const translation = String(data.translation || "").trim();
        const correctedText = String(data.correctedText || transcript).trim();
        const direction = normalizeInterpretDirection(data.direction || interpretDirection);
        removeLiveInterpretMessage();
        upsertServerInterpretMessages(transcript, translation, correctedText, direction);
        setStatus(shouldKeepListening ? getListeningStatusText() : "Ready.");
      } else {
        dispatchTranscript(transcript);
      }
    } else if (shouldKeepListening) {
      setStatus(getListeningStatusText());
    }
  } catch (err) {
    if (shouldKeepListening) {
      setStatus(`Transcribe error: ${err.message}`);
    }
  } finally {
    transcribeBusy = false;
    if (shouldKeepListening && recorderQueue.length > 0 && !interpretInputPaused) {
      flushRecorderQueue();
    }
  }
}

async function startRecorderFallback() {
  if (!supportsRecorderFallback) return false;
  if (mediaRecorder && mediaRecorder.state !== "inactive") return true;

  try {
    recorderStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true
      }
    });

    const mimeType = getRecorderMimeType();
    mediaRecorder = mimeType
      ? new MediaRecorder(recorderStream, { mimeType })
      : new MediaRecorder(recorderStream);

    mediaRecorder.ondataavailable = (event) => {
      if (!event.data || event.data.size < 1200) return;
      if (!shouldAcceptRecorderChunk()) return;
      recorderQueue.push(event.data);
      trimRecorderQueue();
      if (isInterpretMode()) {
        scheduleRecorderFlush();
      } else {
        flushRecorderQueue();
      }
    };

    mediaRecorder.onerror = () => {
      setStatus("Recorder error. Check microphone privacy settings.");
    };

    mediaRecorder.start(RECORDER_TIMESLICE_MS);
    setMicButtonState(true);
    setStatus(getListeningStatusText());
    return true;
  } catch (_err) {
    stopRecorderFallback();
    return false;
  }
}

async function enableServerTranscribeMode(reasonText) {
  if (!supportsRecorderFallback) return false;
  if (useServerTranscribe) return true;

  useServerTranscribe = true;
  clearTimeout(restartTimer);

  if (recognition && isListening) {
    try {
      recognition.stop();
    } catch (_err) {
      // Ignore stop errors.
    }
  }

  const ok = await startRecorderFallback();
  if (!ok) {
    useServerTranscribe = false;
    setStatus("Unable to open recorder stream. Check microphone availability.");
    return false;
  }

  if (reasonText) {
    setStatus(reasonText);
  }

  return true;
}

function startListening() {
  if (interpretInputPaused) return;
  if (useServerTranscribe) {
    startRecorderFallback();
    return;
  }

  if (!recognition || isListening || manualStop) return;

  try {
    syncRecognitionLanguage();
    recognition.start();
  } catch (_err) {
    // Ignore InvalidStateError for duplicate starts.
  }
}

function stopListening() {
  clearTimeout(restartTimer);
  clearRecorderFlushTimer();
  shouldKeepListening = false;
  manualStop = true;
  noSpeechStreak = 0;
  clearRecognitionCommitted();
  interpretInputPaused = false;
  maxVolumeSinceLastCommit = 0;
  clearInterpretBufferState();
  interpretBusy = false;
  interpretDraftFinal = "";
  clearInterpretCommitTimer();
  chatDraftText = "";
  clearChatCommitTimer();
  removeLiveInterpretMessage();
  stopChineseSpeechQueue();

  if (recognition) {
    try {
      recognition.stop();
    } catch (_err) {
      // Ignore stop errors.
    }
  }

  stopRecorderFallback();
  useServerTranscribe = false;
  isListening = false;
  setMicButtonState(false);
  setStatus("Ready.");
  stopMicMeter();
}

function createRecognition() {
  if (!SpeechRecognition) return null;

  const instance = new SpeechRecognition();
  instance.lang = getRecognitionLanguage() || "en-US";
  instance.continuous = true;
  instance.interimResults = true;
  instance.maxAlternatives = 1;

  instance.onstart = () => {
    syncRecognitionLanguage();
    isListening = true;
    noSpeechStreak = 0;
    latestInterim = "";
    clearRecognitionCommitted();
    setMicButtonState(true);
    setStatus(getListeningStatusText());
  };

  instance.onresult = (event) => {
    if (interpretInputPaused) return;
    noSpeechStreak = 0;
    const finalParts = [];
    const interimParts = [];

    for (let i = event.resultIndex; i < event.results.length; i += 1) {
      const result = event.results[i];
      if (!result || !result[0]) continue;
      if (result.isFinal) {
        finalParts.push(result[0].transcript);
      } else {
        interimParts.push(result[0].transcript);
      }
    }

    const finalTranscript = mergeRecognitionChunk(finalParts.join(" ").trim());
    const interimTranscript = mergeRecognitionChunk(interimParts.join(" ").trim());
    clearTimeout(interimStableTimer);

    if (finalTranscript) {
      latestInterim = "";
      if (isInterpretMode()) {
        appendInterpretFinalChunk(finalTranscript, {
          forceCommit: false
        });
      } else {
        appendChatRecognitionChunk(finalTranscript, {
          forceCommit: true
        });
      }
      return;
    }

    if (interimTranscript) {
      latestInterim = interimTranscript;
      messageInput.value = interimTranscript;
      setStatus(
        isInterpretMode()
          ? `Hearing ${getInterpretSourceName()}: ${interimTranscript}`
          : `Hearing: ${interimTranscript}`
      );

      // Chrome speech recognition bug workaround: Force a final commit if 
      // the engine hangs with an interim result without firing isFinal.
      interimStableTimer = setTimeout(() => {
        if (latestInterim && isListening) {
          const textToCommit = latestInterim;
          latestInterim = "";
          if (isInterpretMode()) {
            appendInterpretFinalChunk(textToCommit, { forceCommit: false });
          } else {
            appendChatRecognitionChunk(textToCommit, { forceCommit: true });
          }
        }
      }, isInterpretMode() ? getInterpretInterimCommitMs() : getInterimCommitDelay(interimTranscript));
    }
  };

  instance.onerror = (event) => {
    const code = event.error;

    if (code === "not-allowed" || code === "service-not-allowed") {
      shouldKeepListening = false;
      manualStop = true;
      setStatus("Mic permission denied. Allow microphone in browser settings.");
      setMicButtonState(false);
      stopMicMeter();
      return;
    }

    if (code === "no-speech") {
      setStatus("Listening... (waiting for speech)");
      return;
    }

    if (code === "network") {
      setStatus("Speech network hiccup. Auto-reconnecting...");
      return;
    }

    if (code === "aborted") {
      return;
    }

    setStatus(`Mic reset: ${code}. Auto retrying...`);
  };

  instance.onend = () => {
    isListening = false;
    clearTimeout(interimStableTimer);

    if (interpretInputPaused) {
      setMicButtonState(true);
      return;
    }

    if (useServerTranscribe && shouldKeepListening && !manualStop) {
      setMicButtonState(true);
      scheduleRestart(100);
      return;
    }

    if (shouldKeepListening && !manualStop) {
      if (latestInterim.trim().length >= 2) {
        if (isInterpretMode()) {
          appendInterpretFinalChunk(latestInterim, { forceCommit: false });
        } else {
          appendChatRecognitionChunk(latestInterim, { forceCommit: true });
        }
        latestInterim = "";
      }
      scheduleRestart(100);
      return;
    }

    setMicButtonState(false);
    stopMicMeter();

    if (statusEl.textContent === "Listening...") {
      setStatus("Ready.");
    }
  };

  return instance;
}

// Watchdog to prevent permanent silent drop-offs from Chrome's speech engine
setInterval(() => {
  if (
    shouldKeepListening &&
    !manualStop &&
    !isListening &&
    !useServerTranscribe &&
    !interpretInputPaused
  ) {
    scheduleRestart(50);
  }
}, 1500);

sendBtn.addEventListener("click", () => sendMessage());
messageInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendMessage();
});
autoSpeakToggle?.addEventListener("change", () => {
  if (!autoSpeakToggle.checked) {
    stopChineseSpeechQueue();
  }
});

langSelect.addEventListener("change", () => {
  if (isInterpretMode()) {
    syncRecognitionLanguage();
    return;
  }

  if (recognition) {
    recognition.lang = getRecognitionLanguage() || "en-US";
  }

  if (!shouldKeepListening) return;

  if (useServerTranscribe) {
    setStatus("Language updated. Applying to next transcription chunk...");
    return;
  }

  manualStop = false;
  try {
    recognition?.stop();
  } catch (_err) {
    // Ignore and retry start.
  }
  scheduleRestart(250);
});

modeSelect?.addEventListener("change", () => {
  commitInterpretDraft(true);
  clearRecognitionCommitted();
  clearInterpretBufferState();
  if (isInterpretMode()) {
    autoSpeakToggle.checked = true;
  }
  setInterpretDirection("en-zh", { updateUi: false });
  interpretInputPaused = false;
  interpretDraftFinal = "";
  clearInterpretCommitTimer();
  commitChatDraft(true);
  chatDraftText = "";
  clearChatCommitTimer();
  removeLiveInterpretMessage();
  applyModeUi();

  if (shouldKeepListening) {
    setStatus(getListeningStatusText());
  } else {
    setStatus("Ready.");
  }
});

asrModeSelect?.addEventListener("change", async () => {
  applyTranscribeUiState();

  if (!shouldKeepListening) {
    setStatus("Ready.");
    return;
  }

  if (shouldUseServerTranscribe()) {
    const ok = await enableServerTranscribeMode(
      "Switched to AI backend speech recognition..."
    );
    if (!ok) {
      if (asrModeSelect) asrModeSelect.value = "browser";
      applyTranscribeUiState();
      setStatus("Switch to backend STT failed. Using Edge recognition.");
      useServerTranscribe = false;
      startListening();
    }
    return;
  }

  stopRecorderFallback();
  useServerTranscribe = false;
  setStatus("Switched to Edge recognition.");
  startListening();
});

modelSelect?.addEventListener("change", () => {
  const model = getSelectedModel();
  if (!model) {
    setStatus("Translate model: auto (server default)");
    return;
  }
  setStatus(`Translate model: ${model}`);
});

asrModelSelect?.addEventListener("change", () => {
  if (!shouldUseServerTranscribe()) return;
  const model = getSelectedAsrModel();
  if (!model) {
    setStatus("Ear AI model: auto (server default)");
    return;
  }
  setStatus(`Ear AI model: ${model}`);
});

[zhVoiceSelect, enVoiceSelect].forEach((selectEl) => {
  selectEl?.addEventListener("change", () => {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    zhSpeechRunning = false;
    zhSpeechUtterance = null;
    clearZhSpeechWatchdog();
    setStatus("Voice updated. Next reply will use the selected voice.");
  });
});

micBtn.addEventListener("click", async () => {
  if (!SpeechRecognition && !supportsRecorderFallback) {
    setStatus("This browser cannot capture speech. Use Chrome/Edge on localhost.");
    return;
  }

  if (isListening || shouldKeepListening) {
    stopListening();
    return;
  }

  const ok = await ensureMicPermission();
  if (!ok) return;

  const meterOk = await startMicMeter();
  if (!meterOk) {
    setStatus(`${getListeningStatusText()} (mic meter unavailable in this environment)`);
  }

  manualStop = false;
  shouldKeepListening = true;
  noSpeechStreak = 0;
  maxVolumeSinceLastCommit = 0;
  latestInterim = "";
  if (isInterpretMode()) {
    autoSpeakToggle.checked = true;
    setInterpretDirection("en-zh", { updateUi: true });
  } else {
    syncRecognitionLanguage();
  }
  useServerTranscribe = false;

  const preferServerTranscribe = shouldUseServerTranscribe();
  if (preferServerTranscribe) {
    const fallbackOk = await enableServerTranscribeMode(
      "Using AI backend for speech recognition..."
    );
    if (fallbackOk) return;
  }

  if (SpeechRecognition) {
    startListening();
    return;
  }

  const fallbackOk = await enableServerTranscribeMode("Using AI backend for speech recognition...");
  if (!fallbackOk) {
    shouldKeepListening = false;
    manualStop = true;
    setMicButtonState(false);
    stopMicMeter();
  }
});

recognition = createRecognition();
setMicLevel(0);
applyModeUi();
warmupSpeechVoices();

if ("speechSynthesis" in window) {
  window.speechSynthesis.onvoiceschanged = () => {
    warmupSpeechVoices();
  };
}
loadModelOptions();

if (!SpeechRecognition && supportsRecorderFallback) {
  setStatus("SpeechRecognition unavailable. Recorder fallback will be used.");
}

if (!SpeechRecognition && !supportsRecorderFallback) {
  micBtn.disabled = true;
  setStatus("Speech capture is not supported in this browser. Please use Chrome.");
}
