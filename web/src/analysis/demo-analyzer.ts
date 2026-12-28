import type { DatasetStats, FeatureCount } from "./demo-stats";

export const EMOTION_NAMES = [
  "Neutral",
  "Worry",
  "Happiness",
  "Sadness",
  "Love",
  "Surprise",
  "Anger",
] as const;

export type EmotionName = (typeof EMOTION_NAMES)[number];
export type SentimentLabel = "Positive" | "Negative" | "Neutral";
export type AnalysisSource = "api" | "demo";

type Matches = {
  emotions: Partial<Record<EmotionName, string[]>>;
  positive: string[];
  negative: string[];
};

export type AnalysisResult = {
  emotion: EmotionName;
  confidence: number;
  sentiment: SentimentLabel;
} & (
  | { source: "demo"; matches: Matches }
  | { source: "api" }
);

const EMOTION_LEXICON: Record<Exclude<EmotionName, "Neutral">, string[]> = {
  Happiness: [
    "happy",
    "happiness",
    "glad",
    "joy",
    "joyful",
    "wonderful",
    "great",
    "excellent",
    "awesome",
    "delighted",
    "cheerful",
    "smile",
    "fun",
    "good",
    "amazing day",
  ],
  Love: [
    "love",
    "loved",
    "adore",
    "adorable",
    "heart",
    "romance",
    "romantic",
    "sweetheart",
    "cherish",
    "affection",
    "kiss",
  ],
  Sadness: [
    "sad",
    "sadness",
    "depressed",
    "depression",
    "unhappy",
    "cry",
    "crying",
    "lonely",
    "miserable",
    "heartbroken",
    "grief",
    "tears",
  ],
  Anger: [
    "angry",
    "anger",
    "hate",
    "furious",
    "rage",
    "annoyed",
    "worst",
    "terrible",
    "awful",
    "disgusting",
    "mad",
  ],
  Surprise: [
    "wow",
    "unbelievable",
    "shocked",
    "shocking",
    "can't believe",
    "cannot believe",
    "unexpected",
    "whoa",
    "surprised",
    "surprise",
    "amazing",
  ],
  Worry: [
    "worried",
    "worry",
    "anxious",
    "anxiety",
    "nervous",
    "afraid",
    "scared",
    "concern",
    "stress",
    "stressed",
    "tomorrow",
    "uncertain",
  ],
};

const POSITIVE_WORDS = [
  "love",
  "great",
  "amazing",
  "wonderful",
  "excellent",
  "good",
  "happy",
  "best",
  "awesome",
  "delight",
  "perfect",
  "joy",
];

const NEGATIVE_WORDS = [
  "hate",
  "worst",
  "terrible",
  "awful",
  "bad",
  "sad",
  "angry",
  "fail",
  "failure",
  "depressed",
  "horrible",
  "disgusting",
];

function tokenize(text: string): string {
  // Keep sentence terminators as tokens so joining words cannot invent a phrase.
  const tokens = text
    .normalize("NFC")
    .toLowerCase()
    .replace(/[‘’]/g, "'")
    .match(/[\p{L}\p{M}\p{N}]+(?:'[\p{L}\p{M}\p{N}]+)*|[\p{Sentence_Terminal}…]/gu);
  return ` ${tokens?.join(" ") ?? ""} `;
}

function findMatches(haystack: string, terms: string[]): string[] {
  return terms.filter((term) => haystack.includes(` ${term} `));
}

function weight(matches: string[]): number {
  return matches.reduce((score, term) => score + (term.includes(" ") ? 2 : 1), 0);
}

function clampConfidence(raw: number): number {
  return Math.min(0.92, Math.max(0.42, raw));
}

export function normalizeEmotion(name: string): EmotionName {
  const key = name.trim().toLowerCase();
  switch (key) {
    case "neutral":
      return "Neutral";
    case "worry":
      return "Worry";
    case "happiness":
    case "happy":
    case "fun":
    case "enthusiasm":
      return "Happiness";
    case "sadness":
    case "sad":
      return "Sadness";
    case "love":
      return "Love";
    case "surprise":
    case "surprised":
      return "Surprise";
    case "anger":
    case "angry":
    case "hate":
      return "Anger";
    default:
      return "Neutral";
  }
}

export function normalizeSentiment(name: string): SentimentLabel {
  const key = name.trim().toLowerCase();
  switch (key) {
    case "positive":
    case "pos":
      return "Positive";
    case "negative":
    case "neg":
      return "Negative";
    case "neutral":
      return "Neutral";
    default:
      return "Neutral";
  }
}

export function analyzeWithLexicon(text: string): AnalysisResult {
  const haystack = tokenize(text);
  const matches: Matches = {
    emotions: {},
    positive: findMatches(haystack, POSITIVE_WORDS),
    negative: findMatches(haystack, NEGATIVE_WORDS),
  };
  let emotion: EmotionName = "Neutral";
  let best = 0.15;
  for (const name of EMOTION_NAMES) {
    if (name === "Neutral") continue;
    const words = findMatches(haystack, EMOTION_LEXICON[name]);
    if (!words.length) continue;
    matches.emotions[name] = words;
    const score = weight(words);
    if (score > best) {
      best = score;
      emotion = name;
    }
  }

  const pos = weight(matches.positive);
  const neg = weight(matches.negative);
  let sentiment: SentimentLabel;
  if (pos > neg) {
    sentiment = "Positive";
  } else if (neg > pos) {
    sentiment = "Negative";
  } else {
    switch (emotion) {
      case "Happiness":
      case "Love":
        sentiment = "Positive";
        break;
      case "Sadness":
      case "Anger":
      case "Worry":
        sentiment = "Negative";
        break;
      case "Neutral":
      case "Surprise":
        sentiment = "Neutral";
        break;
      default: {
        const _exhaustive: never = emotion;
        sentiment = _exhaustive;
      }
    }
  }

  const wordCount = Math.max(1, text.trim().split(/\s+/).length);
  const confidence = clampConfidence(0.45 + best / (wordCount + 2) + Math.abs(pos - neg) * 0.08);

  return {
    emotion,
    confidence,
    sentiment,
    source: "demo",
    matches,
  };
}

export function analyzeLines(text: string) {
  return text.split(/\r\n?|\n/).flatMap((line, index) => {
    const value = line.trim();
    return value ? [{ line: index + 1, text: value, result: analyzeWithLexicon(value) }] : [];
  });
}

export function getApiBase(): string | null {
  const configured = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (configured) {
    return configured.replace(/\/$/, "");
  }
  if (typeof window !== "undefined" && window.location.hostname === "localhost") {
    return "http://localhost:5001";
  }
  return null;
}

export async function analyzeTextWithFallback(text: string): Promise<AnalysisResult> {
  const api = getApiBase();
  if (api) {
    try {
      const response = await fetch(`${api}/api/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
        signal: AbortSignal.timeout(8000),
      });
      if (response.ok) {
        const data = (await response.json()) as {
          emotion?: string;
          emotion_confidence?: number;
          sentiment?: string;
        };
        // Flask may respond with HTTP 200 even when one model hasn't loaded.
        if (
          typeof data.emotion !== "string" ||
          (normalizeEmotion(data.emotion) === "Neutral" && data.emotion.trim().toLowerCase() !== "neutral") ||
          typeof data.sentiment !== "string" ||
          !/^(positive|pos|negative|neg)$/i.test(data.sentiment.trim()) ||
          typeof data.emotion_confidence !== "number" ||
          !Number.isFinite(data.emotion_confidence) ||
          data.emotion_confidence <= 0 || data.emotion_confidence > 1
        ) return analyzeWithLexicon(text);
        return {
          emotion: normalizeEmotion(data.emotion),
          confidence: data.emotion_confidence,
          sentiment: normalizeSentiment(data.sentiment),
          source: "api",
        };
      }
    } catch {
      // Fall through to the on-device lexicon so GitHub Pages still works.
    }
  }
  return analyzeWithLexicon(text);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function isFeatureList(value: unknown): value is FeatureCount[] {
  return Array.isArray(value) && value.every((entry) =>
    Array.isArray(entry) && entry.length === 2 && typeof entry[0] === "string" && isCount(entry[1])
  );
}

function isDatasetStats(value: unknown): value is DatasetStats {
  if (!isRecord(value)) return false;
  const { binary, emotions } = value;
  if (!isRecord(binary) || !isRecord(emotions)) return false;
  const features = binary.top_features;
  return EMOTION_NAMES.every((name) => isCount(emotions[name])) &&
    isCount(binary.positive_docs) && isCount(binary.negative_docs) && isCount(binary.total_words) &&
    isRecord(features) && isFeatureList(features.positive) && isFeatureList(features.negative);
}

export async function fetchStatsWithFallback(fallback: DatasetStats): Promise<DatasetStats> {
  const api = getApiBase();
  if (!api) {
    return fallback;
  }
  try {
    const response = await fetch(`${api}/api/stats`);
    if (!response.ok) {
      return fallback;
    }
    const data: unknown = await response.json();
    return isDatasetStats(data) ? data : fallback;
  } catch {
    return fallback;
  }
}
