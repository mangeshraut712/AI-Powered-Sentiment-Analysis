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

export type AnalysisResult = {
  emotion: EmotionName;
  confidence: number;
  sentiment: SentimentLabel;
  source: AnalysisSource;
};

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
    "furious",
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
  return ` ${text.toLowerCase().replace(/(?<![a-z0-9])'|'(?![a-z0-9])|[^a-z0-9']/g, " ").replace(/\s+/g, " ")} `;
