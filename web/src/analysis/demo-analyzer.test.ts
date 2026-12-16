import assert from "node:assert/strict";
import test from "node:test";

import { analyzeLines, analyzeTextWithFallback, analyzeWithLexicon } from "./demo-analyzer.ts";

test("lexicon terms match whole words, not fragments of longer words", () => {
  // "mad" is inside "made" and "love" is inside "glove": both used to trigger an emotion.
  assert.equal(analyzeWithLexicon("I made dinner").emotion, "Neutral");
  assert.equal(analyzeWithLexicon("I lost my glove").emotion, "Neutral");
  assert.equal(analyzeWithLexicon("check the badge function").sentiment, "Neutral");
});

test("whole words and multi-word terms still match", () => {
  assert.equal(analyzeWithLexicon("I love this").emotion, "Love");
  assert.equal(analyzeWithLexicon("I am so mad!").emotion, "Anger");
  assert.equal(analyzeWithLexicon("this is bad, really bad").sentiment, "Negative");
});

test("terms next to newlines, tabs and repeated spaces still match", () => {
  assert.equal(analyzeWithLexicon("I\nlove\nthis").emotion, "Love");
  assert.equal(analyzeWithLexicon("so\tmad").emotion, "Anger");
  assert.equal(analyzeWithLexicon("really   bad\r\nday").sentiment, "Negative");
});

test("recognizes typographic contractions and avoids splitting Unicode words", () => {
  assert.equal(analyzeWithLexicon("I can’t believe this").emotion, "Surprise");
  assert.equal(analyzeWithLexicon("‘good’").sentiment, "Positive");
  for (const word of ["madère", "élove", "badé", "made\u0301"]) {
    const result = analyzeWithLexicon(word);
    assert.equal(result.emotion, "Neutral", word);
    assert.equal(result.sentiment, "Neutral", word);
  }
});

test("furious has the same weight as another single anger cue", () => {
  assert.equal(analyzeWithLexicon("I feel furious").confidence, analyzeWithLexicon("I feel annoyed").confidence);
});

test("evidence tracks unique matches and preserves overlapping phrases", () => {
  const result = analyzeWithLexicon("What an amazing day! Amazing, but I'm anxious.");
  assert.equal(result.source, "demo");
  assert.equal(result.emotion, "Happiness");
  assert.deepEqual(result.matches, {
    emotions: { Happiness: ["amazing day"], Surprise: ["amazing"], Worry: ["anxious"] },
    positive: ["amazing"],
    negative: [],
  });
});

test("comparison preserves original line numbers and ignores empty lines", () => {
  const rows = analyzeLines("  GREAT  \r\n  \r\nthis is awful\n\n Meeting at 8.\r");
  assert.deepEqual(rows.map(({ line, text, result }) => [line, text, result.sentiment, result.source]), [
    [1, "GREAT", "Positive", "demo"],
    [3, "this is awful", "Negative", "demo"],
    [5, "Meeting at 8.", "Neutral", "demo"],
  ]);
  assert.deepEqual(analyzeLines("  \n \t"), []);
});

test("unavailable or malformed model results fall back to word matches", async (t) => {
  const previous = process.env.NEXT_PUBLIC_API_URL;
  process.env.NEXT_PUBLIC_API_URL = "http://localhost:5001";
  t.after(() => {
    if (previous === undefined) delete process.env.NEXT_PUBLIC_API_URL;
    else process.env.NEXT_PUBLIC_API_URL = previous;
  });
  const valid = { emotion: "happy", emotion_confidence: 0.62, sentiment: "Positive" };
  let response = valid;
  t.mock.method(globalThis, "fetch", async () => Response.json(response));
  assert.deepEqual(await analyzeTextWithFallback("wow"), {
    emotion: "Happiness", sentiment: "Positive", confidence: 0.62, source: "api",
  });
  for (const invalid of [{ emotion: "System Not Ready" }, { sentiment: "Error" }, { sentiment: "Neutral" }, { emotion_confidence: 1.2 }]) {
    response = { ...valid, ...invalid };
    assert.deepEqual(await analyzeTextWithFallback("wow"), analyzeWithLexicon("wow"));
  }
});
