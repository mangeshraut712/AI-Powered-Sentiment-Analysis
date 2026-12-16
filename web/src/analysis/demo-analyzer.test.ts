import assert from "node:assert/strict";
import test from "node:test";

import { analyzeWithLexicon } from "./demo-analyzer.ts";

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
