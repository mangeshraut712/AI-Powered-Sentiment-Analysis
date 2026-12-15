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
