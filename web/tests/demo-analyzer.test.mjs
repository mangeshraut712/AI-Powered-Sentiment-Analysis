import assert from 'node:assert/strict';
import test from 'node:test';
import { analyzeWithLexicon } from '../src/analysis/demo-analyzer.ts';

test('demo lexicon does not score words that only contain an entry', () => {
  for (const text of ['The badminton racket is on the shelf.', 'Madagascar is an island.']) {
    const result = analyzeWithLexicon(text);
    assert.equal(result.sentiment, 'Neutral', text);
    assert.equal(result.emotion, 'Neutral', text);
  }
});

test('demo lexicon still scores words and phrases across whitespace', () => {
  assert.equal(analyzeWithLexicon('Good!').sentiment, 'Positive');
  assert.equal(analyzeWithLexicon('Bad.').sentiment, 'Negative');
  assert.equal(analyzeWithLexicon("I can't\t believe the output.").emotion, 'Surprise');
});

test('straight quotes delimit terms without splitting contractions', () => {
  assert.equal(analyzeWithLexicon("'good'").sentiment, 'Positive');
  assert.equal(analyzeWithLexicon("'bad'").sentiment, 'Negative');
  assert.equal(analyzeWithLexicon("I can't believe this").emotion, 'Surprise');
});
