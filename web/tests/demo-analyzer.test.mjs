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

test('a sentence ending interrupts a phrase without hiding individual cues', () => {
  for (const stop of ['.', '?', '!', '…', '。', '।', '!?']) {
    const result = analyzeWithLexicon(`I can’t${stop} Believe me.`);
    assert.equal(result.emotion, 'Neutral', stop);
    assert.equal(result.matches.emotions.Surprise, undefined, stop);
  }
  const mixed = analyzeWithLexicon('It was amazing! Day two was awful.');
  assert.equal(mixed.emotion, 'Surprise');
  assert.equal(mixed.sentiment, 'Neutral');
  assert.deepEqual(mixed.matches.positive, ['amazing']);
  assert.deepEqual(mixed.matches.negative, ['awful']);
  assert.equal(mixed.matches.emotions.Happiness, undefined);
});

test('valid phrases in different sentences still count once each', () => {
  const result = analyzeWithLexicon("An amazing  day! I can't\tbelieve it. Another amazing day.");
  assert.deepEqual(result.matches.emotions.Happiness, ['amazing day']);
  assert.ok(result.matches.emotions.Surprise.includes("can't believe"));
});
