import { test } from '@e2e-dev/web';
import { expect } from 'e2e';

test('long bigram labels stay clear of their bars', async ({ app, browser, screen }) => {
  const positive = 'exceptionally_entertaining';
  const negative = 'deeply_disappointing';
  await browser.route('**/api/stats', route => route.fulfill({
    json: {
      binary: {
        positive_docs: 1, negative_docs: 1, total_words: 6,
        top_features: { positive: [[positive, 1]], negative: [[negative, 1]] },
      },
      emotions: { Anger: 1, Happiness: 2, Love: 1, Neutral: 1, Sadness: 1, Surprise: 1, Worry: 1 },
    },
  }));
  await app.open('/');
  const chart = browser.locator('.charts article:last-child');
  for (const width of [390, 1366]) {
    await browser.setViewport({ width, height: 800 });
    for (const mode of ['Positive', 'Negative']) {
      await screen.getByRole('button', mode, { exact: true }).tap();
      await expect(chart).toContainText(mode === 'Positive' ? positive : negative);
      const gap = await browser.evaluate(() => {
        const label = document.querySelector('.charts article:last-child dt')!;
        const range = document.createRange();
        range.selectNodeContents(label);
        const bar = label.nextElementSibling!.querySelector('.track')!;
        return bar.getBoundingClientRect().left - range.getBoundingClientRect().right;
      });
      expect(gap).toBeGreaterThan(0);
    }
  }
});

test('the Flask review chart and bundled emotion counts identify their own sources', async ({ app, browser }) => {
  await app.open('/');
  const reviews = browser.locator('.charts article:last-child');
  const emotions = browser.locator('.charts article:first-child');
  await expect(reviews).toContainText('Flask dataset statistics');
  await expect(emotions).toContainText('Project snapshot');
  await expect(emotions).toContainText('34,933 tweets');
  await expect(emotions).not.toContainText('Flask dataset statistics');
});
