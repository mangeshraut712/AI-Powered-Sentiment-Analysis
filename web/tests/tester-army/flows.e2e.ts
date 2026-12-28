import { test } from '@e2e-dev/web';
import { expect } from 'e2e';
import { execFileSync } from 'node:child_process';

test('real API inference, stats and invalid payload validation', async ({ app }) => {
 const stats = await fetch(`${app.baseUrl}/api/stats`); expect(stats.status).toBe(200);
 const data = await stats.json(); expect(data.binary.positive_docs).toBeGreaterThan(0); expect(data.binary.negative_docs).toBeGreaterThan(0);
 for (const text of ['I love this amazing day!', 'This is the worst thing ever!']) {
  const response = await fetch(`${app.baseUrl}/api/analyze`, { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({text}) });
  expect(response.status).toBe(200); const result = await response.json();
  expect(['Positive','Negative']).toContain(result.sentiment); expect(result.sentiment_confidence).toBeGreaterThanOrEqual(0); expect(result.sentiment_confidence).toBeLessThanOrEqual(1);
  expect(['Happiness','Sadness','Anger','Love','Surprise','Worry','Neutral']).toContain(result.emotion); expect(result.emotion_confidence).toBeGreaterThan(0);
 }
 for (const value of [null, [], {}, {text:1}, {text:'   '}]) {
  const response = await fetch(`${app.baseUrl}/api/analyze`, { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(value) }); expect(response.status).toBe(400); expect((await response.json()).error).toBeTruthy();
 }
});

test('sample texts, live inference, analytics navigation and empty input guard', async ({app, screen, browser}) => {
 await app.open('/');
 const input = screen.getByLabel('Your text');
 const analyze = screen.getByRole('button','Analyze text', {exact:true});
 await screen.getByRole('button', 'Clear').tap();
 await expect(analyze).toBeDisabled();
 for (const [label, text] of [
  ['Complaint', 'The delivery was terrible. I’m angry that my order arrived broken.'],
  ['Review', 'I’m so happy with my new headphones! The sound is excellent and the fit is perfect.'],
  ['Surprise', 'Wow, I can’t believe we made it to the finals!'],
  ['Worry', 'I’m nervous about my interview tomorrow.'],
 ]) {
  await screen.getByRole('button',label,{exact:true}).tap();
  await expect(input).toHaveValue(text);
  await analyze.tap();
  await expect(browser.locator('.reading .eyebrow')).toHaveText(/^Flask model$/i);
  await expect(browser.locator('#demo')).not.toContainText('System Not Ready');
 }
 await input.fill('   '); await expect(analyze).toBeDisabled();
 await screen.getByRole('link','Dataset').tap();
 await expect(screen.getByRole('heading','Dataset insights')).toBeVisible();
 await expect(screen.getByRole('heading','Most frequent words')).toBeVisible();
 await expect(browser.locator('#visualizations')).toContainText('Flask dataset statistics');
});

test('desktop/mobile light and dark themes render without overflow', async ({app, screen, browser}) => {
 await app.open('/');
 for (const width of [1440,375]) {
  await browser.setViewport({width,height:900});
  for (const theme of ['dark','light']) {
   await screen.getByRole('button',`Use ${theme} theme`).tap();
   expect(await browser.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
   expect(await browser.evaluate(() => document.querySelector('.app')!.classList.contains('dark'))).toBe(theme==='dark');
   expect(await browser.evaluate(() => { const el=document.querySelector('h1')!; const r=el.getBoundingClientRect(); return r.left>=0 && r.right<=innerWidth; })).toBe(true);
   await app.screenshot(`sentiment-${width}-${theme}`);
  }
 }
});

test('backend transport failure is visible and analysis can recover', async ({app,screen,browser}) => {
 await app.open('/'); const input=screen.getByLabel('Your text'); await input.fill('I love this amazing day!');
 await browser.route('**/api/analyze', route=>route.abort()); await screen.getByRole('button','Analyze text',{exact:true}).tap();
 await expect(browser.locator('.reading .eyebrow')).toHaveText(/^On-device demo$/i);
 await browser.unroute('**/api/analyze'); await screen.getByRole('button','Analyze text',{exact:true}).tap();
 await expect(browser.locator('.reading .eyebrow')).toHaveText(/^Flask model$/i);
});

test('real CLI trains, evaluates, classifies text/file, reports stats and emotion artifacts', async () => {
 const result = JSON.parse(execFileSync('../.venv/bin/python',['../tests/tester-army/cli_flows.py'],{encoding:'utf8',timeout:180000}));
 expect(result.trained).toBe(true); expect(result.evaluated).toBe(true); expect(result.classified).toBe(true); expect(result.file).toBe(true); expect(result.stats).toBe(true); expect(result.emotion).toBe(true); expect(result.original_emotion_available).toBe(result.original_emotion_expected); expect(result.original_binary_ready).toBe(result.original_binary_expected); expect(result.original_emotion_fallback).toBe(!result.original_emotion_available); expect(result.invalid_cli).toBe(true);
});

test('actual seven-class analysis pipeline saves paired vectorizer models metrics and supports inference', async () => {
 const r=JSON.parse(execFileSync('../.venv/bin/python',['../tests/tester-army/emotion_pipeline.py'],{encoding:'utf8',timeout:210000}));
 expect(r.models).toBe(3); expect(r.rows).toBe(140); expect(r.metrics_valid).toBe(true); expect(r.prediction).toBe(true);
});

test('analysis shortcuts leave an active input composition alone', async ({ app, browser, screen }) => {
  await app.open('/');
  const requests: string[] = [];
  await browser.route('**/api/analyze', async route => {
    if (route.request.method === 'POST') {
      requests.push(JSON.parse(route.request.postData!).text);
    }
    await route.continue();
  });
  await screen.getByLabel('Your text').fill('great ni');
  const accepted = await browser.evaluate(() => {
    const input = document.querySelector('textarea')!;
    return [{ ctrlKey: true }, { metaKey: true }].map(modifiers =>
      input.dispatchEvent(new KeyboardEvent('keydown', {
        ...modifiers, key: 'Enter', isComposing: true, bubbles: true, cancelable: true,
      }))
    );
  });
  expect(accepted).toEqual([true, true]);
  expect(requests).toEqual([]);
  await screen.getByLabel('Your text').fill('great 你');
  await browser.locator('textarea').press('Control+Enter');
  await expect(browser.locator('.reading .eyebrow')).toHaveText(/^Flask model$/i);
  expect(requests).toEqual(['great 你']);
});

test('copy feedback belongs to the result that was copied', async ({ app, browser, screen }) => {
  await app.open('/');
  await expect(browser.locator('.reading .eyebrow')).toHaveText(/^On-device demo$/i);
  await browser.evaluate(() => {
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: () => new Promise<void>(resolve => {
        window.addEventListener('finish-copy', () => resolve(), { once: true });
      }) },
    });
    return null;
  });
  await browser.locator('.reading button').click();
  await screen.getByRole('button', 'Analyze text', { exact: true }).tap();
  await expect(browser.locator('.reading .eyebrow')).toHaveText(/^Flask model$/i);
  await browser.evaluate(async () => {
    window.dispatchEvent(new Event('finish-copy'));
    await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
    return null;
  });
  await expect(browser.locator('.reading button')).toHaveText(/^Copy$/i);
  await browser.locator('.reading button').click();
  await browser.evaluate(() => window.dispatchEvent(new Event('finish-copy')));
  await expect(browser.locator('.reading button')).toHaveText(/^Copied$/i);
});

test('switching long compared lines starts each selected message at its beginning', async ({ app, browser, screen }) => {
 await app.open('/');
 await screen.getByRole('button', 'Compare lines').tap();
 const first = 'FIRST ' + 'good '.repeat(310) + 'end1';
 const second = 'SECOND ' + 'bad '.repeat(420) + 'end2';
 await browser.locator('#emotion-text-input').fill(first + '\n' + second);
 await screen.getByRole('button', 'Compare messages').tap();
 const selected = browser.locator('.selected-message');
 await expect(selected).toContainText('FIRST');
 for (const [index, prefix] of [[2, 'SECOND'], [1, 'FIRST']] as const) {
  const offset = await browser.evaluate(() => {
   const pane = document.querySelector('.selected-message')!;
   pane.scrollTop = 350;
   return pane.scrollTop;
  });
  expect(offset).toBeGreaterThan(0);
  await browser.locator(`.lines button:nth-child(${index})`).click();
  await expect(selected).toContainText(prefix);
  expect(await browser.evaluate(() => document.querySelector('.selected-message')!.scrollTop)).toBe(0);
 }
});
