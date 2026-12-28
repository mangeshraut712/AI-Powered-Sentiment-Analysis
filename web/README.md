# Sentiment analyzer

[Open the GitHub Pages demo](https://mangeshraut712.github.io/AI-Powered-Sentiment-Analysis/)

The Next.js interface opens with a sample review and an on-device result. Edit the English text and choose **Analyze text**, or press **Ctrl+Enter** or **⌘+Enter**. If you use an input method, finish composing the text first. Press the shortcut again after committing the text to analyze it. The sample is never sent to an API automatically.

- **Single text** shows the primary emotion, sentiment and source. **Copy** writes the message and summary to the clipboard. Each new analysis starts with a fresh Copy button, even if the text stays the same.
- **Compare lines** analyzes each nonempty line on the device. Select a line to see its full text and matches. **Save JSON** downloads all messages, line numbers, scores and matches. The input limit is 10,000 characters across all lines.
- **Dataset** compares emotion counts and percentages for seven labels and shows the most frequent words in positive and negative reviews. These counts are independent of user input.

## Analysis sources

The [demo analyzer](src/analysis/demo-analyzer.ts) matches distinct words and phrases. Spaces and tabs can separate words in a phrase. Sentence-ending punctuation breaks the match. Its score is a heuristic based on the strongest emotion, message length and polarity counts. It can miss context, negation and sarcasm. The score is not a probability.

GitHub Pages uses this dictionary. On localhost, single-message analysis tries the Flask API at `http://localhost:5001` when you submit text. Set `NEXT_PUBLIC_API_URL` at build time to override the endpoint. If either model is unavailable, the interface labels the fallback as an on-device demo. See the [project setup guide](../README.md#how-to-run) for model prerequisites.

The Dataset charts identify their sources separately. The bundled Flask endpoint returns a fixed project snapshot for the seven emotions even when it serves review counts from a trained binary classifier. Longer feature names wrap inside their labels.

## Development

Use Node 22.13+ or Node 24. Run these commands in `web/`.

```sh
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). To check the static export for GitHub Pages, run the following commands.

```sh
npm test
npm run lint
GITHUB_PAGES=true npm run build
```

Serve `out/` at `/AI-Powered-Sentiment-Analysis/` to test the exported site with its production asset paths.
