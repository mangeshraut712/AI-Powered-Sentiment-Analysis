import { useEffect, useState } from "react";
import { EMOTION_NAMES, fetchStatsWithFallback } from "@/analysis/demo-analyzer";
import { DEMO_STATS, type FeatureCount } from "@/analysis/demo-stats";
import { colors } from "./emotion-art";

function Bars({ entries, color }: { entries: FeatureCount[]; color?: string }) {
  const max = Math.max(1, ...entries.map(([, count]) => count));
  const total = entries.reduce((sum, [, count]) => sum + count, 0);
  return (
    <dl className="bars">
      {entries.map(([name, count]) => (
        <div key={name}>
          <dt>{name}</dt>
          <dd>
            <div className="track">
              <div style={{ background: color ?? colors[name as keyof typeof colors], width: (count / max * 100) + "%" }} />
            </div>
            {count.toLocaleString("en-US")}
            {!color && <span>{(count / (total || 1) * 100).toFixed(1)}%</span>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

export function Insights() {
  const [stats, setStats] = useState(DEMO_STATS);
  const [positive, setPositive] = useState(true);
  useEffect(() => {
    void fetchStatsWithFallback(DEMO_STATS).then(setStats);
  }, []);
  const { binary, emotions } = stats;
  const reviewSource = stats === DEMO_STATS ? "Project snapshot" : "Flask dataset statistics";
  const emotionSource = stats === DEMO_STATS || stats.emotion_source === "project_snapshot"
    ? "Project snapshot"
    : !stats.emotion_source && EMOTION_NAMES.every(name => emotions[name] === DEMO_STATS.emotions[name])
      ? "Matches project snapshot"
      : "Flask dataset statistics";
  const entries: FeatureCount[] = EMOTION_NAMES.map((name) => [name, emotions[name]]);
  const total = entries.reduce((sum, [, count]) => sum + count, 0);

  return (
    <>
      <section id="visualizations">
        <h2>Dataset insights</h2>
        <p>These counts are independent of your text.</p>
        <div className="charts">
          <article className="panel">
            <h3>Emotion distribution</h3>
            <p className="caption">{emotionSource} · {total.toLocaleString("en-US")} tweets across seven labels</p>
            <Bars entries={entries} />
          </article>
          <article className="panel">
            <h3>Most frequent words</h3>
            <p className="caption">{reviewSource} · {binary.positive_docs.toLocaleString("en-US")} positive and {binary.negative_docs.toLocaleString("en-US")} negative reviews</p>
            <div className="mode" role="group" aria-label="Review sentiment">
              <button aria-pressed={positive} onClick={() => setPositive(true)}>Positive</button>
              <button aria-pressed={!positive} onClick={() => setPositive(false)}>Negative</button>
            </div>
            <Bars entries={binary.top_features[positive ? "positive" : "negative"].slice(0, 5)}
              color={positive ? "#52b997" : "#f38770"} />
          </article>
        </div>
      </section>
      <section id="method">
        <h2>How it works</h2>
        <details>
          <summary>How does the on-device demo choose an emotion?</summary>
          <p>It checks English words and phrases against a small dictionary. Each unique word counts once and each phrase counts twice. The highest score wins. Ties go to the first matching emotion in the chart above. No matches means neutral. Sarcasm, negation and context can fool this method.</p>
        </details>
        <details>
          <summary>Why can the sentiment and emotion differ?</summary>
          <p>Separate lists count positive and negative words. The larger count sets the sentiment. On a tie, happiness and love count as positive, worry, sadness and anger count as negative, and surprise and neutral stay neutral.</p>
        </details>
        <details>
          <summary>What does the demo score mean?</summary>
          <p>The score combines the winning emotion’s points, message length and the difference between positive and negative word counts. It starts near 45% even for unmatched text and caps at 92%. It cannot tell you how likely a result is to be correct.</p>
        </details>
        <details>
          <summary>How did the trained models perform?</summary>
          <p>In the project’s tweet experiment, logistic regression with 500 TF-IDF features reached 39.29% accuracy and 37.33% F1. Naive Bayes reached 37.21% accuracy and 33.87% F1. The GitHub Pages demo uses the dictionary. To run the trained models for single messages, follow the <a href="https://github.com/mangeshraut712/AI-Powered-Sentiment-Analysis#how-to-run">Flask setup guide</a>. Compare lines always uses the dictionary.</p>
        </details>
      </section>
    </>
  );
}
