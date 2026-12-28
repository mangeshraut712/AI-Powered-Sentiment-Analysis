"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import {
  AlignLeft, ArrowRight, ChartNoAxesColumn, Check, Columns2, Copy, Download, Github,
  Info, LockKeyhole, MessageSquareText, Moon, Server, Sun, Trash2, WandSparkles,
} from "lucide-react";
import {
  analyzeLines, analyzeTextWithFallback, analyzeWithLexicon, getApiBase,
  type AnalysisResult,
} from "@/analysis/demo-analyzer";
import { colors, EmotionArt } from "./emotion-art";
import { Insights } from "./insights";

const samples = [
  ["Review", "I’m so happy with my new headphones! The sound is excellent and the fit is perfect."],
  ["Complaint", "The delivery was terrible. I’m angry that my order arrived broken."],
  ["Surprise", "Wow, I can’t believe we made it to the finals!"],
  ["Worry", "I’m nervous about my interview tomorrow."],
];
const first = samples[0][1];
const exampleLines = samples.map(([, text]) => text).join("\n");
type Row = ReturnType<typeof analyzeLines>[number];

function Explanation({ result }: { result: AnalysisResult }) {
  if (result.source === "api") {
    return <p>Flask used the trained models for this result. Word matches are available in the on-device demo.</p>;
  }
  const { emotions, positive, negative } = result.matches;
  const groups = { ...emotions, Positive: positive, Negative: negative };
  const matched = Object.entries(groups).filter(([, words]) => words.length);
  return matched.length ? (
    <dl className="evidence">
      {matched.map(([label, words]) => (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{words.map((word) => <span key={word}>{word}</span>)}</dd>
        </div>
      ))}
    </dl>
  ) : <p>No words matched the demo dictionary. Neutral is the default when there are no matches.</p>;
}

function Reading({ row }: { row: Row }) {
  const { result } = row;
  const { emotion, sentiment, source, confidence } = result;
  const [copy, setCopy] = useState("Copy");
  const resetCopy = useRef<number | undefined>(undefined);
  const copyRequest = useRef(0);
  useEffect(() => () => {
    copyRequest.current++;
    window.clearTimeout(resetCopy.current);
  }, []);
  const demo = source === "demo";
  const score = demo ? "Demo score" : "Model confidence";
  const percent = (confidence * 100).toFixed(1) + "%";
  const engine = demo ? "On-device demo" : "Flask model";
  async function copyResult() {
    const request = ++copyRequest.current;
    window.clearTimeout(resetCopy.current);
    try {
      await navigator.clipboard.writeText(
        [row.text, emotion + " · " + sentiment + " sentiment", engine + " · " + score + " " + percent].join("\n")
      );
      if (request !== copyRequest.current) return;
      setCopy("Copied");
      resetCopy.current = window.setTimeout(() => setCopy("Copy"), 2000);
    } catch {
      if (request === copyRequest.current) setCopy("Copy unavailable");
    }
  }
  return (
    <section className="panel reading" aria-label="Analysis result"
      style={{ backgroundColor: `color-mix(in srgb, ${colors[emotion]} 19%, var(--panel))` }}>
      <div className="row">
        <span className="eyebrow">{engine}</span>
        <button className="quiet" onClick={copyResult} aria-live="polite">
          {copy === "Copied" ? <Check /> : <Copy />} {copy}
        </button>
      </div>
      <div className="outcome">
        <EmotionArt name={emotion} />
        <h2>{emotion}</h2>
        <p className={sentiment}><i />{sentiment} sentiment</p>
      </div>
      <div className="score row">
        <span>{score}</span>
        <strong>{percent}</strong>
      </div>
      <div className="track"><div style={{ width: percent }} /></div>
      <p className="caption">{demo ? "A word-match score, not a probability." : "Confidence for the emotion prediction."}</p>
    </section>
  );
}

function Comparison({ rows, selected, onSelect }: {
  rows: Row[]; selected: number; onSelect: (index: number) => void;
}) {
  const counts = { Positive: 0, Neutral: 0, Negative: 0 };
  for (const { result } of rows) counts[result.sentiment]++;
  function download() {
    const data = new Blob([JSON.stringify(rows, null, 2)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(data);
    link.download = "sentiment-comparison.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  return (
    <section className="panel comparison" aria-label="Line comparison">
      <div className="row">
        <h2>{rows.length} {rows.length === 1 ? "message" : "messages"}</h2>
        <button className="quiet" onClick={download}><Download /> Save JSON</button>
      </div>
      <div className="counts">
        {Object.entries(counts).map(([label, count]) => (
          <span key={label} className={label}><i /> {count} {label.toLowerCase()}</span>
        ))}
      </div>
      <p className="caption">Select a line to inspect its result and matches.</p>
      <div className="lines">
        {rows.map(({ line, text, result }, index) => (
          <button key={line} aria-pressed={index === selected} onClick={() => onSelect(index)}>
            <span>{line}</span>
            <span>{text}</span>
            <span className={result.sentiment}><i />{result.sentiment} · {result.emotion}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

// The localhost API is only known after hydration.
const subscribe = () => () => {};
const serverSnapshot = () => null;

function Analyzer() {
  const [compare, setCompare] = useState(false);
  const [single, setSingle] = useState(first);
  const [batch, setBatch] = useState(exampleLines);
  const [rows, setRows] = useState<Row[]>([{ line: 1, text: first, result: analyzeWithLexicon(first) }]);
  const [selected, setSelected] = useState(0);
  const [analysisId, setAnalysisId] = useState(0);
  const [busy, setBusy] = useState(false);
  const api = useSyncExternalStore(subscribe, getApiBase, serverSnapshot);
  const input = useRef<HTMLTextAreaElement>(null);
  const output = useRef<HTMLDivElement>(null);
  const text = compare ? batch : single;
  const row = rows[selected];
  const resultKey = row ? `${analysisId}:${row.line}` : undefined;
  const characters = Array.from(text).length;
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const oversized = characters > 10000;
  const invalid = busy || oversized || !text.trim();

  function edit(value: string) {
    if (value === text) return;
    (compare ? setBatch : setSingle)(value);
    setRows([]);
    setSelected(0);
  }

  async function analyze() {
    if (invalid) return;
    setBusy(true);
    try {
      const results = compare ? analyzeLines(text) : [{ line: 1, text, result: await analyzeTextWithFallback(text) }];
      // A rerun can replace the demo with a model result on the same line.
      setAnalysisId((id) => id + 1);
      setRows(results);
      setSelected(0);
      if (window.innerWidth <= 800) {
        input.current?.blur();
        requestAnimationFrame(() => output.current?.scrollIntoView({ block: "start" }));
      }
    } finally {
      setBusy(false);
    }
  }

  return (
    <section id="demo" aria-labelledby="title">
      <div className="intro row">
        <div>
          <div className="spectrum" aria-hidden="true">
            {[-2,-1,0,1,2].map((mood,i) => (
              <svg key={mood} viewBox="0 0 36 36" width="36" height="36">
                <circle cx="18" cy="18" r="17" fill={["#fb9078","#ffa96e","#ffda56","#bcdc87","#67d8be"][i]} />
                <path d={`M13 12v3 M23 12v3 M10 23 Q18 ${23+mood*5} 26 23`} stroke="#231e17" strokeWidth="2.3" strokeLinecap="round" fill="none" />
              </svg>
            ))}
          </div>
          <h1 id="title">Sentiment analyzer</h1>
          <p>Check one message or compare lines to see which words change the tone.</p>
        </div>
        <div className="mode" role="group" aria-label="Analysis mode">
          {[false, true].map((multi) => (
            <button key={String(multi)} aria-pressed={compare === multi} disabled={busy}
              onClick={() => {
                if (compare === multi) return;
                setCompare(multi);
                setRows([]);
                setSelected(0);
              }}>
              {multi ? <><Columns2 /> Compare lines</> : <><AlignLeft /> Single text</>}
            </button>
          ))}
        </div>
      </div>
      <div className="workspace">
        <div className="panel editor">
          <div className="row">
            <label htmlFor="emotion-text-input">{compare ? "One message per line" : "Your text"}</label>
            <button className="quiet" disabled={busy || !text} onClick={() => { edit(""); input.current?.focus(); }}>
              <Trash2 /> Clear
            </button>
          </div>
          <div className="field">
            <textarea id="emotion-text-input" name="emotion-text" value={text} disabled={busy}
              aria-describedby="limit privacy" aria-invalid={oversized}
              onChange={(event) => edit(event.target.value)}
              onKeyDown={(event) => {
                if (event.nativeEvent.isComposing) return;
                if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
                  event.preventDefault();
                  void analyze();
                }
              }}
              placeholder={compare ? "Paste English messages, one per line…" : "Type or paste English text…"} />
            <div id="limit" className="caption">
              {oversized ? <strong role="alert">Shorten to 10,000 characters</strong> :
                <>{words} {words === 1 ? "word" : "words"} · {characters.toLocaleString("en-US")} / 10,000 characters</>}
            </div>
          </div>
          <div className="examples">
            <span>Try</span>
            {compare ? <button disabled={busy} onClick={() => edit(exampleLines)}>Sample messages</button> :
              samples.map(([label, value]) => (
                <button key={label} disabled={busy} aria-pressed={text === value} onClick={() => edit(value)}>{label}</button>
              ))}
          </div>
          <button className="primary" onClick={analyze} disabled={invalid} aria-keyshortcuts="Control+Enter Meta+Enter">
            {busy ? "Analyzing…" : compare ? "Compare messages" : "Analyze text"} <ArrowRight />
          </button>
          <p className="caption privacy" id="privacy">
            {api && !compare ? <><Server /> Analyze sends text to {api}. If unavailable, the demo runs locally.</> :
              <><LockKeyhole /> On-device demo · Your text stays in this browser.</>}
          </p>
        </div>
        <div className="results" ref={output}>
          <div role="status" className="visually-hidden">
            {busy ? "Analyzing" : row && `${rows.length} analyzed. ${row.result.emotion}, ${row.result.sentiment} sentiment.`}
          </div>
          {compare && rows.length > 0 &&
            <Comparison rows={rows} selected={selected} onSelect={setSelected} />}
          {row ? <Reading key={resultKey} row={row} /> :
            <div className="panel waiting">
              <MessageSquareText />
              <h2>{busy ? "Analyzing…" : compare ? "Compare the tone" : "Ready to analyze"}</h2>
              <p>{compare ? "Each nonempty line gets its own result." : "Analyze your text to see its emotion and sentiment."}</p>
            </div>}
        </div>
        {row &&
          <section className="panel explanation">
            <div>
              <h2><WandSparkles /> {row.result.source === "demo" ? "Word matches" : "Model details"}{compare && ` · Line ${row.line}`}</h2>
              {compare ? <p key={resultKey} className="caption selected-message" tabIndex={row.text.length > 220 ? 0 : undefined}>{row.text}</p> :
                <p className="caption">Emotion and sentiment are scored separately.</p>}
            </div>
            <Explanation result={row.result} />
          </section>}
      </div>
    </section>
  );
}

const repo = "https://github.com/mangeshraut712/AI-Powered-Sentiment-Analysis";

export default function Home() {
  const [dark, setDark] = useState(false);
  return (
    <div className={dark ? "app dark" : "app"}>
      <header>
        <div className="wrap row">
          <a className="brand" href="#demo"><span><MessageSquareText /></span>Sentiment</a>
          <nav aria-label="Main">
            <a href="#visualizations"><ChartNoAxesColumn /> Dataset</a>
            <a href="#method"><Info /> How it works</a>
            <a href={repo} aria-label="GitHub repository"><Github /></a>
            <button aria-label={dark ? "Use light theme" : "Use dark theme"} onClick={() => setDark(!dark)}>
              {dark ? <Sun /> : <Moon />}
            </button>
          </nav>
        </div>
      </header>
      <main className="wrap">
        <Analyzer />
        <Insights />
      </main>
      <footer className="wrap row">
        <span>DSCI-521 · Drexel University</span>
        <a href={repo}><Github /> Source code</a>
      </footer>
    </div>
  );
}
