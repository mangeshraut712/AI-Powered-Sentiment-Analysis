import type { EmotionName } from "@/analysis/demo-analyzer";

export const colors: Record<EmotionName, string> = {
  Happiness: "#ffca3a",
  Worry: "#bd9af7",
  Sadness: "#80bef7",
  Neutral: "#b6c5ca",
  Anger: "#ff8061",
  Surprise: "#84ddc3",
  Love: "#ff99bc",
};

const expression = {
  Happiness: <path d="M-24 7 Q0 42 24 7" />,
  Anger: <path d="M-18 23 Q0 4 18 23 M-28 -23 L-12 -17 M28 -23 L12 -17" />,
  Love: <path d="M-18 10 Q0 34 18 10" />,
  Sadness: <path d="M-19 22 Q0 1 19 22 M-29 -17 L-15 -23 M29 -17 L15 -23" />,
  Worry: <path d="M-16 18 q4 -10 10 -2 t10 0 t11 1 M-28 -17 L-15 -23 M29 -17 L15 -23" />,
  Neutral: <path d="M-14 16 H14" />,
  Surprise: <ellipse cx="0" cy="16" rx="9" ry="11" fill="currentColor" />,
};

function Star({ x, y, size }: { x: number; y: number; size: number }) {
  return (
    <path fill="currentColor" transform={`translate(${x} ${y}) scale(${size})`}
      d="M0 -16 Q2 -2 13 0 Q2 2 0 16 Q-2 2 -13 0 Q-2 -2 0 -16" />
  );
}

export function EmotionArt({ name }: { name: EmotionName }) {
  const color = colors[name];
  return (
    <svg viewBox="0 0 300 180" className="portrait" aria-hidden="true">
      <ellipse cx="150" cy="167" rx="65" ry="6" opacity=".09" fill="currentColor" />
      <Star x={48} y={52} size={1.1} />
      <Star x={67} y={32} size={0.5} />
      <Star x={252} y={110} size={0.85} />
      <g stroke="currentColor" strokeWidth="3" strokeLinecap="round">
        <path d="M56 117 l-10 6 M68 127 l-6 11 M233 47 l8 -12 M242 57 l14 -5" />
      </g>
      <g transform="translate(150 84) rotate(-9)" color="#1c2230">
        {/* A single scalloped silhouette under the face, with an offset ink shadow. */}
        {[5, 0].map((y) => (
          <g key={y} transform={`translate(0 ${y})`} fill={y ? "currentColor" : color}>
            <path stroke="currentColor" strokeWidth="3.5" strokeLinejoin="round"
              d="M0 -67 q23 -21 35 8 q30 -6 25 24 q29 12 8 35 q21 23 -8 35 q5 30 -25 24 q-12 29 -35 8 q-23 21 -35 -8 q-30 6 -25 -24 q-29 -12 -8 -35 q-21 -23 8 -35 q-5 -30 25 -24 q12 -29 35 -8Z" />
          </g>
        ))}
        <g fill="currentColor">
          {[-1, 1].map((side) => (
            <g key={side} transform={`scale(${side} 1)`}>
              {name === "Love" ?
                <path d="M21 1 C-5 -17 18 -27 21 -16 C24 -27 47 -17 21 1" /> :
                <ellipse cx="21" cy="-6" rx="5.4" ry="10" />}
              <ellipse cx="37" cy="9" rx="9" ry="5" fill="#ff633f" opacity=".5" />
            </g>
          ))}
        </g>
        <g stroke="currentColor" strokeWidth="5" strokeLinecap="round" fill="none">
          {expression[name]}
        </g>
      </g>
    </svg>
  );
}
