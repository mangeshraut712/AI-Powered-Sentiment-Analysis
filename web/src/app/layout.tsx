import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI-Powered Sentiment Analysis",
  description:
    "Analyze English text, compare messages and inspect matched words in this on-device demo of the DSCI-521 sentiment analysis project.",
  keywords: ["sentiment analysis", "emotion detection", "NLP", "machine learning", "AI"],
  metadataBase: new URL("https://mangeshraut712.github.io/AI-Powered-Sentiment-Analysis/"),
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>
        {children}
      <script dangerouslySetInnerHTML={{ __html: `(() => {
  const now = Date.now();
  if (now < Date.parse('2026-12-06T16:30:00Z') || now >= Date.parse('2027-01-05T16:30:00Z')) return;
  if (location.hostname !== 'mangeshraut712.github.io' || !location.pathname.startsWith('/AI-Powered-Sentiment-Analysis/')) return;
  if (navigator.globalPrivacyControl || navigator.doNotTrack === '1' || navigator.webdriver) return;
  function countVisibleLoad() {
    if (document.visibilityState !== 'visible') return;
    document.removeEventListener('visibilitychange', countVisibleLoad);
    fetch('https://ruugmnbhnxjhpgruwbym.supabase.co/rest/v1/rpc/pages_load_dec26', {
      method: 'POST', credentials: 'omit', referrerPolicy: 'no-referrer',
      headers: { 'Content-Type': 'application/json', apikey: 'sb_publishable_00p1XBidZT370zLjO2VDQg_NSZRbodS' },
      body: JSON.stringify({ site_code: 'sentiment' }), keepalive: true
    }).catch(() => {});
  }
  document.addEventListener('visibilitychange', countVisibleLoad);
  countVisibleLoad();
})();` }} />
      </body>
    </html>
  );
}
