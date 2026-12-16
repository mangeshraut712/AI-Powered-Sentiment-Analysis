import type { NextConfig } from "next";

const isGithubPages = process.env.GITHUB_PAGES === "true";
const repoName = "AI-Powered-Sentiment-Analysis";

const apiBackend = !isGithubPages && process.env.API_BACKEND_URL;

const nextConfig: NextConfig = {
  ...(apiBackend
    ? {
        allowedDevOrigins: ["127.0.0.1"],
        async rewrites() {
          return [{ source: "/api/:path*", destination: `${apiBackend}/api/:path*` }];
        },
      }
    : { output: "export" as const }),
  trailingSlash: !apiBackend,
  images: { unoptimized: true },
  reactCompiler: true,
  basePath: isGithubPages ? `/${repoName}` : "",
  assetPrefix: isGithubPages ? `/${repoName}/` : undefined,
};

export default nextConfig;
