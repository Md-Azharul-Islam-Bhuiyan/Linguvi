import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  reactStrictMode: true,
  transpilePackages: [
    "@paraphrase/api-client",
    "@paraphrase/domain",
    "@paraphrase/editor",
    "@paraphrase/pdf-viewer",
    "@paraphrase/ui",
  ],
};

export default nextConfig;
