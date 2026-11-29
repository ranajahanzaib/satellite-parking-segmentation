import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  turbopack: {},
  async rewrites() {
    const api = process.env.PARKSEG_API_INTERNAL ?? "http://127.0.0.1:8001";
    return [
      { source: "/api/research/:path*", destination: `${api}/api/v1/:path*` },
    ];
  },
  webpack(config) {
    config.watchOptions = {
      ...config.watchOptions,
      ignored: [
        "**/.git/**",
        "**/.venv/**",
        "**/data/**",
        "**/artifacts/**",
        "**/node_modules/**",
      ],
    };
    return config;
  },
};

export default nextConfig;
