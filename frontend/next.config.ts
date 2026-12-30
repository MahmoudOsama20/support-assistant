import type { NextConfig } from "next";

/** RECORDED_DEMO=1 builds the public demo instead: only the files *.demo.tsx of app/, as plain files for GitHub Pages in out/. */
const demo: NextConfig = { output: "export", basePath: "/support-assistant", pageExtensions: ["demo.tsx"] };
const app: NextConfig = { cacheComponents: true, partialPrefetching: true };

const nextConfig: NextConfig = {
  ...(process.env.RECORDED_DEMO ? demo : app),
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
