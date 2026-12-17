import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// base "./" -> the built site works from any sub-path (GitHub Pages project sites, Netlify, a USB stick).
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    chunkSizeWarningLimit: 600,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (!id.includes("node_modules")) return undefined;
          if (/node_modules\/(react|react-dom|scheduler)\//.test(id)) return "vendor-react";
          if (/node_modules\/(recharts|d3-[^/]+|victory-vendor|lodash|react-smooth|recharts-scale|decimal\.js-light|internmap|eventemitter3|react-transition-group|fast-equals|tiny-invariant|clsx|prop-types|react-is)\//.test(id)) return "vendor-charts";
          return undefined; // jspdf & friends stay lazy
        },
      },
    },
  },
});
