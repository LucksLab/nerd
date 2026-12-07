import { defineConfig } from "vitest/config";
import { svelte } from "@sveltejs/vite-plugin-svelte";
import { fileURLToPath } from "node:url";

const fixtures = fileURLToPath(new URL("../docs/design/fixtures", import.meta.url));

// The built app ships inside the Python package (nerd/webui/dist), so lab
// members never need Node. `nerd ui` serves it.
export default defineConfig({
  plugins: [svelte()],
  base: "./",
  resolve: { alias: { $fixtures: fixtures } },
  server: { fs: { allow: [".", fixtures] }, port: 5174 },
  build: { outDir: "../nerd/webui/dist", emptyOutDir: true, chunkSizeWarningLimit: 900 },
  test: { include: ["src/**/*.test.ts"], environment: "node" },
});
