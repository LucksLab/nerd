import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "tests",
  timeout: 30_000,
  use: { baseURL: "http://localhost:5175", viewport: { width: 1440, height: 900 } },
  webServer: { command: "npx vite --port 5175 --strictPort --bypass-lock", url: "http://localhost:5175", reuseExistingServer: true },
});
