// Serves just the UI in a normal browser with sample data (src/renderer/src/dev/mock.ts),
// for working on the design without Electron or Python. Run: npm run preview:ui
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  root: fileURLToPath(new URL("./src/renderer", import.meta.url)),
  plugins: [react()],
  server: { port: 5199, strictPort: true },
});
