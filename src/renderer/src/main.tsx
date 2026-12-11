import { createRoot } from "react-dom/client";
import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import { App } from "./App";
import { ErrorBoundary } from "./components/ErrorBoundary";
import "./styles.css";

async function boot() {
  // Designing in a plain browser (npm run preview:ui): no Electron bridge, so use sample data.
  if (import.meta.env.DEV && !("ny" in window)) (await import("./dev/mock")).installMock();
  createRoot(document.getElementById("root")!).render(
    <ErrorBoundary>
      <App />
    </ErrorBoundary>,
  );
}
void boot();
