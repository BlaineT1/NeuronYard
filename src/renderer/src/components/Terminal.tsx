import { useEffect, useRef } from "react";
import { Terminal as XTerm } from "@xterm/xterm";
import { FitAddon } from "@xterm/addon-fit";
import "@xterm/xterm/css/xterm.css";

/** A read-only terminal that shows `chunks` (ANSI text), appending as the array grows. */
export function Terminal({ chunks, className }: { chunks: string[]; className?: string }) {
  const host = useRef<HTMLDivElement>(null);
  const term = useRef<XTerm | null>(null);
  const written = useRef(0);
  const source = useRef<string[] | null>(null);

  useEffect(() => {
    const t = new XTerm({
      convertEol: false,
      disableStdin: true,
      cursorBlink: false,
      cursorStyle: "bar",
      fontFamily: "'Geist Mono Variable', 'Cascadia Mono', Consolas, monospace",
      fontSize: 12.5,
      lineHeight: 1.35,
      scrollback: 5000,
      theme: {
        background: "#07080b",
        foreground: "#c8ccd6",
        cursor: "#07080b",
        selectionBackground: "#3a3470",
        black: "#2a2d36",
        brightBlack: "#5d6474",
        red: "#ff6b81",
        brightRed: "#ff8fa0",
        green: "#3ddc9a",
        brightGreen: "#6ee7b7",
        yellow: "#ffc14d",
        brightYellow: "#ffd27a",
        blue: "#6d8bff",
        brightBlue: "#93a9ff",
        magenta: "#b39dff",
        brightMagenta: "#cbbcff",
        cyan: "#2dd4ee",
        brightCyan: "#86e7f7",
        white: "#c8ccd6",
        brightWhite: "#ffffff",
      },
    });
    const fit = new FitAddon();
    t.loadAddon(fit);
    t.open(host.current!);
    const refit = () => {
      try {
        fit.fit();
      } catch {
        /* hidden */
      }
    };
    refit();
    const ro = new ResizeObserver(refit);
    ro.observe(host.current!);
    term.current = t;
    written.current = 0;
    source.current = null;
    return () => {
      ro.disconnect();
      t.dispose();
      term.current = null;
    };
  }, []);

  useEffect(() => {
    const t = term.current;
    if (!t) return;
    if (source.current !== chunks || chunks.length < written.current) {
      // A different stream (new run): start over.
      if (source.current !== null && source.current !== chunks) {
        t.reset();
        written.current = 0;
      }
      source.current = chunks;
    }
    if (chunks.length > written.current) {
      t.write(chunks.slice(written.current).join(""));
      written.current = chunks.length;
    }
  });

  return <div ref={host} className={`terminal ${className ?? ""}`} />;
}
