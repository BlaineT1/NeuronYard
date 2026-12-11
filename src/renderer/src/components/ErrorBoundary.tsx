import { Component, type ReactNode } from "react";

/**
 * Catches a crash while drawing a screen, so one bad chart or value can't turn
 * the whole window white. Training keeps running in the background either way.
 */
export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: unknown }, { error: Error | null; key: unknown }> {
  state = { error: null as Error | null, key: undefined as unknown };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  static getDerivedStateFromProps(props: { resetKey?: unknown }, state: { error: Error | null; key: unknown }) {
    // Moving to another screen clears the error.
    if (props.resetKey !== state.key) return { error: null, key: props.resetKey };
    return null;
  }

  render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    const text = `${error.message}\n\n${error.stack ?? ""}`;
    return (
      <div className="page narrow">
        <div className="alert bad" role="alert">
          <div className="grow">
            <b>This screen hit an error.</b> Any training run keeps going in the background.
            <pre className="err">{text.slice(0, 2000)}</pre>
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn sm" onClick={() => this.setState({ error: null })}>Try again</button>
              <button className="btn sm ghost" onClick={() => void navigator.clipboard.writeText(text)}>Copy details</button>
              <button className="btn sm ghost" onClick={() => location.reload()}>Reload the window</button>
            </div>
          </div>
        </div>
      </div>
    );
  }
}
