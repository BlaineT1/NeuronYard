import type { NeuronYardApi } from "../../preload";

declare global {
  interface Window {
    ny: NeuronYardApi;
  }
}

export {};
