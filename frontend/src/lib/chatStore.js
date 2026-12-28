// Chat state lives outside React components so it survives route changes (Overview -> Documents -> Chat),
// and an answer that arrives while you are on another page still lands in the thread.
import { useSyncExternalStore } from "react";
import { ask, demoAnswer } from "./api.js";

const KEY = "documind.chat.v1";
let state = { messages: [], busy: false };
try {
  const saved = JSON.parse(sessionStorage.getItem(KEY) || "null");
  if (saved && Array.isArray(saved.messages)) state.messages = saved.messages;
} catch {
  /* sessionStorage unavailable: keep in memory only */
}
const listeners = new Set();

function set(next) {
  state = { ...state, ...next };
  try {
    sessionStorage.setItem(KEY, JSON.stringify({ messages: state.messages }));
  } catch {
    /* ignore */
  }
  listeners.forEach((l) => l());
}

export function useChat() {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => listeners.delete(cb);
    },
    () => state
  );
}

export function clearChat() {
  if (!state.busy) set({ messages: [] });
}

export async function sendQuestion(text, connected) {
  const question = text.trim();
  if (!question || state.busy) return;
  set({ messages: [...state.messages, { role: "user", text: question }], busy: true });
  try {
    const data = connected ? await ask(question) : demoAnswer(question);
    set({ messages: [...state.messages, { role: "ai", data }], busy: false });
  } catch (err) {
    set({ messages: [...state.messages, { role: "error", text: err.message }], busy: false });
  }
}
