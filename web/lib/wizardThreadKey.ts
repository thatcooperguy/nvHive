// The React key of the Wizard thread on the chat home (app/page.tsx).
//
// A key change remounts the thread, which is how the page shows a different
// conversation or a clean one. The thread must NOT remount when it creates its
// own conversation on the first message: the thread is already showing that
// conversation, and a remount at that moment aborts the answer that is
// streaming and resumes a row that has no messages yet — the first question a
// new user asks vanishes and the empty state comes back. (0.47.0's release
// commit keyed the thread on the active conversation id and did exactly that.)
//
// So the key is its own piece of state with three events:
//   adopt  the mounted thread created its conversation; remember the id, keep the key
//   open   the user opened a thread (sidebar, deep link); remount unless it is the one shown
//   fresh  New Chat, leaving Wizard mode, or deleting the open thread; always remount clean

export interface ThreadKeyState {
  /** What `<WizardThread key=…>` receives. */
  key: string;
  /** Counts `fresh` events so each clean thread gets a key of its own. */
  seq: number;
  /** The conversation the mounted thread is showing, or null for a clean one. */
  shownId: string | null;
}

export type ThreadKeyEvent =
  | { type: 'adopt'; id: string }
  | { type: 'open'; id: string }
  | { type: 'fresh' };

export const initialThreadKey: ThreadKeyState = { key: 'new-0', seq: 0, shownId: null };

export function reduceThreadKey(state: ThreadKeyState, event: ThreadKeyEvent): ThreadKeyState {
  switch (event.type) {
    case 'adopt':
      return state.shownId === event.id ? state : { ...state, shownId: event.id };
    case 'open':
      return state.shownId === event.id ? state : { ...state, key: event.id, shownId: event.id };
    case 'fresh': {
      const seq = state.seq + 1;
      return { key: `new-${seq}`, seq, shownId: null };
    }
  }
}
