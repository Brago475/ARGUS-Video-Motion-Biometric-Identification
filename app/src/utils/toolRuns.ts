import type { AskAction, AskCard, AskReply } from '../aiApi'

/** A tool run shown in the Ask ARGUS log. */
export type ToolTurn = { role: 'assistant'; content: string; reply?: AskReply; tool: true; failed?: boolean }

type Listener = (turn: ToolTurn) => void
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Facts = Record<string, any>

const listeners = new Set<Listener>()

/** Listens for tool runs; returns the function that stops listening. */
export function onToolRun(fn: Listener): () => void {
  listeners.add(fn)
  return () => {
    listeners.delete(fn)
  }
}

export function emitToolRun(turn: ToolTurn) {
  listeners.forEach((fn) => fn(turn))
}

/** Video time like 1:20.5; never read as minutes by the tools. */
export function stampTime(t: number): string {
  const m = Math.floor(t / 60)
  return `${m}:${(t - m * 60).toFixed(1).padStart(4, '0')}`
}

const n2 = (v: unknown) => (typeof v === 'number' ? v.toFixed(2) : '-')

/** One plain sentence about a tool's result. */
export function toolSummary(name: string, r: Facts): string {
  if (r.error) return String(r.error)
  switch (name) {
    case 'take_picture': {
      const base = r.eye_found
        ? `${r.person} ${r.eye} eye at ${r.time}: iris ${r.iris_px} px, quality ${r.quality}, ` +
          (r.big_enough_to_decide ? 'big enough to decide.' : `too small to decide (needs ${r.needed_px} px).`)
        : `${r.person} at ${r.time}: no eye found, so the head area is shown enlarged.`
      return r.note ? `${base} ${r.note}.` : base
    }
    case 'zoom_box':
      return r.eye_found
        ? `Your box at ${stampTime(r.t)}: ${r.side} eye, iris ${r.iris_px} px, quality ${r.grade}, ` +
          (r.big_enough ? 'big enough to decide.' : `too small to decide (needs ${r.needed_px} px).`)
        : `Your box at ${stampTime(r.t)}: ${r.reason}.`
    case 'show_frame':
      return `${r.video} at ${r.time}: ${r.people_boxed?.length ? `${r.people_boxed.join(', ')} in view` : 'no one tracked'}.`
    case 'get_identity':
      if (r.same_person) return `${r.person} is ${r.recognized_as}, score ${n2(r.best_score)} (match line ${n2(r.match_line)}).`
      if (r.can_decide === false) return `${r.person}: best score ${n2(r.best_score)}, but not enough eye detail to decide.`
      return `${r.person}: no saved ID above the match line; best score ${n2(r.best_score)} of ${r.saved_people_checked} saved people.`
    case 'search_everywhere': {
      const hits = (r.closest ?? []).slice(0, 3)
        .map((h: Facts) => `${h.video} ${h.person} ${n2(h.score)}${h.location && h.location !== 'none' ? ` (${h.location})` : ''}`)
      return hits.length ? `Closest in every upload: ${hits.join(', ')}. Match line ${n2(r.match_line)}.` : 'No other uploads with eye data to search.'
    }
    case 'summarize_video':
      return `${r.video}: ${r.people_tracked} people tracked, ${r.with_usable_eyes} with usable eyes, ` +
        `${r.big_enough_to_decide} big enough to decide.${r.note ? ` ${r.note}` : ''}`
    default:
      return 'Done.'
  }
}

/** A tool run ready for the Ask ARGUS log. */
export function toolTurn(name: string, args: Record<string, string>, result: Facts, cards: AskCard[],
  actions: AskAction[], seconds: number): ToolTurn {
  const text = toolSummary(name, result)
  const error = result.error ? String(result.error) : ''
  return {
    role: 'assistant', content: text, tool: true, failed: !!error && !cards.length,
    reply: { answer: text, steps: [{ tool: name, args, error }], cards, actions, seconds },
  }
}