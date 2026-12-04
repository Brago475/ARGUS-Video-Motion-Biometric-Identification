import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { candidateScore, type Candidate, type Found } from '../utils/candidates'
import { verdict, type Side } from '../utils/target'
import ArgusBadge from './ArgusBadge'

type Props = { found: Found; side: Side; who: string; onDone: () => void }

const MIN_MS = 1500
const PER_ITEM_MS = 50
const MAX_MS = 2600
const QUICK_MS = 200
const FOLD_MS = 450
const TILES = 16
const CLOSEST = 4
const TILE_S = 0.55

/** Arrival order that alternates weak and strong candidates, so the closest list keeps re-sorting. */
function arrivals(items: Candidate[]): Candidate[] {
  const out: Candidate[] = []
  for (let lo = 0, hi = items.length - 1; lo <= hi; lo += 1, hi -= 1) {
    out.push(items[hi])
    if (lo !== hi) out.push(items[lo])
  }
  return out
}

/** Plays a finished search: eyes run through the scanner, the closest matches sort in, then the strip folds away. */
export default function ScanAnimation({ found, side, who, onDone }: Props) {
  const [progress, setProgress] = useState(0)
  const [folding, setFolding] = useState(false)
  const done = useRef(onDone)

  useEffect(() => {
    done.current = onDone
  }, [onDone])

  const items = found.items
  const order = useMemo(() => arrivals(items), [items])
  const tiles = useMemo(() => items.filter((c) => c.eye).slice(0, TILES), [items])

  useEffect(() => {
    if (!items.length) {
      done.current()
      return
    }
    const quick = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    const total = quick ? QUICK_MS : Math.min(MAX_MS, MIN_MS + items.length * PER_ITEM_MS)
    const start = performance.now()
    let frame = 0
    let timer = 0
    const tick = (now: number) => {
      const k = Math.min(1, (now - start) / total)
      setProgress(k)
      if (k < 1) {
        frame = window.requestAnimationFrame(tick)
        return
      }
      setFolding(true)
      timer = window.setTimeout(() => done.current(), quick ? 0 : FOLD_MS)
    }
    frame = window.requestAnimationFrame(tick)
    return () => {
      window.cancelAnimationFrame(frame)
      window.clearTimeout(timer)
    }
  }, [items])

  const seen = order.slice(0, Math.ceil(progress * order.length))
  const closest = [...seen]
    .sort((a, b) => (candidateScore(b, side) ?? -1) - (candidateScore(a, side) ?? -1))
    .slice(0, CLOSEST)
  const count = Math.round(progress * found.checked)
  const strip = { '--ss-s': `${Math.max(4, tiles.length * TILE_S * 2)}s` } as CSSProperties

  return (
    <div className={`ss ${folding ? 'fold' : ''}`} aria-live="polite">
      <div className="ss-head">
        <ArgusBadge size={30} animated={!folding} />
        <div className="ss-title">
          <strong>{found.scope === 'all' ? 'Searching every upload' : 'Searching saved people'}</strong>
          <span className="hint">
            Comparing {who}&apos;s eyes with {found.checked} {found.checked === 1 ? 'person' : 'people'}
          </span>
        </div>
        <span className="mono ss-count">{count} / {found.checked}</span>
      </div>
      <span className="ss-progress"><span style={{ width: `${progress * 100}%` }} /></span>

      <div className="ss-scanner" aria-hidden="true">
        <div className="ss-strip" style={strip}>
          {[...tiles, ...tiles].map((c, i) => <img key={`${c.key}-${i}`} src={c.eye as string} alt="" />)}
        </div>
        <span className="ss-frame">
          <i /><i /><i /><i />
          <b className="ss-line" />
        </span>
      </div>

      <div className="ss-closest">
        <span className="hint">Closest so far, sorted as they come in</span>
        <ul>
          {closest.map((c, i) => {
            const score = candidateScore(c, side)
            const v = verdict(score, found.line, false, c.decidable)
            return (
              <li key={c.key} className="ss-row">
                <span className="ml-rank mono">{i + 1}</span>
                {c.eye ? <img className="ml-eye" src={c.eye} alt="" /> : <span className="ml-eye" />}
                <span className="ml-who">
                  <span className="ml-name">
                    <strong className="mono">{c.id}</strong>
                    <span className={`ml-badge tone-${v.tone}`}>{v.label}</span>
                  </span>
                  <span className="hint">{c.name || c.detail}</span>
                </span>
                <span className="ml-score">
                  <strong className={`tone-${v.tone}`}>{score !== null ? score.toFixed(2) : '-'}</strong>
                  <span className="ml-bar"><span className={`fill-${v.tone}`} style={{ width: `${Math.max(0, Math.min(1, score ?? 0)) * 100}%` }} /></span>
                </span>
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}