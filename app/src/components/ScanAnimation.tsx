import { useEffect, useMemo, useRef, useState } from 'react'
import type { Candidate } from '../utils/candidates'

type Props = { items: Candidate[]; checked: number; onDone: () => void }

const MIN_STEPS = 14
const MAX_STEPS = 36
const FIRST_MS = 45
const LAST_MS = 240
const HOLD_MS = 800
const THUMBS = 14

/** Flips through the real candidate eyes, slows down, and lands on the best match. */
export default function ScanAnimation({ items, checked, onDone }: Props) {
  const [step, setStep] = useState(0)
  const [landed, setLanded] = useState(false)
  const done = useRef(onDone)

  useEffect(() => {
    done.current = onDone
  }, [onDone])

  const order = useMemo(() => {
    if (!items.length) return []
    const n = Math.min(MAX_STEPS, Math.max(MIN_STEPS, items.length * 3))
    const seq = Array.from({ length: n - 1 }, (_, i) => items[(i * 7 + 3) % items.length])
    seq.push(items[0])
    return seq
  }, [items])

  useEffect(() => {
    if (!order.length) {
      done.current()
      return
    }
    let i = 0
    let timer = 0
    const next = () => {
      i += 1
      if (i >= order.length) {
        setLanded(true)
        timer = window.setTimeout(() => done.current(), HOLD_MS)
        return
      }
      setStep(i)
      const k = i / order.length
      timer = window.setTimeout(next, FIRST_MS + (LAST_MS - FIRST_MS) * k * k)
    }
    timer = window.setTimeout(next, FIRST_MS)
    return () => window.clearTimeout(timer)
  }, [order])

  const c = order[step]
  if (!c) return null

  return (
    <div className={`scan ${landed ? 'landed' : ''}`} aria-live="polite">
      <div className="scan-eye">
        {c.eye ? <img src={c.eye} alt="" /> : <span className="hint">No picture</span>}
        {!landed && <span className="scan-line" />}
      </div>
      <div className="scan-info">
        <span className="hint">{landed ? (c.decidable ? 'Best match' : 'Closest, eyes too small to decide') : `Checking ${checked} ${checked === 1 ? 'eye pair' : 'people'}`}</span>
        <strong className="mono scan-id">{c.id}</strong>
        <span className="scan-name">{c.name}</span>
        <strong className={`mono scan-score ${landed && c.decidable ? 'tone-good' : ''}`}>{c.score.toFixed(2)}</strong>
      </div>
      <div className="scan-thumbs">
        {items.slice(0, THUMBS).map((x) => (
          x.eye ? <img key={x.key} className={x.key === c.key ? 'on' : ''} src={x.eye} alt="" /> : <span key={x.key} className={`scan-empty ${x.key === c.key ? 'on' : ''}`} />
        ))}
      </div>
    </div>
  )
}