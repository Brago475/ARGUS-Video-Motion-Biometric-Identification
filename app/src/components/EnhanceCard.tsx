import { useEffect, useState } from 'react'
import type { EnhanceCardData } from '../aiApi'
import { clock, pid } from '../utils/view'
import '../styles/enhance.css'

const STEPS = [
  ['frame', 'Frame'],
  ['person', 'Person'],
  ['zoom', 'Your box'],
  ['face', 'Face'],
  ['eye', 'Eye'],
  ['iris', 'Iris map'],
] as const

const STEP_MS = 700

type Props = {
  card: EnhanceCardData
  current: boolean
  onSeek: (t: number) => void
}

/** A picture of one person, or of a box drawn on the frame, zoomed down to the iris, with the eye checks. */
export default function EnhanceCard({ card, current, onSeek }: Props) {
  const steps = STEPS.filter(([key]) => card.images[key])
  const [shown, setShown] = useState(0)
  const [run, setRun] = useState(0)

  useEffect(() => {
    setShown(0)
    const id = window.setInterval(() => {
      setShown((n) => {
        if (n >= steps.length - 1) window.clearInterval(id)
        return Math.min(n + 1, steps.length - 1)
      })
    }, STEP_MS)
    return () => window.clearInterval(id)
  }, [run, steps.length])

  const boxed = !!card.box
  const who = card.person
    ? `${card.video} ${pid(card.person)}${boxed ? ', your box' : ''}`
    : `${card.video}, your box`
  const what = card.eye_found === false ? 'no eye found' : `${card.side} eye`
  const [key, label] = steps[shown] ?? steps[0]
  const verdict = card.big_enough
    ? { text: 'Big enough to decide', tone: 'good' }
    : { text: `Too small to decide, needs ${card.needed_px} px`, tone: 'warn' }
  const saveUrl = card.images.eye ?? card.images.zoom ?? card.images.face
  const fileWho = card.person ? pid(card.person) : 'box'

  return (
    <div className="ak-card en-card">
      <div className="en-stage">
        <img key={`${key}-${run}`} className={`en-big ${key === 'iris' ? 'round' : ''}`} src={card.images[key]} alt={`${label} of ${who}`} />
        <span className="en-label">{label}</span>
      </div>

      <div className="en-strip">
        {steps.map(([k, l], i) => (
          <button
            type="button"
            key={k}
            className={`en-step ${i === shown ? 'on' : ''} ${i > shown ? 'later' : ''}`}
            onClick={() => setShown(i)}
            title={l}
          >
            <img src={card.images[k]} alt={l} />
          </button>
        ))}
      </div>

      <div className="en-facts">
        <strong className="mono">{who}, {what} at {clock(card.t)}</strong>
        <div className="en-grid">
          <span className="hint">Iris</span>
          <span className="mono">{card.iris_px} px</span>
          <span className="hint">Sharpness</span>
          <span className="mono">{card.sharpness ?? '-'}</span>
          <span className="hint">Quality</span>
          <span>{card.grade}</span>
          <span className="hint">Iris found</span>
          <span>{card.iris_found ? `Yes${card.iris_source ? `, ${card.iris_source === 'face mesh' ? 'Face Mesh' : 'At-UNet'}` : ''}` : 'No'}</span>
        </div>
        <span className={`en-verdict ${verdict.tone}`}>{verdict.text}</span>
        {!card.usable && card.reason && <span className="hint">Processing would skip this eye: {card.reason}</span>}
      </div>

      <div className="ak-line">
        <button type="button" className="ak-link" onClick={() => setRun((r) => r + 1)}>Play zoom again</button>
        {saveUrl && (
          <a className="ak-link" href={saveUrl} download={`${card.video}_${fileWho}_${card.side}.png`}>
            Save picture
          </a>
        )}
        <span className="ak-grow" />
        {current && (
          <button type="button" className="ak-link" onClick={() => onSeek(card.t)}>Go to this moment</button>
        )}
      </div>
    </div>
  )
}