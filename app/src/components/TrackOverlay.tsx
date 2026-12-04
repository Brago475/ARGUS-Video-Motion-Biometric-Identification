import type { FrameEvent, Iris, Rect } from '../api'
import type { JobView } from '../hooks/useJob'
import { eyeNotesAt, lookAt, overlayLabel, shortNote } from '../utils/view'

export type Layers = { people: boolean; head: boolean; eyes: boolean; iris: boolean; notes: boolean }

export const ALL_LAYERS: Layers = { people: true, head: true, eyes: true, iris: true, notes: true }

type Props = {
  view: JobView
  frame: FrameEvent
  time: number
  layers?: Layers
  only?: number | null
  onPerson?: (id: number) => void
}

const SIDES = ['right', 'left'] as const

/** Four corner brackets around a box. */
function corners([x1, y1, x2, y2]: Rect, len: number): string {
  return [
    `M${x1} ${y1 + len}V${y1}H${x1 + len}`,
    `M${x2 - len} ${y1}H${x2}V${y1 + len}`,
    `M${x1} ${y2 - len}V${y2}H${x1 + len}`,
    `M${x2 - len} ${y2}H${x2}V${y2 - len}`,
  ].join('')
}

function IrisLock({ iris, fs }: { iris: Iris; fs: number }) {
  const [cx, cy, d] = iris
  const r = Math.max(d / 2, 2)
  const t1 = r * 1.35
  const t2 = r * 1.75
  return (
    <g>
      <circle cx={cx} cy={cy} r={r * 1.3} className="iris-outer" vectorEffect="non-scaling-stroke" />
      <circle cx={cx} cy={cy} r={r} className="iris-ring" vectorEffect="non-scaling-stroke" />
      <circle cx={cx} cy={cy} r={r * 0.38} className="pupil-ring" vectorEffect="non-scaling-stroke" />
      <path className="iris-ticks" vectorEffect="non-scaling-stroke"
        d={`M${cx} ${cy - t2}V${cy - t1}M${cx} ${cy + t1}V${cy + t2}M${cx - t2} ${cy}H${cx - t1}M${cx + t1} ${cy}H${cx + t2}`} />
      <text x={cx + t2 * 0.8} y={cy + t2 + fs * 0.6} fontSize={fs * 0.6} className="iris-size">
        iris {Math.round(d)} px
      </text>
    </g>
  )
}

/** Boxes, chips, head and eye brackets and iris rings over the video; only one person when following. Chips open a person's card. */
export default function TrackOverlay({ view, frame, time, layers = ALL_LAYERS, only = null, onPerson }: Props) {
  const notes = eyeNotesAt(view.eyes, time)
  const looks = lookAt(view.eyes, time)
  const fs = frame.size[0] / 50

  return (
    <svg className="overlay" viewBox={`0 0 ${frame.size[0]} ${frame.size[1]}`} preserveAspectRatio="xMidYMid meet" aria-hidden="true">
      {frame.people.filter((p) => only === null || p.id === only).map((p) => {
        const [x1, y1, x2, y2] = p.box
        const look = looks.get(p.id)
        const note = notes.get(p.id)
        const label = overlayLabel(view, p.id)
        const chipY = Math.max(0, y1 - fs * 1.6)
        const idY = y1 + fs * 0.25
        const face = look?.face
        return (
          <g key={p.id}>
            {layers.people && (
              <>
                <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} className="box-person" vectorEffect="non-scaling-stroke" />
                <g className={onPerson ? 'chip-hit' : undefined} onClick={onPerson ? () => onPerson(p.id) : undefined}>
                  <rect x={x1} y={chipY} width={label.top.length * fs * 0.62 + fs} height={fs * 1.4} rx={fs * 0.3} className="chip" />
                  <text x={x1 + fs * 0.5} y={chipY + fs * 1.03} fontSize={fs} className="chip-text">{label.top}</text>
                  {label.under && (
                    <>
                      <rect x={x1} y={idY} width={label.under.length * fs * 0.5 + fs * 0.8} height={fs * 1.15} rx={fs * 0.25} className="chip-id" vectorEffect="non-scaling-stroke" />
                      <text x={x1 + fs * 0.4} y={idY + fs * 0.85} fontSize={fs * 0.8} className="chip-id-text">{label.under}</text>
                    </>
                  )}
                </g>
              </>
            )}
            {layers.head && face && (
              <path className="face-brackets" vectorEffect="non-scaling-stroke"
                d={corners(face, Math.min(face[2] - face[0], face[3] - face[1]) * 0.18)} />
            )}
            {SIDES.map((side) => {
              const eye = look?.[side]
              if (!eye?.box) return null
              const b = eye.box
              return (
                <g key={side} className={`eye ${side}`}>
                  {layers.eyes && (
                    <>
                      <path className="eye-brackets" vectorEffect="non-scaling-stroke"
                        d={corners(b, Math.min(b[2] - b[0], b[3] - b[1]) * 0.28)} />
                      <text x={b[0]} y={b[1] - fs * 0.3} fontSize={fs * 0.9} className="eye-tag">
                        {side === 'right' ? 'R' : 'L'}
                      </text>
                    </>
                  )}
                  {layers.iris && eye.iris && <IrisLock iris={eye.iris} fs={fs} />}
                </g>
              )
            })}
            {layers.notes && note && (
              <text x={x1 + fs * 0.4} y={y2 - fs * 0.6} fontSize={fs * 0.85}
                className={`tag-note ${note.accepted ? 'kept' : 'rejected'}`}>
                {note.side} eye: {shortNote(note.note)}
              </text>
            )}
          </g>
        )
      })}
    </svg>
  )
}