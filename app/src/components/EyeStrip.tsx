import { useState } from 'react'
import type { JobView } from '../hooks/useJob'
import { personLabel, shortNote } from '../utils/view'
import type { Pick } from './EyeInspector'
import Panel from './Panel'
import { CameraIcon, EyeIcon, ImageIcon } from './icons'

const SIDES = [
  { key: 'left', label: 'Left eye' },
  { key: 'right', label: 'Right eye' },
]
const PER_EYE = 5
const MODES = [
  { key: 'tracking', label: 'Iris map' },
  { key: 'original', label: 'Original' },
  { key: 'best', label: 'Best' },
] as const

type Mode = (typeof MODES)[number]['key']
type Slot = { image: string; label: string; rank: number | null }
type Props = {
  view: JobView
  people: number[]
  person: number | null
  pick: Pick | null
  onPick: (id: number) => void
  onSelect: (p: Pick) => void
}

function slotsFor(view: JobView, person: number | null, side: string, mode: Mode): Slot[] {
  if (person === null) return []
  const done = view.result?.people.find((p) => p.person === person)
  if (done) {
    return done.captures.filter((c) => c.side === side).slice(0, PER_EYE).map((c, rank) => ({
      image: mode === 'tracking' ? c.iris : c.image,
      label: `${side} eye, ${c.grade}, ${c.t.toFixed(1)} s`,
      rank,
    }))
  }
  return view.eyes.filter((e) => e.person === person && e.side === side && e.accepted && e.image).slice(-PER_EYE)
    .map((e) => ({ image: e.image ?? '', label: `${side} eye, ${e.grade}, ${e.t.toFixed(1)} s`, rank: null }))
}

function rejectedNote(view: JobView, person: number | null, side: string): string {
  if (person === null) return ''
  const counts = new Map<string, number>()
  let total = 0
  for (const e of view.eyes) {
    if (e.person === person && e.side === side && !e.accepted && e.box) {
      const reason = shortNote(e.note)
      counts.set(reason, (counts.get(reason) ?? 0) + 1)
      total += 1
    }
  }
  if (!total) return ''
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0]
  return `${total} rejected, mostly ${top}`
}

export default function EyeStrip({ view, people, person, pick, onPick, onSelect }: Props) {
  const [mode, setMode] = useState<Mode>('tracking')
  const isOn = (side: string, rank: number | null) =>
    rank !== null && pick?.person === person && pick?.side === side && pick?.rank === rank

  const right = (
    <div className="strip-tools">
      {people.length > 1 && (
        <div className="person-tabs" role="group" aria-label="Person">
          {people.map((id) => (
            <button key={id} type="button" className={`tab ${id === person ? 'on' : ''}`} onClick={() => onPick(id)}>
              {personLabel(view, id)}
            </button>
          ))}
        </div>
      )}
      <div className="person-tabs" role="group" aria-label="View">
        {MODES.map((m) => (
          <button key={m.key} type="button" className={`tab ${m.key === mode ? 'on' : ''}`} aria-pressed={m.key === mode}
            onClick={() => setMode(m.key)}>
            {m.label}
          </button>
        ))}
      </div>
    </div>
  )

  if (mode === 'best') {
    return (
      <Panel title="Eye pictures" icon={<CameraIcon size={18} />} right={right} className="eye-strip">
        <div className="best-eyes">
          {SIDES.map((side) => {
            const best = slotsFor(view, person, side.key, 'original')[0]
            return (
              <figure className="best-eye" key={side.key}>
                {best ? <img src={best.image} alt={`Best ${best.label}`} /> : <div className="eye-slot"><ImageIcon size={28} /></div>}
                <figcaption className={`eye-label ${side.key}`}>
                  <EyeIcon size={22} />
                  <strong>Best {side.label.toLowerCase()}</strong>
                </figcaption>
              </figure>
            )
          })}
        </div>
      </Panel>
    )
  }

  return (
    <Panel title="Eye pictures" icon={<CameraIcon size={18} />} right={right} className="eye-strip">
      {SIDES.map((side) => {
        const slots = slotsFor(view, person, side.key, mode)
        const note = rejectedNote(view, person, side.key)
        return (
          <div className="eye-row" key={side.key}>
            <div className={`eye-label ${side.key}`}>
              <EyeIcon size={26} />
              <div>
                <strong>{side.label}</strong>
                <span className="mono">{slots.length} / {PER_EYE}</span>
              </div>
            </div>
            <div className="eye-slots">
              {Array.from({ length: PER_EYE }, (_, i) => {
                const slot = slots[i]
                if (slot && slot.rank !== null && person !== null) {
                  return (
                    <button key={i} type="button" className={`eye-slot ${isOn(side.key, slot.rank) ? 'on' : ''}`}
                      title={slot.label} onClick={() => onSelect({ person, side: side.key, rank: slot.rank as number })}>
                      <img src={slot.image} alt={slot.label} />
                    </button>
                  )
                }
                return (
                  <div className="eye-slot" key={i}>
                    {slot ? <img src={slot.image} alt={slot.label} title={slot.label} />
                      : i === slots.length && note ? <span className="slot-note">{note}</span>
                        : <ImageIcon size={22} />}
                  </div>
                )
              })}
            </div>
          </div>
        )
      })}
    </Panel>
  )
}