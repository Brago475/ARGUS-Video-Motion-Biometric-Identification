import type { JobView } from '../hooks/useJob'
import { personLabel } from '../utils/view'
import Panel from './Panel'
import { CameraIcon, EyeIcon, ImageIcon } from './icons'

const SIDES = [
  { key: 'left', label: 'Left eye' },
  { key: 'right', label: 'Right eye' },
]
const PER_EYE = 5

type Slot = { image: string; label: string }
type Props = { view: JobView; people: number[]; person: number | null; onPick: (id: number) => void }

function slotsFor(view: JobView, person: number | null, side: string): Slot[] {
  if (person === null) return []
  const done = view.result?.people.find((p) => p.person === person)
  if (done) {
    return done.captures.filter((c) => c.side === side).slice(0, PER_EYE)
      .map((c) => ({ image: c.iris, label: `${side} eye, ${c.grade}, ${c.t.toFixed(1)} s` }))
  }
  return view.eyes.filter((e) => e.person === person && e.side === side && e.accepted && e.image).slice(-PER_EYE)
    .map((e) => ({ image: e.image ?? '', label: `${side} eye, ${e.grade}, ${e.t.toFixed(1)} s` }))
}

export default function EyeStrip({ view, people, person, onPick }: Props) {
  const right = people.length > 1 ? (
    <div className="person-tabs" role="group" aria-label="Person">
      {people.map((id) => (
        <button key={id} type="button" className={`tab ${id === person ? 'on' : ''}`} onClick={() => onPick(id)}>
          {personLabel(view, id)}
        </button>
      ))}
    </div>
  ) : (
    <span className="hint">{view.result ? 'best pictures, iris in green' : `right and left, up to ${PER_EYE} each`}</span>
  )

  return (
    <Panel title="Eye pictures" icon={<CameraIcon size={22} />} right={right}>
      {SIDES.map((side) => {
        const slots = slotsFor(view, person, side.key)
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
              {Array.from({ length: PER_EYE }, (_, i) => (
                <div className="eye-slot" key={i}>
                  {slots[i] ? <img src={slots[i].image} alt={slots[i].label} title={slots[i].label} /> : <ImageIcon size={22} />}
                </div>
              ))}
            </div>
          </div>
        )
      })}
    </Panel>
  )
}