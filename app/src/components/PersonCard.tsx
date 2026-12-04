import { useEffect, useMemo, useRef, useState } from 'react'
import type { PersonRef } from '../api'
import { useFaceCrops, type Shot } from '../hooks/useFaceCrops'
import type { JobView } from '../hooks/useJob'
import { bestOf, faceShot } from '../utils/target'
import { pid, savedId } from '../utils/view'
import { CheckIcon, ChevronIcon, CloseIcon, InfoIcon, UserIcon } from './icons'
import '../styles/personcard.css'

type Props = {
  view: JobView
  person: number
  onPerson: (id: number) => void
  onClose: () => void
  onJump?: (t: number) => void
  onCompare?: (a: PersonRef) => void
  compareLabel?: string
}

const FACE_PX = 240
const DECIDE_PX = 10
const SIDES = [['right', 'Best right eye'], ['left', 'Best left eye']] as const
const TONES: Record<string, string> = { high: 'good', medium: 'mid' }

const stamp = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`

/** A closer look at one tracked person: face, ID, best right and left eye with iris maps, and whether the eyes are big enough to decide. */
export default function PersonCard({ view, person, onPerson, onClose, onJump, onCompare, compareLabel = 'Open in Compare' }: Props) {
  const box = useRef<HTMLElement>(null)
  const [all, setAll] = useState(false)
  const jobId = view.info?.id ?? null
  const people = useMemo(() => view.result?.people ?? [], [view.result])
  const index = people.findIndex((x) => x.person === person)
  const p = people[index]

  const saved = p?.face ?? null
  const shots = useMemo<Shot[]>(() => {
    if (saved) return []
    const s = faceShot(view, person)
    return s ? [{ key: 'face', ...s }] : []
  }, [view, person, saved])
  const crops = useFaceCrops(jobId, shots, view.result?.size?.[0] ?? view.frames[0]?.size[0], FACE_PX)
  const face = saved ?? crops.face

  useEffect(() => {
    setAll(false)
    box.current?.focus()
  }, [person])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      else if (e.key === 'ArrowLeft' && index > 0) onPerson(people[index - 1].person)
      else if (e.key === 'ArrowRight' && index >= 0 && index < people.length - 1) onPerson(people[index + 1].person)
    }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  }, [index, people, onClose, onPerson])

  if (!p || !jobId) return null

  const caps = p.captures
  const px = Math.max(0, ...caps.map((c) => c.iris_px ?? 0))
  const need = p.match?.decide_px ?? DECIDE_PX
  const enough = caps.length > 0 && px >= need
  const id = savedId(p)
  const first = caps[0]
  const where = [view.info?.code, view.info?.location].filter(Boolean).join(', ')

  const eye = (side: string, label: string) => {
    const c = bestOf(caps, side)
    return (
      <div className="pc-eye" key={side}>
        <div className="pc-eye-head">
          <strong>{label}</strong>
          {c && <span className={`pc-grade ${TONES[c.grade] ?? 'low'}`}>{c.grade.toUpperCase()}</span>}
        </div>
        <div className={`pc-eye-pic ${enough ? '' : 'small'}`}>
          {c ? (
            <>
              <img src={c.image} alt={`${label}, ${pid(person)}`} />
              {c.iris && <img className="pc-iris" src={c.iris} alt={`${label}, iris map`} />}
            </>
          ) : <span className="hint">No picture of this eye</span>}
        </div>
        {c && (
          <div className="pc-facts">
            <span>Iris <b className="mono">{c.iris_px ?? '-'} px</b></span>
            <span>Sharpness <b className="mono">{c.sharpness ?? '-'}</b></span>
            <span>At <b className="mono">{stamp(c.t)}</b></span>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="pc-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <section className="pc-card" ref={box} tabIndex={-1} role="dialog" aria-modal="true" aria-label={`Person ${pid(person)}`}>
        <div className="pc-head">
          <strong className="pc-pid mono">{pid(person)}</strong>
          {id ? (
            <span className={`pc-id mono ${p.subject ? '' : 'dim'}`}>{id}</span>
          ) : <span className="pc-id mono none">No saved ID</span>}
          <span className="hint">{p.subject ? 'Saved from this video' : id ? 'Matched to a saved person' : ''}</span>
          <span className="pc-grow" />
          <button type="button" className="pc-icon flip" aria-label="Previous person" disabled={index <= 0}
            onClick={() => onPerson(people[index - 1].person)}><ChevronIcon size={18} /></button>
          <span className="hint mono">{index + 1} of {people.length}</span>
          <button type="button" className="pc-icon" aria-label="Next person" disabled={index >= people.length - 1}
            onClick={() => onPerson(people[index + 1].person)}><ChevronIcon size={18} /></button>
          <button type="button" className="pc-icon pc-close" aria-label="Close" onClick={onClose}><CloseIcon size={18} /></button>
        </div>

        <div className="pc-body">
          <figure className="pc-face">
            <div className="pc-face-pic">
              {face ? <img src={face} alt={`Face of ${pid(person)}`} /> : <span className="pc-noface"><UserIcon size={40} /></span>}
            </div>
            <figcaption className="hint">{first ? `Face at ${stamp(first.t)}` : 'No face picture'}</figcaption>
          </figure>
          {SIDES.map(([side, label]) => eye(side, label))}
        </div>

        <div className="pc-status">
          {enough ? (
            <span className="pc-pill good"><CheckIcon size={16} />Eyes big enough to decide</span>
          ) : (
            <span className="pc-pill"><InfoIcon size={16} />{caps.length ? 'Too small to decide' : 'No usable eye pictures'}</span>
          )}
          <span className="hint">{need} px needed</span>
          <span className="pc-grow" />
          <span className="hint">In view <b className="mono">{stamp(p.first_s)} to {stamp(p.last_s)}</b></span>
          <span className="hint"><b>{caps.length}</b> {caps.length === 1 ? 'picture' : 'pictures'}</span>
          {where && <span className="hint">{where}</span>}
        </div>
        {caps.length > 0 && !enough && (
          <p className="hint pc-note">
            Pictures are enlarged so you can see them. No detail is added, so ARGUS shows scores for this person but gives no same or different call.
          </p>
        )}

        {all && (
          <div className="pc-all" aria-label="All kept pictures">
            {caps.map((c) => (
              <button key={c.image} type="button" className="pc-thumb" disabled={!onJump}
                title={`${c.side} eye, ${stamp(c.t)}, iris ${c.iris_px ?? '-'} px`} onClick={() => onJump?.(c.t)}>
                <img src={c.image} alt={`${c.side} eye at ${stamp(c.t)}`} />
                <span className={`pc-side ${c.side}`}>{c.side === 'right' ? 'R' : 'L'}</span>
              </button>
            ))}
          </div>
        )}

        <div className="pc-actions">
          {onJump && first && <button type="button" className="btn-primary" onClick={() => onJump(first.t)}>Jump to best eye</button>}
          {onCompare && caps.length > 0 && (
            <button type="button" className="btn-ghost" onClick={() => onCompare({ job: jobId, person })}>{compareLabel}</button>
          )}
          <span className="pc-grow" />
          {caps.length > 0 && (
            <button type="button" className="btn-ghost" aria-expanded={all} onClick={() => setAll(!all)}>
              {all ? 'Hide pictures' : `Show all ${caps.length} pictures`}
            </button>
          )}
        </div>
      </section>
    </div>
  )
}