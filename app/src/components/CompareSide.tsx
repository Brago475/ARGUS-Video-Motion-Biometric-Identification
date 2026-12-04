import type { CompareCard, PersonRef, Subject } from '../api'
import type { PickJob } from '../utils/compare'
import ClipPlayer from './ClipPlayer'
import PersonPicker from './PersonPicker'

type Props = {
  letter: 'A' | 'B'
  value: PersonRef | null
  card: CompareCard | null
  jobs: PickJob[]
  subjects: Subject[]
  onChange: (p: PersonRef) => void
  onOpen: (job: string) => void
}

/** One side of the comparison: who it is, a looping clip of them, and where they came from. */
export default function CompareSide({ letter, value, card, jobs, subjects, onChange, onOpen }: Props) {
  return (
    <section className={`panel cmp-side side-${letter.toLowerCase()}`} aria-label={`Person ${letter}`}>
      <div className="cmp-side-head">
        <span className="cmp-letter">{letter}</span>
        <PersonPicker id={`pick-${letter.toLowerCase()}`} value={value} jobs={jobs} subjects={subjects} onChange={onChange} />
      </div>
      <div className="cmp-side-body">
        {card ? <ClipPlayer job={card.job} start={card.first_s} end={card.last_s} /> : <div className="clip">{value ? 'Waiting for the comparison' : 'No one picked'}</div>}
        {card && (
          <div className="cmp-meta">
            <span className="file-name">{card.subject ? `${card.name || card.subject} (saved)` : `Person ${card.person}`}</span>
            <dl className="info-list">
              <dt>Video</dt><dd className="cmp-file">{card.code}, {card.title}</dd>
              <dt>Location</dt><dd className="cmp-file">{card.location || '-'}</dd>
              <dt>Uploaded</dt><dd>{new Date(card.created).toLocaleDateString()}</dd>
              <dt>In view</dt><dd>{card.first_s.toFixed(1)} to {card.last_s.toFixed(1)} s</dd>
              <dt>Pictures</dt><dd>{card.captures.length}</dd>
            </dl>
            <button type="button" className="btn-ghost btn-small" onClick={() => onOpen(card.job)}>Open in Workspace</button>
          </div>
        )}
      </div>
    </section>
  )
}