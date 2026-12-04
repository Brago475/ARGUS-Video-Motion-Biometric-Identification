import type { Person } from '../api'
import { pid } from '../utils/view'
import { EyeIcon } from './icons'

type Props = { person: Person | undefined; face?: string }

/** The face and every kept eye picture of the chosen person; the best of each eye is outlined. */
export default function CapturedStrip({ person, face }: Props) {
  const caps = person?.captures ?? []
  const firstOf = (side: string) => caps.find((c) => c.side === side)

  return (
    <section className="panel" aria-label="Captured pictures">
      <div className="panel-head">
        <h2><EyeIcon size={18} />Captured pictures{person ? `, ${pid(person.person)}` : ''}</h2>
        <span className="hint">{caps.length} pictures</span>
      </div>
      {!person ? (
        <p className="hint">Pick a person to see their pictures.</p>
      ) : (
        <div className="cap-strip">
          {face && <figure><img src={face} alt={`Face of ${pid(person.person)}`} /><figcaption className="mono">Face</figcaption></figure>}
          {caps.map((c) => (
            <figure key={`${c.side}-${c.frame}`}>
              <img className={firstOf(c.side) === c ? 'best' : ''} src={c.image} alt={`${c.side} eye, frame ${c.frame}`} />
              <figcaption className="mono">{c.side === 'right' ? 'R' : 'L'} F{c.frame}</figcaption>
            </figure>
          ))}
        </div>
      )}
    </section>
  )
}