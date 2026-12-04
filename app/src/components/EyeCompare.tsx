import { useState } from 'react'
import type { Comparison } from '../api'
import ScoreGrid from './ScoreGrid'
import { EyeIcon } from './icons'

type Props = { side: string; data: Comparison }

/** One eye: A's and B's best pictures with their score, then every picture against every picture. */
export default function EyeCompare({ side, data }: Props) {
  const [map, setMap] = useState(false)
  const s = data.sides[side]
  const a = data.a.captures.find((c) => c.side === side)
  const b = data.b.captures.find((c) => c.side === side)
  const name = side === 'right' ? 'Right eye' : 'Left eye'
  const good = s !== undefined && s.score >= data.match_line

  const pic = (who: 'a' | 'b', c: typeof a) => (
    <figure>
      <div className={`pic ${who}`}>
        {c ? <img src={map && c.iris ? c.iris : c.image} alt={`${who.toUpperCase()} best ${name.toLowerCase()}`} /> : <span className="hint">No picture</span>}
      </div>
      <figcaption className="mono">{c ? `${who.toUpperCase()}, F ${c.frame}${c.score !== undefined ? `, Q ${c.score.toFixed(2)}` : ''}` : who.toUpperCase()}</figcaption>
    </figure>
  )

  return (
    <section className="panel eye-cmp" aria-label={name}>
      <div className="panel-head">
        <h2 className={side}><EyeIcon size={18} />{name}</h2>
        <div className="seg-ctl" role="group" aria-label="Picture view">
          <button type="button" className={!map ? 'on' : ''} aria-pressed={!map} onClick={() => setMap(false)}>Original</button>
          <button type="button" className={map ? 'on' : ''} aria-pressed={map} onClick={() => setMap(true)}>Iris map</button>
        </div>
      </div>

      <div className="pair-big">
        {pic('a', a)}
        <div className="big-score">
          <span className="hint">Score</span>
          <strong className={`mono ${good ? 'good' : ''}`}>{s ? s.score.toFixed(2) : '-'}</strong>
          <span className="hint">{s ? (good ? 'above line' : 'below line') : 'not both'}</span>
        </div>
        {pic('b', b)}
      </div>

      <div className="sg-title">
        <strong>Picture by picture</strong>
        <span className="hint">Each square is one picture of A against one of B. Green is above the match line.</span>
      </div>
      {s ? <ScoreGrid grid={s.grid} line={data.match_line} /> : <p className="hint">Only one of the two people has this eye.</p>}
    </section>
  )
}