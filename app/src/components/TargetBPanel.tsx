import type { ReactNode } from 'react'
import { SwapIcon } from './icons'

type Props = {
  picker: ReactNode
  face?: string
  bId: string | null
  bFrom: string
  bMeta: string
}

/** Who B is: the person A is compared with, picked from a match or by hand. */
export default function TargetBPanel({ picker, face, bId, bFrom, bMeta }: Props) {
  return (
    <section className="panel tg-panel" aria-label="Target B">
      <div className="panel-head">
        <h2><SwapIcon size={18} />Target B<span className="role-tag b">Comparison</span></h2>
      </div>
      {picker}
      <div className="tg-card b">
        {face ? <img className="tg-face" src={face} alt="Face of B" /> : <span className="tg-face hint">B</span>}
        <div className="tg-info">
          <strong>{bId ?? 'No one picked'}</strong>
          <span className="hint">{bFrom}</span>
          <span className="hint">{bMeta}</span>
        </div>
      </div>
    </section>
  )
}