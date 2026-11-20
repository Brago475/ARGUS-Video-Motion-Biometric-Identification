import type { ReactNode } from 'react'

type Props = { title: string; hint?: string; children: ReactNode }

export default function Panel({ title, hint, children }: Props) {
  return (
    <section className="panel" aria-label={title}>
      <div className="panel-head">
        <h2>{title}</h2>
        {hint && <span className="hint">{hint}</span>}
      </div>
      {children}
    </section>
  )
}