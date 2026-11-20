import type { ReactNode } from 'react'

type Props = { title: string; icon?: ReactNode; right?: ReactNode; children: ReactNode }

export default function Panel({ title, icon, right, children }: Props) {
  return (
    <section className="panel" aria-label={title}>
      <div className="panel-head">
        <h2>{icon}{title}</h2>
        {right}
      </div>
      {children}
    </section>
  )
}