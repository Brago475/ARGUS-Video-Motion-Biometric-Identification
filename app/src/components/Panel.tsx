import type { ReactNode } from 'react'

type Props = {
  title: string
  subtitle?: string
  icon?: ReactNode
  right?: ReactNode
  className?: string
  children: ReactNode
}

export default function Panel({ title, subtitle, icon, right, className, children }: Props) {
  return (
    <section className={`panel ${className ?? ''}`} aria-label={title}>
      <div className="panel-head">
        <h2>{icon}{title}</h2>
        {right}
      </div>
      {subtitle && <p className="panel-sub">{subtitle}</p>}
      {children}
    </section>
  )
}