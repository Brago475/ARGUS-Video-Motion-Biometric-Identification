import { useId } from 'react'
import '../styles/badge.css'

type Props = { size?: number; animated?: boolean; label?: string }

const EYE = 'M30 60 Q60 34 90 60 Q60 86 30 60Z'
const BRACKETS = ['M20 40V20H40', 'M80 20H100V40', 'M20 80V100H40', 'M100 80V100H80']

/** ARGUS badge: an eye inside scan brackets. Animated, it focuses, looks around and blinks while work runs. */
export default function ArgusBadge({ size = 24, animated = false, label }: Props) {
  const clip = `ab${useId().replace(/[^a-zA-Z0-9]/g, '')}`
  return (
    <svg className={`argus-badge ${animated ? 'live' : ''}`} viewBox="0 0 120 120" width={size} height={size}
      role={label ? 'img' : undefined} aria-label={label} aria-hidden={label ? undefined : true}>
      <defs>
        <clipPath id={clip}><path d={EYE} /></clipPath>
      </defs>
      <rect className="ab-bg" x="6" y="6" width="108" height="108" rx="26" />
      <g className="ab-brackets">
        {BRACKETS.map((d) => <path key={d} d={d} />)}
      </g>
      <g className="ab-eye">
        <path className="ab-white" d={EYE} />
        <g clipPath={`url(#${clip})`}>
          <g className="ab-pupil">
            <circle className="ab-dark" cx="60" cy="60" r="12" />
            <circle className="ab-light" cx="60" cy="60" r="5" />
          </g>
        </g>
      </g>
    </svg>
  )
}