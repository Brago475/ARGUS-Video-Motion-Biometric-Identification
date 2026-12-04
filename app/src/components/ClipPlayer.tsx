import { useRef, useState } from 'react'
import { PauseIcon, PlayIcon } from './icons'

type Props = { job: string; start: number; end: number }

const PAD_S = 0.2

/** Muted clip of one video that loops only the part where the person is in view. */
export default function ClipPlayer({ job, start, end }: Props) {
  const ref = useRef<HTMLVideoElement>(null)
  const [playing, setPlaying] = useState(false)
  const from = Math.max(0, start - PAD_S)
  const to = end + PAD_S

  const toggle = () => {
    const v = ref.current
    if (!v) return
    if (v.paused) v.play().catch(() => undefined)
    else v.pause()
  }

  return (
    <div className="clip">
      <video key={`${job}-${from}`} ref={ref} src={`/api/jobs/${job}/video`} muted playsInline preload="metadata"
        onLoadedMetadata={(e) => {
          e.currentTarget.currentTime = from
          e.currentTarget.play().catch(() => undefined)
        }}
        onTimeUpdate={(e) => {
          if (e.currentTarget.currentTime >= to) e.currentTarget.currentTime = from
        }}
        onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onClick={toggle} />
      <button type="button" className="clip-btn" aria-label={playing ? 'Pause clip' : 'Play clip'} onClick={toggle}>
        {playing ? <PauseIcon /> : <PlayIcon />}
      </button>
      <span className="clip-time mono">{start.toFixed(1)} to {end.toFixed(1)} s</span>
    </div>
  )
}