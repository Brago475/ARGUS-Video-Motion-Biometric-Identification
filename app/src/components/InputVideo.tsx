import { useEffect, useRef, useState } from 'react'
import type { JobView } from '../hooks/useJob'
import type { PickJob } from '../utils/compare'
import { clock, frameAt } from '../utils/view'
import TrackOverlay, { ALL_LAYERS } from './TrackOverlay'
import { PauseIcon, PlayIcon, VideoIcon } from './icons'

type Props = { view: JobView; jobId: string | null; jobs: PickJob[]; onJob: (id: string) => void }

/** The video A is picked from, with every tracked person boxed and labeled. */
export default function InputVideo({ view, jobId, jobs, onJob }: Props) {
  const video = useRef<HTMLVideoElement>(null)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playing, setPlaying] = useState(false)
  const frame = frameAt(view.frames, time)

  useEffect(() => {
    if (!playing) return
    let handle = 0
    const tick = () => {
      if (video.current) setTime(video.current.currentTime)
      handle = requestAnimationFrame(tick)
    }
    handle = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(handle)
  }, [playing])

  const toggle = () => {
    const v = video.current
    if (!v) return
    if (v.paused) v.play().catch(() => undefined)
    else v.pause()
  }

  const seek = (t: number) => {
    if (video.current) video.current.currentTime = t
    setTime(t)
  }

  return (
    <section className="panel" aria-label="Input video">
      <div className="panel-head"><h2><VideoIcon size={18} />Input video</h2></div>
      <label className="sr-only" htmlFor="cv-job">Video</label>
      <select id="cv-job" className="cv-select" value={jobId ?? ''} onChange={(e) => onJob(e.target.value)}>
        <option value="" disabled>Pick a video</option>
        {jobs.map((j) => (
          <option key={j.id} value={j.id} disabled={j.eye_data === false}>
            {j.code}, {j.title}{j.location ? `, ${j.location}` : ''}{j.eye_data === false ? ' (no eye data)' : ''}
          </option>
        ))}
      </select>
      <div className="cv-player">
        {jobId ? (
          <>
            <video key={jobId} ref={video} src={`/api/jobs/${jobId}/video`} muted playsInline preload="metadata" onClick={toggle}
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
              onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
              onSeeked={(e) => setTime(e.currentTarget.currentTime)}
              onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
            {frame && <TrackOverlay view={view} frame={frame} time={time} layers={ALL_LAYERS} />}
          </>
        ) : <span className="hint">Pick a video</span>}
      </div>
      <div className="cv-controls">
        <button type="button" className="icon-btn" aria-label={playing ? 'Pause' : 'Play'} disabled={!jobId} onClick={toggle}>
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <span className="mono time">{clock(time)} / {clock(duration)}</span>
        <input type="range" aria-label="Seek" min={0} max={duration || 0} step={0.05} value={Math.min(time, duration || 0)}
          disabled={!jobId} onChange={(e) => seek(Number(e.target.value))} />
      </div>
    </section>
  )
}