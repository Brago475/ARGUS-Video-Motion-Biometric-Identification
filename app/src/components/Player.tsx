import { useEffect, useRef, useState, type ReactNode, type RefObject } from 'react'
import type { Rect } from '../api'
import type { JobView } from '../hooks/useJob'
import { clock, frameAt, pid } from '../utils/view'
import TrackOverlay, { ALL_LAYERS, type Layers } from './TrackOverlay'
import ZoomBox from './ZoomBox'
import {
  FolderIcon, FullscreenIcon, MuteIcon, PauseIcon, PlayIcon, UploadIcon, VideoIcon, VolumeIcon,
} from './icons'

type Props = {
  view: JobView
  video: RefObject<HTMLVideoElement | null>
  uploading: boolean
  uploadError: string
  onUpload: () => void
  onLibrary: () => void
  onPerson?: (id: number) => void
  follow?: number | null
  onShowAll?: () => void
  zooming?: boolean
  onZoomBox?: (box: Rect) => void
  onZoomCancel?: () => void
  tools?: ReactNode
}

const SPEEDS = [0.25, 0.5, 1]
const LAYER_NAMES: [keyof Layers, string][] = [
  ['people', 'People'], ['head', 'Head'], ['eyes', 'Eyes'], ['iris', 'Iris'], ['notes', 'Decisions'],
]

export default function Player({
  view, video, uploading, uploadError, onUpload, onLibrary, onPerson, follow = null, onShowAll,
  zooming = false, onZoomBox, onZoomCancel, tools,
}: Props) {
  const card = useRef<HTMLElement>(null)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [layers, setLayers] = useState<Layers>(ALL_LAYERS)
  const id = view.info?.id
  const fps = view.start?.fps || view.result?.fps || 30

  useEffect(() => {
    if (!playing) return
    let handle = 0
    const tick = () => {
      if (video.current) setTime(video.current.currentTime)
      handle = requestAnimationFrame(tick)
    }
    handle = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(handle)
  }, [playing, video])

  useEffect(() => {
    if (video.current) video.current.playbackRate = speed
  }, [speed, video, id])

  const toggle = () => {
    const v = video.current
    if (!v) return
    if (v.paused) v.play()
    else v.pause()
  }

  const seek = (value: number) => {
    if (!video.current) return
    video.current.currentTime = value
    setTime(value)
  }

  const step = (frames: number) => {
    const v = video.current
    if (!v) return
    v.pause()
    seek(Math.min(Math.max(0, v.currentTime + frames / fps), duration || v.duration || 0))
  }

  const frame = frameAt(view.frames, time)
  const busy = view.status === 'queued' || view.status === 'running'
  const ahead = view.info?.ahead ?? 0
  const badge = view.status === 'queued' ? (ahead ? `Waiting, ${ahead} ahead` : 'Starting') : 'Processing'

  return (
    <section className="player-card" ref={card} aria-label="Video player">
      <div className="player">
        {id ? (
          <>
            <video ref={video} src={`/api/jobs/${id}/video`} playsInline muted={muted} onClick={toggle}
              onLoadedMetadata={(e) => {
                setDuration(e.currentTarget.duration)
                e.currentTarget.playbackRate = speed
              }}
              onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
              onSeeked={(e) => setTime(e.currentTarget.currentTime)}
              onRateChange={(e) => setSpeed(e.currentTarget.playbackRate)}
              onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
            {frame && <TrackOverlay view={view} frame={frame} time={time} layers={layers} only={follow} onPerson={onPerson} />}
            {zooming && onZoomBox && onZoomCancel && <ZoomBox video={video} onBox={onZoomBox} onCancel={onZoomCancel} />}
            {follow !== null && (
              <button type="button" className="follow-badge" onClick={onShowAll}>
                Following <span className="mono">{pid(follow)}</span>, show everyone
              </button>
            )}
            {busy && <span className="badge">{badge}</span>}
            <div className="layer-toggles" role="group" aria-label="Overlays">
              {LAYER_NAMES.map(([key, label]) => (
                <button key={key} type="button" className={layers[key] ? 'on' : ''} aria-pressed={layers[key]}
                  onClick={() => setLayers({ ...layers, [key]: !layers[key] })}>
                  {label}
                </button>
              ))}
            </div>
          </>
        ) : (
          <div className="player-empty">
            <div className="drop-icon"><VideoIcon size={36} /></div>
            <h1>Upload a video to start</h1>
            <p>ARGUS tracks each person, finds the right and left eye, keeps the best pictures, and matches them across locations.</p>
            <div className="actions">
              <button className="btn-primary" type="button" disabled={uploading} onClick={onUpload}>
                <UploadIcon />{uploading ? 'Uploading' : 'Upload video'}
              </button>
              <button className="btn-ghost" type="button" onClick={onLibrary}><FolderIcon />Choose from library</button>
            </div>
            {uploadError && <p className="upload-error">{uploadError}</p>}
          </div>
        )}
      </div>
      <div className="controls">
        <button className="step-btn" type="button" aria-label="Back one frame" disabled={!id} onClick={() => step(-1)}>-1f</button>
        <button className="icon-btn" type="button" aria-label={playing ? 'Pause' : 'Play'} disabled={!id} onClick={toggle}>
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <button className="step-btn" type="button" aria-label="Forward one frame" disabled={!id} onClick={() => step(1)}>+1f</button>
        <span className="mono time">{clock(time)} / {clock(duration)}</span>
        <span className="mono frame-no">frame {Math.round(time * fps)}</span>
        <input className="seek" type="range" min={0} max={duration || 0} step={1 / fps} value={Math.min(time, duration || 0)}
          disabled={!id} aria-label="Seek" onChange={(e) => seek(Number(e.target.value))} />
        <div className="speeds" role="group" aria-label="Speed">
          {SPEEDS.map((s) => (
            <button key={s} type="button" className={s === speed ? 'on' : ''} aria-pressed={s === speed} onClick={() => setSpeed(s)}>
              {s}x
            </button>
          ))}
        </div>
        <button className="icon-btn" type="button" aria-label={muted ? 'Unmute' : 'Mute'} disabled={!id}
          onClick={() => setMuted(!muted)}>
          {muted ? <MuteIcon /> : <VolumeIcon />}
        </button>
        <button className="icon-btn" type="button" aria-label="Full screen" disabled={!id}
          onClick={() => card.current?.requestFullscreen()}>
          <FullscreenIcon />
        </button>
      </div>
      {tools}
    </section>
  )
}