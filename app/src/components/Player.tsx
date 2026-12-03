import { useEffect, useRef, useState, type ReactNode, type RefObject } from 'react'
import { cancelJob } from '../api'
import type { JobView } from '../hooks/useJob'
import { clock, eyeNotesAt, frameAt, personLabel, shortNote } from '../utils/view'
import TrackOverlay, { ALL_LAYERS, type Layers } from './TrackOverlay'
import {
  FolderIcon, FullscreenIcon, LayersIcon, MuteIcon, PauseIcon, PlayIcon, SearchIcon, UploadIcon, VideoIcon, VolumeIcon,
} from './icons'

type Props = {
  view: JobView
  video: RefObject<HTMLVideoElement | null>
  person: number | null
  pip?: ReactNode
  uploading: boolean
  uploadError: string
  onUpload: () => void
  onLibrary: () => void
}

const SPEEDS = [0.25, 0.5, 1]
const LAYER_NAMES: [keyof Layers, string][] = [
  ['people', 'People'], ['head', 'Head'], ['eyes', 'Eyes'], ['iris', 'Iris'], ['notes', 'Notes on video'],
]

export default function Player({ view, video, person, pip, uploading, uploadError, onUpload, onLibrary }: Props) {
  const card = useRef<HTMLElement>(null)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [layers, setLayers] = useState<Layers>({ ...ALL_LAYERS, notes: false })
  const [menu, setMenu] = useState(false)
  const [zoom, setZoom] = useState(true)
  const [stopping, setStopping] = useState(false)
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

  const stop = () => {
    if (!id) return
    setStopping(true)
    cancelJob(id).catch(() => undefined).finally(() => setStopping(false))
  }

  const frame = frameAt(view.frames, time)
  const busy = view.status === 'queued' || view.status === 'running'
  const last = view.frames[view.frames.length - 1]
  const total = view.start?.video_s ?? 0
  const progress = total && last ? Math.min(1, last.t / total) : 0
  const ahead = view.info?.ahead ?? 0
  const status = view.status === 'queued'
    ? (ahead ? `Waiting, ${ahead} ${ahead === 1 ? 'video' : 'videos'} ahead` : 'Starting')
    : last ? `Finding eyes, ${last.t.toFixed(1)} of ${total.toFixed(1)} s` : 'Starting'

  const note = person !== null ? eyeNotesAt(view.eyes, time).get(person) : undefined
  const noteText = note ? (note.side === '-' ? 'No face found' : `${note.side[0].toUpperCase()}${note.side.slice(1)} eye: ${shortNote(note.note)}`) : ''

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
              onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
            {frame && <TrackOverlay view={view} frame={frame} time={time} layers={layers} />}
            {person !== null && <span className="name-chip">{personLabel(view, person)}</span>}
            <div className="player-tools">
              <button type="button" className={`tool-btn ${menu ? 'on' : ''}`} aria-label="Overlays" aria-expanded={menu}
                onClick={() => setMenu(!menu)}><LayersIcon /></button>
              <button type="button" className={`tool-btn ${zoom ? 'on' : ''}`} aria-label="Zoom window" aria-pressed={zoom}
                onClick={() => setZoom(!zoom)}><SearchIcon /></button>
            </div>
            {menu && (
              <div className="overlay-menu" role="group" aria-label="Overlays">
                {LAYER_NAMES.map(([key, label]) => (
                  <label key={key} className="switch-row">
                    <span>{label}</span>
                    <input type="checkbox" checked={layers[key]} onChange={() => setLayers({ ...layers, [key]: !layers[key] })} />
                  </label>
                ))}
              </div>
            )}
            {zoom && pip && <div className="pip">{pip}</div>}
            {noteText && <span className={`notice ${note?.accepted ? 'kept' : 'rejected'}`}>{noteText}</span>}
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
      {busy && (
        <div className="proc-strip">
          <span className="dot wait" />
          <span>{status}</span>
          <div className="proc-bar"><div style={{ width: `${progress * 100}%` }} /></div>
          <button className="btn-ghost btn-small" type="button" disabled={stopping} onClick={stop}>
            {stopping ? 'Stopping' : view.status === 'queued' ? 'Cancel' : 'Stop'}
          </button>
        </div>
      )}
      <div className="controls">
        <button className="step-btn" type="button" aria-label="Back one frame" disabled={!id} onClick={() => step(-1)}>-1f</button>
        <button className="icon-btn" type="button" aria-label={playing ? 'Pause' : 'Play'} disabled={!id} onClick={toggle}>
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <button className="step-btn" type="button" aria-label="Forward one frame" disabled={!id} onClick={() => step(1)}>+1f</button>
        <span className="mono time">{clock(time)} / {clock(duration)}</span>
        <span className="mono frame-no">(frame {Math.round(time * fps)})</span>
        <input className="seek" type="range" min={0} max={duration || 0} step={1 / fps} value={Math.min(time, duration || 0)}
          disabled={!id} aria-label="Seek" onChange={(e) => seek(Number(e.target.value))} />
        <label className="sr-only" htmlFor="speed">Speed</label>
        <select id="speed" className="speed-select" value={speed} disabled={!id} onChange={(e) => setSpeed(Number(e.target.value))}>
          {SPEEDS.map((s) => <option key={s} value={s}>{s}x</option>)}
        </select>
        <button className="icon-btn" type="button" aria-label={muted ? 'Unmute' : 'Mute'} disabled={!id}
          onClick={() => setMuted(!muted)}>
          {muted ? <MuteIcon /> : <VolumeIcon />}
        </button>
        <button className="icon-btn" type="button" aria-label="Full screen" disabled={!id}
          onClick={() => card.current?.requestFullscreen()}>
          <FullscreenIcon />
        </button>
      </div>
    </section>
  )
}