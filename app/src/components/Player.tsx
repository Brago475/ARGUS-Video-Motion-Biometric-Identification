import { useEffect, useRef, useState } from 'react'
import type { JobView } from '../hooks/useJob'
import { clock, eyeNotesAt, frameAt, personLabel, shortNote } from '../utils/view'
import {
  FolderIcon, FullscreenIcon, MuteIcon, PauseIcon, PlayIcon, UploadIcon, VideoIcon, VolumeIcon,
} from './icons'

type Props = {
  view: JobView
  uploading: boolean
  uploadError: string
  onUpload: () => void
  onLibrary: () => void
}

export default function Player({ view, uploading, uploadError, onUpload, onLibrary }: Props) {
  const video = useRef<HTMLVideoElement>(null)
  const card = useRef<HTMLElement>(null)
  const [time, setTime] = useState(0)
  const [duration, setDuration] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(false)
  const id = view.info?.id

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
    if (v.paused) v.play()
    else v.pause()
  }

  const seek = (value: number) => {
    if (!video.current) return
    video.current.currentTime = value
    setTime(value)
  }

  const frame = frameAt(view.frames, time)
  const notes = eyeNotesAt(view.eyes, time)
  const fs = frame ? frame.size[0] / 45 : 16
  const busy = view.status === 'queued' || view.status === 'running'

  return (
    <section className="player-card" ref={card} aria-label="Video player">
      <div className="player">
        {id ? (
          <>
            <video ref={video} src={`/api/jobs/${id}/video`} playsInline muted={muted} onClick={toggle}
              onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
              onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
              onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} />
            {frame && (
              <svg className="overlay" viewBox={`0 0 ${frame.size[0]} ${frame.size[1]}`}
                preserveAspectRatio="xMidYMid meet" aria-hidden="true">
                {frame.people.map((p) => {
                  const [x1, y1, x2, y2] = p.box
                  const note = notes.get(p.id)
                  return (
                    <g key={p.id}>
                      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} className="box" vectorEffect="non-scaling-stroke" />
                      <text x={x1} y={Math.max(fs, y1 - fs * 0.4)} fontSize={fs} strokeWidth={fs / 6} className="box-tag">
                        {personLabel(view, p.id)}
                      </text>
                      {note && (
                        <text x={x1 + fs * 0.3} y={y2 - fs * 0.5} fontSize={fs * 0.8} strokeWidth={fs / 6}
                          className={`box-note ${note.accepted ? 'kept' : 'rejected'}`}>
                          {note.side} eye: {shortNote(note.note)}
                        </text>
                      )}
                    </g>
                  )
                })}
              </svg>
            )}
            {busy && <span className="badge">Processing</span>}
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
        <button className="icon-btn" type="button" aria-label={playing ? 'Pause' : 'Play'} disabled={!id} onClick={toggle}>
          {playing ? <PauseIcon /> : <PlayIcon />}
        </button>
        <span className="mono time">{clock(time)} / {clock(duration)}</span>
        <input className="seek" type="range" min={0} max={duration || 0} step={0.05} value={Math.min(time, duration || 0)}
          disabled={!id} aria-label="Seek" onChange={(e) => seek(Number(e.target.value))} />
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