import { useEffect, useRef, useState, type RefObject } from 'react'
import type { JobView } from '../hooks/useJob'
import { clock, eyeNotesAt, frameAt, lookAt, personLabel, shortNote } from '../utils/view'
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
}

const SIDES = ['right', 'left'] as const

export default function Player({ view, video, uploading, uploadError, onUpload, onLibrary }: Props) {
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
  }, [playing, video])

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
  const looks = lookAt(view.eyes, time)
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
                  const look = looks.get(p.id)
                  return (
                    <g key={p.id}>
                      <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} className="box-person" vectorEffect="non-scaling-stroke" />
                      <text x={x1} y={Math.max(fs, y1 - fs * 0.4)} fontSize={fs} strokeWidth={fs / 6} className="tag-person">
                        {personLabel(view, p.id)}
                      </text>
                      {look?.face && (
                        <rect x={look.face[0]} y={look.face[1]} width={look.face[2] - look.face[0]}
                          height={look.face[3] - look.face[1]} className="box-face" vectorEffect="non-scaling-stroke" />
                      )}
                      {SIDES.map((side) => {
                        const eye = look?.[side]
                        if (!eye?.box) return null
                        const [a, b, c, d] = eye.box
                        return (
                          <g key={side}>
                            <rect x={a} y={b} width={c - a} height={d - b} className={`box-eye ${side}`} vectorEffect="non-scaling-stroke" />
                            <text x={a} y={b - fs * 0.2} fontSize={fs * 0.7} strokeWidth={fs / 7} className={`tag-eye ${side}`}>
                              {side === 'right' ? 'R' : 'L'}
                            </text>
                          </g>
                        )
                      })}
                      {note && (
                        <text x={x1 + fs * 0.3} y={y2 - fs * 0.5} fontSize={fs * 0.8} strokeWidth={fs / 6}
                          className={`tag-note ${note.accepted ? 'kept' : 'rejected'}`}>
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