import { FolderIcon, FullscreenIcon, PlayIcon, UploadIcon, VideoIcon, VolumeIcon } from './icons'

export default function Player() {
  return (
    <section className="player-card" aria-label="Video player">
      <div className="player">
        <div className="player-empty">
          <div className="drop-icon"><VideoIcon size={36} /></div>
          <h1>Upload a video to start</h1>
          <p>ARGUS tracks each person, finds the right and left eye, keeps the best pictures, and matches them across locations.</p>
          <div className="actions">
            <button className="btn-primary" type="button"><UploadIcon />Upload video</button>
            <button className="btn-ghost" type="button"><FolderIcon />Choose from library</button>
          </div>
        </div>
      </div>
      <div className="controls">
        <button className="icon-btn" type="button" aria-label="Play" disabled><PlayIcon /></button>
        <span className="mono time">0:00 / 0:00</span>
        <div className="track"><div className="track-fill" style={{ width: '0%' }} /></div>
        <button className="icon-btn" type="button" aria-label="Volume" disabled><VolumeIcon /></button>
        <button className="icon-btn" type="button" aria-label="Full screen" disabled><FullscreenIcon /></button>
      </div>
    </section>
  )
}