import { useEffect, useState, type FormEvent } from 'react'
import '../styles/upload.css'

type Props = {
  file: File
  onCancel: () => void
  onUpload: (location: string) => void
}

const LAST_LOCATION = 'argus.lastLocation'

function lastLocation(): string {
  try {
    return localStorage.getItem(LAST_LOCATION) ?? ''
  } catch {
    return ''
  }
}

/** Asks where the video was recorded before uploading; Auto ID always runs. */
export default function UploadDialog({ file, onCancel, onUpload }: Props) {
  const [location, setLocation] = useState(lastLocation)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onCancel() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onCancel])

  const submit = (e: FormEvent) => {
    e.preventDefault()
    try {
      localStorage.setItem(LAST_LOCATION, location.trim())
    } catch {
      /* storage unavailable */
    }
    onUpload(location.trim())
  }

  return (
    <div className="backdrop" onClick={onCancel}>
      <form className="dialog upload-dialog" role="dialog" aria-modal="true" aria-label="Upload video"
        onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <h2>Upload video</h2>
        <p className="hint mono">{file.name}, {(file.size / 1e6).toFixed(1)} MB</p>

        <label className="up-field" htmlFor="up-location">
          Location
          <span className="hint">The camera or place, like Building A door. Shows in the Seen in trail.</span>
          <input id="up-location" autoFocus maxLength={80} placeholder="Building A door" value={location}
            onChange={(e) => setLocation(e.target.value)} />
        </label>

        <div className="up-note">
          <strong>Auto ID is on</strong>
          <span className="hint">
            When the video is done, everyone is matched. Anyone not recognized is saved with a new ID like{' '}
            <span className="mono">ARG-7K2M-4QX9TB</span>, shown under their name on the video.
          </span>
        </div>

        <div className="up-actions">
          <button type="button" className="btn-ghost" onClick={onCancel}>Cancel</button>
          <button type="submit" className="btn-primary">Upload</button>
        </div>
      </form>
    </div>
  )
}