import { useEffect, useState, type FormEvent } from 'react'
import '../styles/upload.css'

type Props = {
  file: File
  onCancel: () => void
  onUpload: (location: string, auto: boolean) => void
}

const LAST_LOCATION = 'argus.lastLocation'

function lastLocation(): string {
  try {
    return localStorage.getItem(LAST_LOCATION) ?? ''
  } catch {
    return ''
  }
}

/** Asks where the video was recorded and whether to run Auto ID before uploading. */
export default function UploadDialog({ file, onCancel, onUpload }: Props) {
  const [location, setLocation] = useState(lastLocation)
  const [auto, setAuto] = useState(false)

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
    onUpload(location.trim(), auto)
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

        <label className="up-check">
          <input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />
          <span>
            <strong>Auto ID</strong>
            <span className="hint">Match everyone in the video when it is done. Anyone not recognized is saved as a new person.</span>
          </span>
        </label>

        <div className="up-actions">
          <button type="button" className="btn-ghost" onClick={onCancel}>Cancel</button>
          <button type="submit" className="btn-primary">Upload</button>
        </div>
      </form>
    </div>
  )
}