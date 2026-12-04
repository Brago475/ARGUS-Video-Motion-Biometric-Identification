import { useEffect, useState, type FormEvent } from 'react'
import '../styles/upload.css'

type Props = {
  file: File
  onCancel: () => void
  onUpload: (title: string, location: string) => void
}

const LAST_LOCATION = 'argus.lastLocation'

function lastLocation(): string {
  try {
    return localStorage.getItem(LAST_LOCATION) ?? ''
  } catch {
    return ''
  }
}

/** Lets the video be renamed and its location set before uploading. The video ID is given on upload. */
export default function UploadDialog({ file, onCancel, onUpload }: Props) {
  const [title, setTitle] = useState(file.name)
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
    onUpload(title.trim() || file.name, location.trim())
  }

  return (
    <div className="backdrop" onClick={onCancel}>
      <form className="dialog upload-dialog" role="dialog" aria-modal="true" aria-label="Upload video"
        onClick={(e) => e.stopPropagation()} onSubmit={submit}>
        <h2>Upload video</h2>
        <p className="hint mono">{file.name}, {(file.size / 1e6).toFixed(1)} MB</p>

        <label className="up-field" htmlFor="up-title">
          Name
          <span className="hint">Keep the file name or type a new one. You can change it later.</span>
          <input id="up-title" autoFocus maxLength={120} value={title} onFocus={(e) => e.currentTarget.select()}
            onChange={(e) => setTitle(e.target.value)} />
        </label>

        <label className="up-field" htmlFor="up-location">
          Location
          <span className="hint">The camera or place, like Building A door. Shows in the Seen in trail.</span>
          <input id="up-location" maxLength={80} placeholder="Building A door" value={location}
            onChange={(e) => setLocation(e.target.value)} />
        </label>

        <div className="up-actions">
          <button type="button" className="btn-ghost" onClick={onCancel}>Cancel</button>
          <button type="submit" className="btn-primary">Upload</button>
        </div>
      </form>
    </div>
  )
}