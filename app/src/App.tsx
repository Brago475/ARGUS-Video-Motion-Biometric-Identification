import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react'
import { getHealth, uploadVideo, type Health } from './api'
import Header from './components/Header'
import Library from './components/Library'
import Workspace from './components/Workspace'

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState('')
  const [jobId, setJobId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [library, setLibrary] = useState(false)
  const picker = useRef<HTMLInputElement>(null)

  const refresh = useCallback(() => {
    getHealth()
      .then((h) => {
        setHealth(h)
        setError('')
      })
      .catch((err: Error) => setError(err.message))
  }, [])

  useEffect(refresh, [refresh])

  const openPicker = () => picker.current?.click()
  const openLibrary = useCallback(() => setLibrary(true), [])
  const closeLibrary = useCallback(() => setLibrary(false), [])

  const onFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setUploading(true)
    setUploadError('')
    try {
      const info = await uploadVideo(file)
      setJobId(info.id)
    } catch (err) {
      setUploadError((err as Error).message)
    } finally {
      setUploading(false)
    }
  }

  return (
    <>
      <Header health={health} error={error} uploading={uploading} onUpload={openPicker} onLibrary={openLibrary} />
      <input ref={picker} type="file" accept="video/*" className="sr-only" tabIndex={-1} aria-hidden="true" onChange={onFile} />
      <Workspace key={jobId ?? 'none'} jobId={jobId} matchLine={health?.match_line} uploading={uploading}
        uploadError={uploadError} onUpload={openPicker} onLibrary={openLibrary} onDone={refresh} />
      {library && (
        <Library onClose={closeLibrary} onPick={(id) => {
          setJobId(id)
          setLibrary(false)
        }} />
      )}
    </>
  )
}