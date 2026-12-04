import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react'
import { getHealth, uploadVideo, type Health, type PersonRef } from './api'
import ComparePage from './components/ComparePage'
import Header, { type Tab } from './components/Header'
import Library from './components/Library'
import LibraryPage from './components/LibraryPage'
import UploadDialog from './components/UploadDialog'
import Workspace from './components/Workspace'

export type ComparePick = { a: PersonRef | null; subject?: string }

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState('')
  const [jobId, setJobId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [pending, setPending] = useState<File | null>(null)
  const [library, setLibrary] = useState(false)
  const [tab, setTab] = useState<Tab>('workspace')
  const [pick, setPick] = useState<ComparePick>({ a: null })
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
  const cancelUpload = useCallback(() => setPending(null), [])
  const openCompare = useCallback((a: PersonRef, subject?: string) => {
    setPick({ a, subject })
    setTab('compare')
  }, [])
  const openJob = useCallback((id: string) => {
    setJobId(id)
    setTab('workspace')
  }, [])

  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (file) setPending(file)
  }

  const startUpload = async (location: string, auto: boolean) => {
    const file = pending
    setPending(null)
    if (!file) return
    setUploading(true)
    setUploadError('')
    try {
      const info = await uploadVideo(file, { location, auto })
      openJob(info.id)
    } catch (err) {
      setUploadError((err as Error).message)
    } finally {
      setUploading(false)
    }
  }

  return (
    <>
      <Header health={health} error={error} uploading={uploading} tab={tab} onTab={setTab} onUpload={openPicker} />
      <input ref={picker} type="file" accept="video/*" className="sr-only" tabIndex={-1} aria-hidden="true" onChange={onFile} />
      <div className="tab-page" hidden={tab !== 'workspace'}>
        <Workspace key={jobId ?? 'none'} jobId={jobId} matchLine={health?.match_line} uploading={uploading}
          uploadError={uploadError} onUpload={openPicker} onLibrary={openLibrary} onDone={refresh}
          onSaved={refresh} onCompare={openCompare} />
      </div>
      <div className="tab-page" hidden={tab !== 'compare'}>
        <ComparePage pick={pick} onOpen={openJob} />
      </div>
      {tab === 'library' && (
        <div className="tab-page">
          <LibraryPage onOpen={openJob} onCompare={openCompare} onSaved={refresh} />
        </div>
      )}
      {tab === 'reports' && (
        <section className="next-step" aria-label="Reports">
          <h1>Reports</h1>
          <p>Summary, people table, research notes, and CSV, JSON and eye picture exports.</p>
        </section>
      )}
      {pending && <UploadDialog file={pending} onCancel={cancelUpload} onUpload={startUpload} />}
      {library && (
        <Library onClose={closeLibrary} onPick={(id) => {
          setLibrary(false)
          openJob(id)
        }} />
      )}
    </>
  )
}