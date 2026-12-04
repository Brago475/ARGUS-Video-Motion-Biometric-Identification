import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react'
import { getHealth, uploadVideo, type Health, type PersonRef } from './api'
import ComparePage from './components/ComparePage'
import Header, { type Tab } from './components/Header'
import JetLauncher from './components/JetLauncher'
import Library from './components/Library'
import LibraryPage from './components/LibraryPage'
import ReportsPage from './components/ReportsPage'
import UploadDialog from './components/UploadDialog'
import Workspace from './components/Workspace'
import { useRoute } from './hooks/useRoute'

export type ComparePick = { a: PersonRef | null; subject?: string }

export default function App() {
  const [route, go] = useRoute()
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState('')
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [pending, setPending] = useState<File | null>(null)
  const [library, setLibrary] = useState(false)
  const [pick, setPick] = useState<ComparePick>({ a: null })
  const picker = useRef<HTMLInputElement>(null)
  const { tab, job: jobId } = route

  const refresh = useCallback(() => {
    getHealth()
      .then((h) => {
        setHealth(h)
        setError('')
      })
      .catch((err: Error) => setError(err.message))
  }, [])

  useEffect(refresh, [refresh])

  const setTab = (next: Tab) => go({ tab: next })
  const openPicker = () => picker.current?.click()
  const openLibrary = useCallback(() => setLibrary(true), [])
  const closeLibrary = useCallback(() => setLibrary(false), [])
  const cancelUpload = useCallback(() => setPending(null), [])
  const openCompare = useCallback((a: PersonRef, subject?: string) => {
    setPick({ a, subject })
    go({ tab: 'compare' })
  }, [go])
  const openJob = useCallback((id: string) => go({ tab: 'workspace', job: id }), [go])
  const showWorkspace = useCallback(() => go({ tab: 'workspace' }), [go])

  const onFile = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (file) setPending(file)
  }

  const startUpload = async (title: string, location: string) => {
    const file = pending
    setPending(null)
    if (!file) return
    setUploading(true)
    setUploadError('')
    try {
      const info = await uploadVideo(file, { title, location })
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
          onSaved={refresh} onCompare={openCompare} onOpen={openJob} onShow={showWorkspace} />
      </div>
      <div className="tab-page" hidden={tab !== 'compare'}>
        <ComparePage pick={pick} onOpen={openJob} onSaved={refresh} />
      </div>
      {tab === 'library' && (
        <div className="tab-page">
          <LibraryPage onOpen={openJob} onCompare={openCompare} />
        </div>
      )}
      {tab === 'reports' && (
        <div className="tab-page">
          <ReportsPage />
        </div>
      )}
      {tab !== 'workspace' && <JetLauncher raised={tab === 'compare'} />}      {pending && <UploadDialog file={pending} onCancel={cancelUpload} onUpload={startUpload} />}
      {library && (
        <Library onClose={closeLibrary} onPick={(id) => {
          setLibrary(false)
          openJob(id)
        }} />
      )}
    </>
  )
}