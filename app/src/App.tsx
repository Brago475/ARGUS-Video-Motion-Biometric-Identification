import { useCallback, useEffect, useRef, useState, type ChangeEvent } from 'react'
import { getHealth, uploadVideo, type Health, type PersonRef } from './api'
import ComparePage from './components/ComparePage'
import Header, { type Tab } from './components/Header'
import Library from './components/Library'
import Workspace from './components/Workspace'

export type ComparePick = { a: PersonRef | null; subject?: string }

const NEXT: Record<'library' | 'reports', string> = {
  library: 'Every upload and every saved person.',
  reports: 'Summary, people table, research notes, and CSV, JSON and eye picture exports.',
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState('')
  const [jobId, setJobId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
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
  const openCompare = useCallback((a: PersonRef, subject?: string) => {
    setPick({ a, subject })
    setTab('compare')
  }, [])
  const openJob = useCallback((id: string) => {
    setJobId(id)
    setTab('workspace')
  }, [])

  const onFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setUploading(true)
    setUploadError('')
    try {
      const info = await uploadVideo(file)
      setJobId(info.id)
      setTab('workspace')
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
      {(tab === 'library' || tab === 'reports') && (
        <section className="next-step" aria-label={tab}>
          <h1>{tab[0].toUpperCase() + tab.slice(1)}</h1>
          <p>{NEXT[tab]}</p>
          {tab === 'library' && <button className="btn-ghost" type="button" onClick={openLibrary}>Open video list</button>}
        </section>
      )}
      {library && (
        <Library onClose={closeLibrary} onPick={(id) => {
          setLibrary(false)
          openJob(id)
        }} />
      )}
    </>
  )
}