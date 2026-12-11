import { useCallback, useEffect, useState } from 'react'
import { getReport, readSavedComparisons, writeSavedComparisons, type Report, type SavedComparison } from '../reportApi'
import ExportPanel from './reports/ExportPanel'
import NotesPanel from './reports/NotesPanel'
import PeopleTable from './reports/PeopleTable'
import SavedComparisons from './reports/SavedComparisons'
import ScoreChart from './reports/ScoreChart'
import SpeedChart from './reports/SpeedChart'
import SuccessPanel from './reports/SuccessPanel'
import SummaryTiles from './reports/SummaryTiles'
import '../styles/reports.css'

/** The success score on top, then totals, charts, saved IDs, saved comparisons, research notes and exports across every video. */
export default function ReportsPage() {
  const [report, setReport] = useState<Report | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [tick, setTick] = useState(0)
  const [comparisons, setComparisons] = useState<SavedComparison[]>(readSavedComparisons)

  const load = useCallback(() => {
    setLoading(true)
    setTick((n) => n + 1)
    getReport()
      .then((r) => {
        setReport(r)
        setError('')
      })
      .catch((err: Error) => setError(err.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(load, [load])

  const updateComparisons = (next: SavedComparison[]) => {
    setComparisons(next)
    writeSavedComparisons(next)
  }

  return (
    <div className="rp-page">
      <div className="rp-top">
        <h1>Reports</h1>
        <span className="hint">Across every video in the Library.</span>
        <button type="button" className="btn-ghost btn-small" disabled={loading} onClick={load}>{loading ? 'Loading' : 'Refresh'}</button>
      </div>
      <SuccessPanel tick={tick} />
      {error && <p className="error">{error}</p>}
      {!report ? (
        !error && <p className="hint">Loading</p>
      ) : (
        <>
          <SummaryTiles report={report} />
          <div className="rp-grid">
            <div className="rp-main">
              <div className="rp-charts">
                <ScoreChart report={report} />
                <SpeedChart report={report} />
              </div>
              <PeopleTable report={report} />
              <SavedComparisons items={comparisons}
                onRemove={(i) => updateComparisons(comparisons.filter((_, n) => n !== i))}
                onClear={() => updateComparisons([])} />
            </div>
            <div className="rp-side">
              <ExportPanel report={report} comparisons={comparisons} />
              <NotesPanel />
            </div>
          </div>
        </>
      )}
    </div>
  )
}