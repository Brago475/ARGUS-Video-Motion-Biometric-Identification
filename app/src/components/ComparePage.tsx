import { useEffect, useState } from 'react'
import { getComparison, listJobs, listSubjects, type Comparison, type JobInfo, type PersonRef, type Subject } from '../api'
import type { ComparePick } from '../App'
import { clamp, firstSource, sameRef } from '../utils/compare'
import CompareSide from './CompareSide'
import EyeCompare from './EyeCompare'
import { SwapIcon } from './icons'
import '../styles/compare.css'

type Props = { pick: ComparePick; onOpen: (job: string) => void }

/** Two people side by side: verdict, looping clips, and both eyes picture by picture. */
export default function ComparePage({ pick, onOpen }: Props) {
  const [jobs, setJobs] = useState<JobInfo[]>([])
  const [subjects, setSubjects] = useState<Subject[]>([])
  const [a, setA] = useState<PersonRef | null>(pick.a)
  const [b, setB] = useState<PersonRef | null>(null)
  const [data, setData] = useState<Comparison | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    setA(pick.a)
    setB(null)
    listJobs().then((list) => setJobs(list.filter((j) => j.status === 'done'))).catch(() => setJobs([]))
    listSubjects()
      .then((list) => {
        setSubjects(list)
        const s = pick.subject ? list.find((x) => x.subject === pick.subject) : undefined
        if (s) setB(firstSource(s))
      })
      .catch(() => setSubjects([]))
  }, [pick])

  useEffect(() => {
    if (!a || !b) {
      setData(null)
      return
    }
    let live = true
    setLoading(true)
    setError('')
    getComparison(a, b)
      .then((c) => { if (live) setData(c) })
      .catch((err: Error) => {
        if (!live) return
        setData(null)
        setError(err.message)
      })
      .finally(() => { if (live) setLoading(false) })
    return () => { live = false }
  }, [a, b])

  const swap = () => {
    setA(b)
    setB(a)
  }

  const sideText = data
    ? ['right', 'left'].filter((s) => data.sides[s]).map((s) => `${s === 'right' ? 'Right' : 'Left'} eye ${data.sides[s].score.toFixed(2)}`).join(', ')
    : ''

  return (
    <div className="compare-page">
      <div className="cmp-top">
        <CompareSide letter="A" value={a} card={data?.a ?? null} jobs={jobs} subjects={subjects} onChange={setA} onOpen={onOpen} />

        <section className={`panel cmp-verdict ${data && data.score !== null ? (data.matched ? 'same' : 'diff') : ''}`} aria-live="polite">
          {data && data.score !== null ? (
            <>
              <strong className="cmp-call">{data.matched ? 'Same person' : 'Different person'}</strong>
              <span className="mono cmp-score">{data.score.toFixed(2)}</span>
              <div className="cmp-bar">
                <div style={{ width: `${clamp(data.score) * 100}%` }} />
                <span style={{ left: `${clamp(data.match_line) * 100}%` }} />
              </div>
              <span className="hint">Match line {data.match_line.toFixed(2)}. {sideText}</span>
            </>
          ) : (
            <span className="hint">
              {loading ? 'Comparing' : data ? 'These two have no eye in common to compare.' : 'Pick a person for A and for B.'}
            </span>
          )}
          {sameRef(a, b) && <span className="check-note">A and B are the same upload.</span>}
          <button type="button" className="btn-ghost btn-small" disabled={!a || !b} onClick={swap}><SwapIcon size={14} />Swap A and B</button>
        </section>

        <CompareSide letter="B" value={b} card={data?.b ?? null} jobs={jobs} subjects={subjects} onChange={setB} onOpen={onOpen} />
      </div>

      {error && <p className="error">{error}</p>}

      {data ? (
        <div className="cmp-eyes">
          {['right', 'left'].map((side) => <EyeCompare key={side} side={side} data={data} />)}
        </div>
      ) : (
        <section className="panel cmp-empty">
          <p className="hint">{loading ? 'Comparing' : 'Once A and B are picked, both eyes show here side by side, picture by picture.'}</p>
        </section>
      )}
    </div>
  )
}