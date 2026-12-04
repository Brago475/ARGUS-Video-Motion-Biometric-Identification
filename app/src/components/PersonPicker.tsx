import { useEffect, useState } from 'react'
import { getJob, type JobInfo, type Person, type PersonRef, type Subject } from '../api'
import { firstSource } from '../utils/compare'
import { personName, who } from '../utils/view'

type Props = {
  id: string
  value: PersonRef | null
  jobs: JobInfo[]
  subjects: Subject[]
  onChange: (p: PersonRef) => void
}

/** Pick a saved person, or a video and then one of its people. A video's people load only when it is chosen. */
export default function PersonPicker({ id, value, jobs, subjects, onChange }: Props) {
  const [chosen, setChosen] = useState<string | null>(null)
  const [people, setPeople] = useState<Person[]>([])
  const source = chosen ?? (value ? `j:${value.job}` : '')
  const job = source.startsWith('j:') ? source.slice(2) : null

  useEffect(() => {
    if (!job) {
      setPeople([])
      return
    }
    let live = true
    getJob(job)
      .then((d) => {
        if (!live) return
        const list = (d.result?.people ?? []).filter((p) => p.captures.length)
        setPeople(list)
        if (value?.job !== job && list[0]) onChange({ job, person: list[0].person })
      })
      .catch(() => { if (live) setPeople([]) })
    return () => { live = false }
  }, [job]) // eslint-disable-line react-hooks/exhaustive-deps

  const onSource = (v: string) => {
    setChosen(v)
    if (v.startsWith('s:')) {
      const s = subjects.find((x) => x.subject === v.slice(2))
      const ref = s && firstSource(s)
      if (ref) onChange(ref)
    }
  }

  return (
    <div className="picker">
      <label className="sr-only" htmlFor={id}>Saved person or video</label>
      <select id={id} value={source} onChange={(e) => onSource(e.target.value)}>
        <option value="" disabled>Pick a saved person or a video</option>
        {subjects.length > 0 && (
          <optgroup label="Saved people">
            {subjects.map((s) => <option key={s.subject} value={`s:${s.subject}`}>{who(s)}</option>)}
          </optgroup>
        )}
        <optgroup label="Videos">
          {jobs.map((j) => (
            <option key={j.id} value={`j:${j.id}`}>{j.code}, {j.title}{j.location ? `, ${j.location}` : ''}</option>
          ))}
        </optgroup>
      </select>
      {job && people.length > 1 && (
        <>
          <label className="sr-only" htmlFor={`${id}-person`}>Person in this video</label>
          <select id={`${id}-person`} className="picker-person" value={value?.job === job ? value.person : ''}
            onChange={(e) => onChange({ job, person: Number(e.target.value) })}>
            {people.map((p) => <option key={p.person} value={p.person}>{personName(p)}</option>)}
          </select>
        </>
      )}
    </div>
  )
}