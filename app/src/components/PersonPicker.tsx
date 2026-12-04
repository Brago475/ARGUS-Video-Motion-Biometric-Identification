import { useEffect, useState } from 'react'
import { getJob, type Person, type PersonRef, type Subject } from '../api'
import { firstSource, type PickJob } from '../utils/compare'
import { personName, who } from '../utils/view'

type Props = {
  id: string
  value: PersonRef | null
  jobs: PickJob[]
  subjects: Subject[]
  onChange: (p: PersonRef) => void
}

/** Pick a saved person, or a video and then one of its people. Videos without eye data cannot be picked. */
export default function PersonPicker({ id, value, jobs, subjects, onChange }: Props) {
  const [chosen, setChosen] = useState<string | null>(null)
  const [people, setPeople] = useState<Person[]>([])
  const [empty, setEmpty] = useState(false)
  const source = chosen ?? (value ? `j:${value.job}` : '')
  const job = source.startsWith('j:') ? source.slice(2) : null

  useEffect(() => {
    setEmpty(false)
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
        setEmpty(!list.length)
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
    <div className="picker-wrap">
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
              <option key={j.id} value={`j:${j.id}`} disabled={j.eye_data === false}>
                {j.code}, {j.title}{j.location ? `, ${j.location}` : ''}{j.eye_data === false ? ' (no eye data, upload again)' : ''}
              </option>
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
      {empty && <span className="check-note">No one in this video has usable eye pictures. Pick another video.</span>}
    </div>
  )
}