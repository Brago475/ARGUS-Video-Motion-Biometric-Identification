import type { AskCard, CardEye, PersonCardData } from '../aiApi'
import { clock, pid } from '../utils/view'
import EnhanceCard from './EnhanceCard'
import { UserIcon } from './icons'

type Actions = {
  currentJob: string | null
  currentCode: string | null
  onCompare: (job: string, person: number, subject?: string) => void
  onCard: (person: number) => void
  onSeek: (t: number) => void
}

function Eye({ eye, label }: { eye?: CardEye; label: string }) {
  return eye ? <img className="ak-pic" src={eye.image} alt={label} /> : <span className="ak-pic ak-none" />
}

function Mini({ c, tone }: { c: PersonCardData; tone?: 'a' | 'b' }) {
  const who = `${c.video} ${pid(c.person)}`
  return (
    <div className="ak-mini">
      <span className={`ak-who mono ${tone ?? ''}`}>{tone ? `${tone.toUpperCase()}, ` : ''}{who}</span>
      <div className="ak-pics">
        {c.face ? <img className="ak-pic" src={c.face} alt={`Face of ${who}`} /> : <span className="ak-pic ak-none"><UserIcon size={16} /></span>}
        <Eye eye={c.eyes.right} label={`Right eye of ${who}`} />
        <Eye eye={c.eyes.left} label={`Left eye of ${who}`} />
      </div>
      {c.id && <span className="ak-id mono">{c.id}</span>}
    </div>
  )
}

/** Faces, eyes, frames and comparisons the assistant's tools found, with links into the app. */
export default function AskCards({ cards, currentJob, currentCode, onCompare, onCard, onSeek }: { cards: AskCard[] } & Actions) {
  return (
    <>
      {cards.map((card, i) => {
        if (card.type === 'compare') {
          const tone = card.verdict === 'same person' ? 'good' : ''
          return (
            <div className="ak-card" key={i}>
              <div className="ak-pair">
                <Mini c={card.a} tone="a" />
                <Mini c={card.b} tone="b" />
              </div>
              <div className="ak-line">
                <strong className={`mono ak-score ${tone}`}>{card.score !== null ? card.score.toFixed(2) : '-'}</strong>
                <span className={`ak-verdict ${tone}`}>{card.verdict[0].toUpperCase() + card.verdict.slice(1)}</span>
                <span className="ak-grow" />
                <button type="button" className="ak-link" onClick={() => onCompare(card.a.job, card.a.person, card.b.id || undefined)}>
                  Open in Compare
                </button>
              </div>
            </div>
          )
        }
        if (card.type === 'frame') {
          return (
            <div className="ak-card" key={i}>
              <img className="ak-frame" src={card.image} alt={`${card.video} at ${clock(card.t)}`} />
              <div className="ak-line">
                <strong className="mono">{card.video} at {card.t.toFixed(1)} s</strong>
                <span className="hint">{card.people.length ? card.people.join(', ') : 'No one tracked'}</span>
                <span className="ak-grow" />
                {card.video === currentCode && (
                  <button type="button" className="ak-link" onClick={() => onSeek(card.t)}>Go to this moment</button>
                )}
              </div>
            </div>
          )
        }
        if (card.type === 'enhance') {
          return <EnhanceCard key={i} card={card} current={card.video === currentCode} onSeek={onSeek} />
        }
        if (card.type === 'person') {
          return (
            <div className="ak-card" key={i}>
              <Mini c={card} />
              {card.job === currentJob && (
                <button type="button" className="ak-link" onClick={() => onCard(card.person)}>Open person card</button>
              )}
            </div>
          )
        }
        return (
          <div className="ak-card ak-row" key={i}>
            <img className="ak-eye-big" src={card.image} alt={`${card.side} eye of ${card.video} ${pid(card.person)}`} />
            {card.iris && <img className="ak-iris" src={card.iris} alt="Iris map" />}
            <div className="ak-eye-text">
              <strong className="mono">{card.video} {pid(card.person)}, {card.side} eye</strong>
              <span className="hint">Iris {card.iris_px ?? '-'} px</span>
              {card.video === currentCode && (
                <button type="button" className="ak-link" onClick={() => onCard(card.person)}>Open person card</button>
              )}
            </div>
          </div>
        )
      })}
    </>
  )
}