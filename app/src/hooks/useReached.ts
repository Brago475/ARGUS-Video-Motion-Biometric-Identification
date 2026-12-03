import { useEffect, useState, type RefObject } from 'react'

const STEP_S = 0.1

/** Furthest time the video has played or been moved to; Infinity once it reaches the end. Resets for each job. */
export function useReached(video: RefObject<HTMLVideoElement | null>, key: string | null): number {
  const [reached, setReached] = useState(0)

  useEffect(() => {
    setReached(0)
    let best = 0
    let handle = 0
    const loop = () => {
      handle = requestAnimationFrame(loop)
      const v = video.current
      if (!v || best === Infinity) return
      const end = v.ended || (v.duration > 0 && v.currentTime >= v.duration - 0.1)
      if (end) {
        best = Infinity
        setReached(Infinity)
      } else if (v.currentTime > best + STEP_S || (v.paused && v.currentTime > best)) {
        best = v.currentTime
        setReached(best)
      }
    }
    handle = requestAnimationFrame(loop)
    return () => cancelAnimationFrame(handle)
  }, [video, key])

  return reached
}