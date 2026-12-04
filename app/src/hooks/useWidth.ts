import { useEffect, useRef, useState } from 'react'

/** Width of an element, kept current as it resizes, so charts draw at their real size. */
export function useWidth<T extends HTMLElement>(initial = 400) {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(initial)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(200, Math.round(entry.contentRect.width))))
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  return [ref, width] as const
}