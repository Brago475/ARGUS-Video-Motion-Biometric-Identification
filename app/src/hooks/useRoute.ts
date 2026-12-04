import { useCallback, useEffect, useState } from 'react'
import type { Tab } from '../components/Header'

export type Route = { tab: Tab; job: string | null }

const TABS: Tab[] = ['workspace', 'compare', 'library', 'reports']

function parse(hash: string): Route {
  const [tab, job] = hash.replace(/^#\/?/, '').split('/')
  return { tab: TABS.includes(tab as Tab) ? (tab as Tab) : 'workspace', job: job ? decodeURIComponent(job) : null }
}

function format(route: Route): string {
  return `#/${route.tab}${route.job ? `/${encodeURIComponent(route.job)}` : ''}`
}

/** Current tab and video, kept in the page address so a refresh or the back button returns to them. */
export function useRoute() {
  const [route, setRoute] = useState<Route>(() => parse(window.location.hash))

  useEffect(() => {
    const onChange = () => setRoute(parse(window.location.hash))
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])

  const go = useCallback((next: Partial<Route>) => {
    const target = { ...route, ...next }
    const hash = format(target)
    if (window.location.hash !== hash) window.history.pushState(null, '', hash)
    setRoute(target)
  }, [route])

  return [route, go] as const
}