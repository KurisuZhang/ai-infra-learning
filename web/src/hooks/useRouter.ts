import { useCallback, useEffect, useState } from 'react';
import type { SimulatorId } from '../types/curriculum';

export type Route =
  | { page: 'home' }
  | { page: 'lesson'; lessonId: string; sectionId?: string }
  | { page: 'audit'; highlightSourceId?: string }
  | { page: 'playground'; simId?: SimulatorId }
  | { page: 'labs'; tier?: 'all' | 'mac' | 'colab' | 'gpu96' };

function parseHash(rawHash: string): Route {
  const cleaned = rawHash.replace(/^#/, '') || '/';
  const [pathPart, queryOrAnchor] = cleaned.split('?');
  const segments = pathPart.split('/').filter(Boolean);

  if (segments.length === 0) {
    return { page: 'home' };
  }

  const head = segments[0];
  if (head === 'lesson' && segments[1]) {
    const params = new URLSearchParams(queryOrAnchor ?? '');
    return {
      page: 'lesson',
      lessonId: decodeURIComponent(segments[1]),
      sectionId: params.get('section') ?? undefined,
    };
  }

  if (head === 'audit') {
    const params = new URLSearchParams(queryOrAnchor ?? '');
    return {
      page: 'audit',
      highlightSourceId: params.get('source') ?? undefined,
    };
  }

  if (head === 'playground') {
    return {
      page: 'playground',
      simId: segments[1] ? (decodeURIComponent(segments[1]) as SimulatorId) : undefined,
    };
  }

  if (head === 'labs') {
    const params = new URLSearchParams(queryOrAnchor ?? '');
    const tierParam = params.get('tier');
    const tier =
      tierParam === 'mac' || tierParam === 'colab' || tierParam === 'gpu96' ? tierParam : 'all';
    return { page: 'labs', tier };
  }

  return { page: 'home' };
}

export function routeToHash(route: Route): string {
  switch (route.page) {
    case 'home':
      return '#/';
    case 'lesson':
      return route.sectionId
        ? `#/lesson/${encodeURIComponent(route.lessonId)}?section=${encodeURIComponent(route.sectionId)}`
        : `#/lesson/${encodeURIComponent(route.lessonId)}`;
    case 'audit':
      return route.highlightSourceId
        ? `#/audit?source=${encodeURIComponent(route.highlightSourceId)}`
        : '#/audit';
    case 'playground':
      return route.simId
        ? `#/playground/${encodeURIComponent(route.simId)}`
        : '#/playground';
    case 'labs':
      return route.tier && route.tier !== 'all' ? `#/labs?tier=${route.tier}` : '#/labs';
  }
}

export function useRouter() {
  const [route, setRoute] = useState<Route>(() =>
    typeof window !== 'undefined' ? parseHash(window.location.hash) : { page: 'home' },
  );

  useEffect(() => {
    const onHashChange = () => {
      setRoute(parseHash(window.location.hash));
    };
    window.addEventListener('hashchange', onHashChange);
    return () => window.removeEventListener('hashchange', onHashChange);
  }, []);

  const navigate = useCallback((next: Route) => {
    const nextHash = routeToHash(next);
    if (window.location.hash === nextHash) {
      setRoute(next);
    } else {
      window.location.hash = nextHash;
    }
    if (next.page === 'lesson' && next.sectionId) {
      window.setTimeout(() => {
        const el = document.getElementById(next.sectionId!);
        if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }, 60);
    } else {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, []);

  return { route, navigate };
}
