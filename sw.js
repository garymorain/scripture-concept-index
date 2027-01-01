const CACHE_NAME = "sci-index-v10";
const PRECACHE_URLS = [
  "./",
  "./index.html",
  "./manifest.webmanifest",
  "./web/icons/icon-192.png",
  "./web/icons/icon-512.png",
  "./data/index/library_index.json"
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE_URLS))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(
        keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

async function networkFirst(req, fallbackKey = null, timeoutMs = 500) {
  const cache = await caches.open(CACHE_NAME);
  const cached = await cache.match(fallbackKey || req, { ignoreSearch: Boolean(fallbackKey) });
  const ctrl = cached ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), timeoutMs) : null;
  try {
    const resp = await fetch(req, ctrl ? { cache: "no-cache", signal: ctrl.signal } : { cache: "no-cache" });
    if (resp.ok) {
      const url = new URL(req.url);
      if (!url.search) {
        cache.put(fallbackKey || req, resp.clone());
      } else if (!fallbackKey) {
        cache.put(req, resp.clone());
      }
    }
    return resp;
  } catch (_) {
    return cached || new Response("Offline", { status: 503 });
  } finally {
    if (timer) clearTimeout(timer);
  }
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;

  // Navigation requests (including Web Share Target GET ?title=&text=&url=): network-first
  if (req.mode === "navigate") {
    event.respondWith(networkFirst(req, "./index.html"));
    return;
  }

  // Always prefer fresh index JSON & HTML when online, falling back to cache offline
  if (
    url.pathname.endsWith("/library_index.json") ||
    url.pathname.endsWith("/jtc_index.json") ||
    url.pathname.endsWith("/index.html")
  ) {
    event.respondWith(networkFirst(req));
    return;
  }

  // Icons & manifest: stale-while-revalidate for instant load
  event.respondWith(
    caches.open(CACHE_NAME).then(async (cache) => {
      const cached = await cache.match(req);
      const networkPromise = fetch(req)
        .then((resp) => {
          if (resp.ok) cache.put(req, resp.clone());
          return resp;
        })
        .catch(() => null);
      return cached || (await networkPromise) || new Response("Offline", { status: 503 });
    })
  );
});
