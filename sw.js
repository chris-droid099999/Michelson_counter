/**
 * Service Worker for offline lab caching (app shell + ONNX models + ORT WASM).
 */
const CACHE_NAME = "michelson-realtime-v3";
const PRECACHE = [
  "./models/fringe_flow_nano.onnx",
];

self.addEventListener("install", (ev) => {
  ev.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(PRECACHE).catch(() => {}))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (ev) => {
  ev.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (ev) => {
  if (ev.request.method !== "GET") return;
  const url = new URL(ev.request.url);
  if (url.origin !== location.origin) return;
  // Network-first for app shell (HTML/JS/CSS) so updates always apply immediately;
  // cache-first only for heavy immutable model & WASM binaries.
  const isBinary = url.pathname.endsWith(".onnx") || url.pathname.endsWith(".wasm") || url.pathname.endsWith(".mjs");
  if (!isBinary) return;
  ev.respondWith(
    caches.match(ev.request).then((hit) => {
      if (hit) return hit;
      return fetch(ev.request).then((resp) => {
        if (resp.ok) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(ev.request, clone)).catch(() => {});
        }
        return resp;
      });
    })
  );
});
