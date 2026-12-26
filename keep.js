// Keeps the engine on the device, so the next start is quick. Change the number when one of the large files changes.
const BOX = 'photofix-1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(x => x !== BOX).map(x => caches.delete(x)))).then(() => self.clients.claim())));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url); if (e.request.method !== 'GET' || u.origin !== location.origin || !u.pathname.includes('/engine/')) return;
  const code = /\/(worker|mesh)\.mjs$|\.py$/.test(u.pathname);          // our own code: newest first, the kept copy only without internet
  e.respondWith(caches.open(BOX).then(async c => {
    const had = await c.match(e.request); if (had && !code) return had;
    try { const r = await fetch(e.request, code ? {cache: 'no-cache'} : {}); if (r.status === 200) c.put(e.request, r.clone()).catch(() => {}); return r; } catch (x) { if (had) return had; throw x; }
  }));
});
