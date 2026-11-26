/* Birdsong ID service worker: keeps the app and its model on the device so it
   opens without a connection after the first visit. */
var SHELL = 'birdsong-id-shell-v1';
var MODEL = 'birdsong-id-model-v1';
var SHELL_FILES = ['./', 'index.html', 'manifest.webmanifest', 'js/tf.min.js', 'js/engine.js', 'js/worker.js',
  'js/capture-worklet.js', 'icons/icon-180.png', 'icons/icon-192.png', 'icons/icon-512.png'];
var MODEL_FILES = ["models/birdnet/area-model/model.json", "models/birdnet/area-model/weights-01of02.b64.txt", "models/birdnet/area-model/weights-02of02.b64.txt", "models/birdnet/model.json", "models/birdnet/weights-01of07.b64.txt", "models/birdnet/weights-02of07.b64.txt", "models/birdnet/weights-03of07.b64.txt", "models/birdnet/weights-04of07.b64.txt", "models/birdnet/weights-05of07.b64.txt", "models/birdnet/weights-06of07.b64.txt", "models/birdnet/weights-07of07.b64.txt", "models/birdnet/labels/en_uk.txt", "media/example.mp3"];

self.addEventListener('install', function (e) {
  e.waitUntil(caches.open(SHELL).then(function (c) { return c.addAll(SHELL_FILES); }).then(function () { return self.skipWaiting(); }));
});
self.addEventListener('activate', function (e) {
  e.waitUntil(caches.keys().then(function (keys) {
    return Promise.all(keys.filter(function (k) { return k.indexOf('birdsong-id-shell-') === 0 && k !== SHELL; }).map(function (k) { return caches.delete(k); }));
  }).then(function () { return self.clients.claim(); }));
});

function isLarge(url) { return url.pathname.indexOf('/models/') !== -1 || url.pathname.indexOf('/media/') !== -1; }
function store(req, res) {
  if (!res || !res.ok) return;
  var copy = res.clone();
  caches.open(isLarge(new URL(req.url)) ? MODEL : SHELL).then(function (c) { return c.put(req, copy); }).catch(function () {});
}
// Stores any model file not kept yet. The page asks for this once the model has loaded.
function fillModel() {
  return caches.open(MODEL).then(function (c) {
    return MODEL_FILES.reduce(function (p, f) {
      return p.then(function () {
        return c.match(f).then(function (hit) { return hit || c.add(f); }).catch(function () {});
      });
    }, Promise.resolve());
  });
}
self.addEventListener('message', function (e) {
  if (e.data === 'keep-model') e.waitUntil(fillModel());
});
self.addEventListener('fetch', function (e) {
  var req = e.request;
  if (req.method !== 'GET') return;
  var url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  if (req.mode === 'navigate' || /\/index\.html$/.test(url.pathname)) {
    // The page itself: newest copy when online, kept copy when not.
    e.respondWith(fetch(req).then(function (res) { store(req, res); return res; }).catch(function () {
      return caches.match(req, { ignoreSearch: true }).then(function (hit) { return hit || caches.match('index.html'); });
    }));
    return;
  }
  e.respondWith(caches.match(req).then(function (hit) {
    return hit || fetch(req).then(function (res) { store(req, res); return res; });
  }));
});
