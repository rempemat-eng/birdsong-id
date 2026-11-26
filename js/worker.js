/* Birdsong ID: runs the inference engine off the main thread. */
importScripts('tf.min.js', 'engine.js');

var base = new URL('../models/birdnet/', self.location.href).href;

self.onmessage = async function (ev) {
  var m = ev.data;
  try {
    if (m.type === 'init') {
      var info = await BirdEngine.init({
        base: base,
        backends: m.backends,
        onProgress: function (stage, p) { self.postMessage({ type: 'progress', stage: stage, p: p }); }
      });
      self.postMessage({ type: 'ready', id: m.id, info: info });
    } else if (m.type === 'predict') {
      var rows = await BirdEngine.predict(m.pcm, m.n);
      self.postMessage({ type: 'done', id: m.id, rows: rows });
    } else if (m.type === 'area') {
      var scores = await BirdEngine.areaScores(m.lat, m.lon, m.week);
      self.postMessage({ type: 'done', id: m.id, scores: scores });
    }
  } catch (e) {
    self.postMessage({ type: 'fail', id: m.id, message: String(e && e.message || e) });
  }
};
