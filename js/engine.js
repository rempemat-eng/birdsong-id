/*
 * Birdsong ID inference engine.
 * Runs the BirdNET v2.4 TensorFlow.js model. Loaded inside a Web Worker
 * (js/worker.js) or, as a fallback, directly on the page. Needs the global `tf`.
 *
 * The spectrogram layer and the WebGL STFT kernel are adapted from
 * github.com/georg95/birdnet-web and github.com/birdnet-team/real-time-pwa (MIT).
 * BirdNET models: K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab
 * of Ornithology, and Chemnitz University of Technology (CC BY-SA 4.0).
 */
(function (g) {
  'use strict';
  var WIN = 144000;            // 3 s at 48 kHz, the model's fixed input length
  var KEEP_ABOVE = 0.03;       // scores below this are never reported
  var KEEP_TOP = 25;           // at most this many classes per window

  var model = null, area = null, backendName = null, registered = false;

  /* ---------- real part of a windowed FFT, for backends without WebGL ---------- */
  var fftTables = {};
  function tablesFor(n) {
    if (fftTables[n]) return fftTables[n];
    var bits = Math.log2(n) | 0, rev = new Uint32Array(n), i, j, r;
    for (i = 0; i < n; i++) {
      r = 0;
      for (j = 0; j < bits; j++) if (i & (1 << j)) r |= 1 << (bits - 1 - j);
      rev[i] = r;
    }
    var cos = new Float64Array(n / 2), sin = new Float64Array(n / 2), hann = new Float64Array(n);
    for (i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = -Math.sin(2 * Math.PI * i / n); }
    for (i = 0; i < n; i++) hann[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
    return (fftTables[n] = { rev: rev, cos: cos, sin: sin, hann: hann });
  }
  function stftRealPart(x, frameLength, frameStep) {
    var n = frameLength, half = n / 2, t = tablesFor(n);
    var frames = ((x.length - n + frameStep) / frameStep) | 0;
    var out = new Float32Array(frames * (half + 1));
    var re = new Float64Array(n), im = new Float64Array(n);
    for (var f = 0; f < frames; f++) {
      var off = f * frameStep, i;
      for (i = 0; i < n; i++) { re[t.rev[i]] = x[off + i] * t.hann[i]; im[i] = 0; }
      for (var len = 2; len <= n; len <<= 1) {
        var h = len >> 1, step = n / len;
        for (var s = 0; s < n; s += len) {
          for (var k = 0; k < h; k++) {
            var wr = t.cos[k * step], wi = t.sin[k * step];
            var a = s + k, b = a + h;
            var xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
            re[b] = re[a] - xr; im[b] = im[a] - xi;
            re[a] += xr; im[a] += xi;
          }
        }
      }
      var base = f * (half + 1);
      for (i = 0; i <= half; i++) out[base + i] = re[i];
    }
    return { values: out, shape: [frames, half + 1] };
  }

  /* ---------- custom layer and kernels the model file refers to ---------- */
  function register() {
    if (registered) return;
    registered = true;

    class MelSpecLayerSimple extends tf.layers.Layer {
      constructor(config) {
        super(config);
        this.frameStep = config.frameStep;
        this.frameLength = config.frameLength;
        this.specShape = config.specShape;
        this.melFilterbank = tf.tensor2d(config.melFilterbank);
      }
      build(inputShape) {
        this.magScale = this.addWeight('magnitude_scaling', [], 'float32', tf.initializers.constant({ value: 1.23 }));
        super.build(inputShape);
      }
      computeOutputShape(inputShape) {
        return [inputShape[0], this.specShape[0], this.specShape[1], 1];
      }
      call(inputs) {
        var self = this;
        return tf.tidy(function () {
          var x = inputs[0];
          return tf.stack(x.split(x.shape[0]).map(function (input) {
            var spec = input.squeeze();
            spec = tf.sub(spec, tf.min(spec, -1, true));
            spec = tf.div(spec, tf.max(spec, -1, true).add(1e-6));
            spec = tf.sub(spec, 0.5).mul(2.0);
            spec = tf.engine().runKernel('STFT', { signal: spec, frameLength: self.frameLength, frameStep: self.frameStep });
            spec = tf.matMul(spec, self.melFilterbank).pow(2.0);
            spec = spec.pow(tf.div(1.0, tf.add(1.0, tf.exp(self.magScale.read()))));
            spec = tf.reverse(spec, -1);
            return tf.transpose(spec).expandDims(-1);
          }));
        });
      }
      static get className() { return 'MelSpecLayerSimple'; }
    }
    tf.serialization.registerClass(MelSpecLayerSimple);

    tf.registerKernel({
      kernelName: 'STFT',
      backendName: 'cpu',
      kernelFunc: function (args) {
        var backend = args.backend, inp = args.inputs;
        var r = stftRealPart(backend.readSync(inp.signal.dataId), inp.frameLength, inp.frameStep);
        return { dataId: backend.write(r.values, r.shape, 'float32'), shape: r.shape, dtype: 'float32' };
      }
    });

    tf.registerKernel({
      kernelName: 'STFT',
      backendName: 'webgl',
      kernelFunc: function (args) {
        var backend = args.backend, signal = args.inputs.signal;
        var frameLength = args.inputs.frameLength, frameStep = args.inputs.frameStep;
        var innerDim = frameLength / 2;
        var batch = ((signal.size - frameLength + frameStep) / frameStep) | 0;
        // Stage 1: Hann window and bit-reversed packing
        var current = backend.runWebGLProgram({
          variableNames: ['x'],
          outputShape: [batch, frameLength],
          userCode: 'void main(){' +
            'ivec2 c=getOutputCoords();' +
            'int p=c[1]%' + innerDim + ';' +
            'int k=0;' +
            'for(int i=0;i<' + Math.log2(innerDim) + ';++i){' +
            'if((p & (1<<i))!=0){ k|=(1<<(' + (Math.log2(innerDim) - 1) + '-i)); }' +
            '}' +
            'int i=2*k;' +
            'if(c[1]>=' + innerDim + '){ i=2*(k%' + innerDim + ')+1; }' +
            'int q=c[0]*' + frameLength + '+i;' +
            'float val=getX((q/' + frameLength + ')*' + frameStep + '+ q % ' + frameLength + ');' +
            'float cosArg=' + (2.0 * Math.PI / frameLength) + '*float(q);' +
            'float mul=0.5-0.5*cos(cosArg);' +
            'setOutput(val*mul);' +
            '}'
        }, [signal], 'float32');
        // Stage 2: FFT butterflies
        for (var len = 1; len < innerDim; len *= 2) {
          var prev = current;
          current = backend.runWebGLProgram({
            variableNames: ['x'],
            outputShape: [batch, innerDim * 2],
            userCode: 'void main(){' +
              'ivec2 c=getOutputCoords();' +
              'int b=c[0];' +
              'int i=c[1];' +
              'int k=i%' + innerDim + ';' +
              'int isHigh=(k%' + (len * 2) + ')/' + len + ';' +
              'int highSign=(1 - isHigh*2);' +
              'int baseIndex=k - isHigh*' + len + ';' +
              'float t=' + (Math.PI / len) + '*float(k%' + len + ');' +
              'float a=cos(t);' +
              'float bsin=sin(-t);' +
              'float oddK_re=getX(b, baseIndex+' + len + ');' +
              'float oddK_im=getX(b, baseIndex+' + (len + innerDim) + ');' +
              'if(i<' + innerDim + '){' +
              'float evenK_re=getX(b, baseIndex);' +
              'setOutput(evenK_re + (oddK_re*a - oddK_im*bsin)*float(highSign));' +
              '} else {' +
              'float evenK_im=getX(b, baseIndex+' + innerDim + ');' +
              'setOutput(evenK_im + (oddK_re*bsin + oddK_im*a)*float(highSign));' +
              '}' +
              '}'
          }, [prev], 'float32');
          backend.disposeIntermediateTensorInfo(prev);
        }
        // Stage 3: real part of the one-sided spectrum
        var real = backend.runWebGLProgram({
          variableNames: ['x'],
          outputShape: [batch, innerDim + 1],
          userCode: 'void main(){' +
            'ivec2 c=getOutputCoords();' +
            'int b=c[0];' +
            'int i=c[1];' +
            'int zI=i%' + innerDim + ';' +
            'int conjI=(' + innerDim + '-i)%' + innerDim + ';' +
            'float Zk0=getX(b,zI);' +
            'float Zk1=getX(b,zI+' + innerDim + ');' +
            'float Zk_conj0=getX(b,conjI);' +
            'float Zk_conj1=-getX(b,conjI+' + innerDim + ');' +
            'float t=' + (-2.0 * Math.PI) + '*float(i)/float(' + (innerDim * 2) + ');' +
            'float diff0=Zk0 - Zk_conj0;' +
            'float diff1=Zk1 - Zk_conj1;' +
            'float result=(Zk0+Zk_conj0 + cos(t)*diff1 + sin(t)*diff0)*0.5;' +
            'setOutput(result);' +
            '}'
        }, [current], 'float32');
        backend.disposeIntermediateTensorInfo(current);
        return real;
      }
    });
  }

  // The weight files are stored as base64 text; hand TensorFlow.js the bytes.
  function weightFetch(url, init) {
    return fetch(url, init).then(function (r) {
      if (!r.ok || !/\.b64\.txt(\?|$)/.test(String(url))) return r;
      return r.text().then(function (t) {
        var bin = atob(t.trim()), n = bin.length, bytes = new Uint8Array(n);
        for (var i = 0; i < n; i++) bytes[i] = bin.charCodeAt(i);
        return new Response(bytes.buffer, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } });
      });
    });
  }

  /* ---------- public API ---------- */

  // opts.base: URL of the models/birdnet/ folder. opts.backends: order to try.
  async function init(opts) {
    var onProgress = opts.onProgress || function () {};
    register();
    var order = opts.backends || ['webgl', 'cpu'];
    backendName = null;
    for (var i = 0; i < order.length; i++) {
      var ok = false;
      try { ok = await tf.setBackend(order[i]); } catch (e) { ok = false; }
      if (ok) { backendName = order[i]; break; }
    }
    if (!backendName) throw new Error('no-backend');
    await tf.ready();

    model = await tf.loadLayersModel(opts.base + 'model.json', {
      fetchFunc: weightFetch,
      onProgress: function (p) { onProgress('model', p); }
    });
    onProgress('warmup', 1);
    tf.tidy(function () { model.predict(tf.zeros([1, WIN])).dataSync(); });
    try {
      area = await tf.loadGraphModel(opts.base + 'area-model/model.json', { fetchFunc: weightFetch });
    } catch (e) { area = null; }
    return { backend: backendName, classes: model.outputs[0].shape[1], hasArea: !!area };
  }

  // pcm: Float32Array holding n windows of 144000 samples. Returns, per window,
  // a list of [classIndex, confidence] pairs sorted from most to least confident.
  async function predict(pcm, n) {
    var input = tf.tensor2d(pcm, [n, WIN]);
    var out = model.predict(input);
    var data = await out.data();
    input.dispose(); out.dispose();
    var classes = data.length / n, rows = [];
    for (var w = 0; w < n; w++) {
      var row = [], base = w * classes;
      for (var c = 0; c < classes; c++) {
        var v = data[base + c];
        if (v >= KEEP_ABOVE) row.push([c, Math.round(v * 1000) / 1000]);
      }
      row.sort(function (a, b) { return b[1] - a[1]; });
      rows.push(row.slice(0, KEEP_TOP));
    }
    return rows;
  }

  // How likely each class is at this place and week of the year (1 to 48).
  async function areaScores(lat, lon, week) {
    if (!area) return null;
    var input = tf.tensor2d([[lat, lon, week]]);
    var out = area.predict(input);
    var data = await out.data();
    input.dispose(); out.dispose();
    return new Float32Array(data);
  }

  g.BirdEngine = { init: init, predict: predict, areaScores: areaScores, WIN: WIN };
})(typeof self !== 'undefined' ? self : this);
