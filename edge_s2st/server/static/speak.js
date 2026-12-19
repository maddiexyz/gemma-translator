// Speaker page: microphone -> 16 kHz s16le, 20 ms packets -> /ws/speak (needs https or localhost).
// AudioWorklet when available, ScriptProcessorNode otherwise. A text monitor shows what listeners get.
'use strict';
(function () {
  var $ = function (id) { return document.getElementById(id); };
  var ws = null, ctx = null, stream = null, node = null, live = false, mon = null, info = null, segs = {};

  function status(t, cls) { $('status').textContent = t; $('dot').className = 'dot' + (cls ? ' ' + cls : ''); }

  function init() {
    fetch('/api/info', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (i) {
      info = i;
      i.channels.forEach(function (c) {
        if (c.id === 'en') return;
        var o = document.createElement('option'); o.value = c.id; o.textContent = c.name + ' · ' + c.native; $('monLang').appendChild(o);
      });
      $('monLang').value = localStorage.getItem('s2st.monLang') || 'fra_Latn';
      $('monLang').onchange = function () { localStorage.setItem('s2st.monLang', $('monLang').value); monitor(); };
      monitor();
      if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        $('insecure').classList.remove('hidden'); $('panel').classList.add('hidden');
        if (i.speak && i.speak.https_port) $('httpsLink').href = 'https://' + location.hostname + ':' + i.speak.https_port + '/speak';
        else $('httpsLink').replaceWith(document.createTextNode('This device has no https port configured (--https-port).'));
      } else if (!i.speak || !i.speak.enabled) {
        status('This device is not taking browser microphone input.', 'warn');
        $('startBtn').disabled = true;
      }
    });
    $('code').value = localStorage.getItem('s2st.speakerCode') || '';
  }

  function start() {
    var code = $('code').value.trim();
    if (!code) { status('Enter the speaker code (printed in the device log).', 'warn'); return; }
    localStorage.setItem('s2st.speakerCode', code);
    $('startBtn').disabled = true;
    status('Opening the microphone…', 'warn');
    navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } })
      .then(function (s) {
        stream = s;
        ctx = new (window.AudioContext || window.webkitAudioContext)();
        return ctx.resume();
      }).then(function () {
        var proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
        ws = new WebSocket(proto + location.host + '/ws/speak?code=' + encodeURIComponent(code));
        ws.binaryType = 'arraybuffer';
        ws.onmessage = function (ev) {
          if (typeof ev.data !== 'string') return;
          var m = JSON.parse(ev.data);
          if (m.type === 'ready') goLive(); else if (m.type === 'error') status(m.message, 'warn');
        };
        ws.onclose = function () { var was = live; cleanup(); if (was) status('Disconnected. Press Start to go live again.', 'warn'); };
      }).catch(function (e) { status('Microphone not available: ' + e.message, 'warn'); cleanup(); });
  }

  function onPcm(buf) { if (ws && ws.readyState === 1) ws.send(buf); }
  function onLevel(v) { $('level').style.width = Math.min(100, Math.round(v * 400)) + '%'; }

  function goLive() {
    var src = ctx.createMediaStreamSource(stream), sink = ctx.createGain();
    sink.gain.value = 0;                                       // keep the graph running, silently
    var useWorklet = ctx.audioWorklet && typeof AudioWorkletNode === 'function';
    var p = useWorklet ? ctx.audioWorklet.addModule('/static/mic-worklet.js') : Promise.reject(new Error('no worklet'));
    p.then(function () {
      node = new AudioWorkletNode(ctx, 'mic-to-16k');
      node.port.onmessage = function (e) { if (e.data.pcm) onPcm(e.data.pcm); else if (e.data.level !== undefined) onLevel(e.data.level); };
      src.connect(node).connect(sink).connect(ctx.destination);
    }, function () {                                            // ScriptProcessor fallback (deprecated, still shipped)
      node = ctx.createScriptProcessor(2048, 1, 1);
      var step = ctx.sampleRate / 16000, pos = 0, prev = 0, out = new Int16Array(320), n = 0, alpha = 1 - Math.exp(-2 * Math.PI * 7000 / ctx.sampleRate), y = 0;
      node.onaudioprocess = function (e) {
        var x = e.inputBuffer.getChannelData(0), f = new Float32Array(x.length), sq = 0;
        for (var i = 0; i < x.length; i++) { y += alpha * (x[i] - y); f[i] = y; sq += x[i] * x[i]; }
        var q = pos;
        while (q < f.length - 1) {
          var k = Math.floor(q), fr = q - k, a = k < 0 ? prev : f[k], b = f[k + 1], v = Math.max(-1, Math.min(1, a + (b - a) * fr));
          out[n++] = v < 0 ? v * 32768 : v * 32767;
          if (n === 320) { onPcm(out.buffer); out = new Int16Array(320); n = 0; }
          q += step;
        }
        pos = q - f.length; prev = f[f.length - 1];
        onLevel(Math.sqrt(sq / x.length));
      };
      src.connect(node); node.connect(sink); sink.connect(ctx.destination);
    }).then(function () {
      live = true;
      status('LIVE: listeners are hearing you.', 'live');
      $('startBtn').classList.add('hidden'); $('stopBtn').classList.remove('hidden');
    });
  }

  function stop() {
    if (ws && ws.readyState === 1) ws.send('stop');
    if (ws) ws.close();
    cleanup();
    status('Stopped. The last sentence is still being translated.');
  }

  function cleanup() {
    live = false;
    try { if (node) node.disconnect(); } catch (e) { /* ignore */ }
    if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
    if (ctx) ctx.close();
    node = stream = ctx = ws = null;
    $('level').style.width = '0%';
    $('startBtn').disabled = false; $('startBtn').classList.remove('hidden'); $('stopBtn').classList.add('hidden');
  }

  function monitor() {
    if (mon) { mon.onclose = null; mon.close(); }
    segs = {};
    var lang = $('monLang').value, proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    mon = new WebSocket(proto + location.host + '/ws/listen?lang=' + encodeURIComponent(lang) + '&src=1&audio=0');
    mon.onmessage = function (ev) {
      if (typeof ev.data !== 'string') return;
      var m = JSON.parse(ev.data);
      if (m.type === 'text') show(m);
      else if (m.type === 'history') { (m.items || []).forEach(show); if (m.en) (m.en.items || []).forEach(show); }
    };
    mon.onclose = function () { setTimeout(monitor, 2000); };
  }

  function show(m) {
    var box = $('mon');
    if (box.querySelector('p.note')) box.textContent = '';
    var s = segs[m.seg];
    if (!s) {
      var el = document.createElement('div'); el.className = 'cap';
      var en = document.createElement('div'); en.className = 'src'; en.lang = 'en';
      var tr = document.createElement('div'); tr.className = 'tr';
      el.appendChild(en); el.appendChild(tr); box.prepend(el);
      s = segs[m.seg] = { en: en, tr: tr };
      while (box.childElementCount > 30) box.lastElementChild.remove();
    }
    if (m.lang === 'en') s.en.textContent = m.text;
    else {
      var c = info && info.channels.filter(function (x) { return x.id === m.lang; })[0];
      if (c) { s.tr.lang = c.bcp47; s.tr.dir = c.dir; }
      s.tr.textContent = m.text;
    }
  }

  $('startBtn').onclick = start;
  $('stopBtn').onclick = stop;
  window.addEventListener('beforeunload', function () { if (live && ws) ws.close(); });
  init();
})();
