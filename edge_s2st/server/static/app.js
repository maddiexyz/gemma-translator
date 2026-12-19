// Edge S2ST listener page. Works on plain http://10.42.0.1/ (no secure-context API is required):
// WebSocket + AudioContext + AudioBufferSourceNode scheduling (jitter buffer), mu-law/PCM decode in
// JS, Opus through the vendored WASM decoder (WebAssembly is allowed on http). AudioWorklet,
// WebCodecs and Wake Lock need https, so they are optional here. Protocol: server/protocol.py.
'use strict';
(function () {
  var $ = function (id) { return document.getElementById(id); };
  var store = {
    get: function (k, d) { try { var v = localStorage.getItem('s2st.' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: function (k, v) { try { localStorage.setItem('s2st.' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } }
  };
  var qs = new URLSearchParams(location.search);

  var S = {
    info: null, ch: [], byId: {}, lang: null,
    audioOn: store.get('audio', true), voiceOn: store.get('voice', false), srcOn: store.get('src', false),
    size: store.get('size', 1.0), code: qs.get('code') || store.get('code', ''),
    ws: null, want: false, retry: 0, lastMsg: 0, hello: null, live: false,
    clockOffset: 0, bestRtt: 1e9, pongs: 0, lag: null, lagT: 0, audioLag: null,
    lastFseq: null, lastSeq: null, dropUntil: null
  };
  // Counters for debugging and automated tests (window.S2ST).
  var T = window.S2ST = { connects: 0, hellos: 0, text: 0, partials: 0, finals: 0, fseqGaps: 0, frames: 0,
    samples: 0, scheduled: 0, underruns: 0, resets: 0, seqGaps: 0, drops: 0, decodeErrors: 0, codec: null,
    opus: 'idle', jitter: 0, ctxState: null, lastText: '', errors: [] };
  window.addEventListener('error', function (e) { T.errors.push(String(e.message || e)); });

  // ------------------------------------------------------------------ channels / picker
  function chan(id) { return S.byId[id] || null; }
  function findLang(v) {
    if (!v) return null;
    v = String(v).toLowerCase();
    for (var i = 0; i < S.ch.length; i++) {
      var c = S.ch[i];
      if (c.id.toLowerCase() === v || c.bcp47.toLowerCase() === v || c.bcp47.toLowerCase().split('-')[0] === v ||
          c.id.toLowerCase().split('_')[0] === v) return c.id;
    }
    return null;
  }
  function buildPicker() {
    var g = $('grid');
    g.textContent = '';
    S.ch.forEach(function (c) {
      var b = document.createElement('button');
      b.setAttribute('aria-pressed', String(c.id === S.lang));
      var n = document.createElement('span');
      n.className = 'native'; n.textContent = c.native; n.lang = c.bcp47; n.dir = c.dir;
      var s = document.createElement('small');
      s.textContent = c.name;
      b.appendChild(n); b.appendChild(s);
      b.onclick = function () { choose(c.id, true); };
      g.appendChild(b);
    });
  }
  function showPicker(on) {
    $('picker').classList.toggle('hidden', !on);
    if (on) buildPicker();
  }
  function choose(id, gesture) {
    var changed = id !== S.lang;
    S.lang = id;
    store.set('lang', id);
    var c = chan(id);
    $('langNative').textContent = c.native;
    $('langNative').lang = c.bcp47;
    $('langNative').dir = c.dir;
    $('langName').textContent = c.name;
    document.title = c.native + ' · Live translation';
    showPicker(false);
    if (c.font && document.fonts && document.fonts.load) {        // fetch the caption font now
      document.fonts.load('1em "' + c.font + '"', c.native).catch(function () {});
    }
    voice.refresh();
    if (gesture) unlockAll();
    if (changed) {
      caps.clear();
      S.lastFseq = S.lastSeq = null;
      audio.stop();
      if (S.ws && S.ws.readyState === 1) send({ type: 'set', lang: id, audio: wantAudio(), codec: audio.pref(), src: S.srcOn });
      else connect();
    }
    if (!gesture && (S.audioOn || S.voiceOn) && !audio.unlocked) $('start').classList.remove('hidden');
  }

  // ------------------------------------------------------------------ captions
  var caps = {
    box: $('captions'), map: new Map(), order: [], max: 60, stick: true,
    ensure: function (seg) {
      var b = this.map.get(seg);
      if (b) return b;
      var c = chan(S.lang);
      var el = document.createElement('div');
      el.className = 'cap partial';
      var tr = document.createElement('div');
      tr.className = 'tr'; tr.lang = c ? c.bcp47 : 'en'; tr.dir = c ? c.dir : 'ltr';
      var src = document.createElement('div');
      src.className = 'src'; src.lang = 'en'; src.dir = 'ltr';
      el.appendChild(tr); el.appendChild(src);
      b = { seg: seg, el: el, tr: tr, src: src, final: false, rev: 0, srcFinal: false };
      var i = this.order.length;                        // keep segment order (normally append)
      while (i > 0 && this.order[i - 1].seg > seg) i--;
      if (i === this.order.length) this.box.appendChild(el); else this.box.insertBefore(el, this.order[i].el);
      this.order.splice(i, 0, b);
      this.map.set(seg, b);
      while (this.order.length > this.max) { var o = this.order.shift(); this.map.delete(o.seg); o.el.remove(); }
      $('empty').classList.add('hidden');
      return b;
    },
    text: function (m) {
      var b = this.ensure(m.seg);
      if (b.final && !m.final) return;
      if (m.rev && m.rev < b.rev) return;
      b.rev = m.rev || b.rev;
      setText(b.tr, m.text, m.final ? null : m.stable);
      if (m.final) {
        b.final = true; b.el.classList.remove('partial');
        this.dropStale(m.seg);
      }
      this.after();
    },
    dropStale: function (seg) {                       // partial-only blocks older than a final
      for (var i = this.order.length - 1; i >= 0; i--) {
        var o = this.order[i];
        if (o.seg < seg && !o.final && !o.srcFinal) { o.el.remove(); this.map.delete(o.seg); this.order.splice(i, 1); }
      }
    },
    source: function (m) {
      var b = this.ensure(m.seg);
      if (b.srcFinal && !m.final) return;
      b.src.textContent = m.text;
      if (m.final) b.srcFinal = true;
      this.after();
    },
    clear: function () {
      this.order.forEach(function (o) { o.el.remove(); });
      this.order = []; this.map.clear();
      $('empty').classList.remove('hidden');
    },
    after: function () { if (this.stick) this.box.scrollTop = this.box.scrollHeight; }
  };
  function setText(el, text, stable) {
    if (typeof stable === 'number' && stable > 0 && stable < text.length) {
      el.textContent = text.slice(0, stable);
      var u = document.createElement('span');
      u.className = 'unstable'; u.textContent = text.slice(stable);
      el.appendChild(u);
    } else {
      el.textContent = text;
    }
  }
  caps.box.addEventListener('scroll', function () {
    var b = caps.box;
    caps.stick = b.scrollTop + b.clientHeight >= b.scrollHeight - 48;
    $('jump').classList.toggle('hidden', caps.stick);
  }, { passive: true });
  $('jump').onclick = function () { caps.stick = true; caps.after(); $('jump').classList.add('hidden'); };

  // ------------------------------------------------------------------ audio engine
  var ULAW = new Float32Array(256);
  (function () {
    for (var i = 0; i < 256; i++) {
      var u = ~i & 0xff, t = ((u & 0x0f) << 3) + 0x84;
      t <<= (u & 0x70) >> 4;
      ULAW[i] = ((u & 0x80) ? (0x84 - t) : (t - 0x84)) / 32768;
    }
  })();
  var audio = {
    ctx: null, out: null, unlocked: false, playAt: 0, jb: 0.2, base: 0.2, maxAhead: 4.0,
    sources: [], opus: null, opusLoading: null, lastSeg: null, lastUnder: 0,
    ensure: function () {
      if (this.ctx) return this.ctx;
      var AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      try { if (navigator.audioSession) navigator.audioSession.type = 'playback'; } catch (e) { /* iOS 17+ only */ }
      this.ctx = new AC({ latencyHint: 'interactive' });
      this.out = this.ctx.createGain();
      this.out.connect(this.ctx.destination);
      var self = this;
      this.ctx.onstatechange = function () { T.ctxState = self.ctx.state; };
      return this.ctx;
    },
    unlock: function () {                                   // must run inside a tap / click
      var ctx = this.ensure();
      if (!ctx) return Promise.resolve(false);
      try {                                                 // iOS: start a silent buffer in the gesture
        var b = ctx.createBuffer(1, 1, 22050), s = ctx.createBufferSource();
        s.buffer = b; s.connect(ctx.destination); s.start(0);
      } catch (e) { /* ignore */ }
      var self = this;
      var p = ctx.state === 'running' ? Promise.resolve() : ctx.resume();
      return p.then(function () { self.unlocked = ctx.state === 'running'; T.ctxState = ctx.state; return self.unlocked; },
                    function () { return false; });
    },
    pref: function () {                                   // ?codec=pcm (or ulaw) forces a codec: debugging aid
      var f = qs.get('codec');
      if (f) return f;
      return this.opus ? 'opus,ulaw,pcm' : 'ulaw,pcm';
    },
    loadOpus: function () {
      if (this.opus || this.opusLoading) return this.opusLoading || Promise.resolve(true);
      if (typeof WebAssembly !== 'object') { T.opus = 'no-wasm'; return Promise.resolve(false); }
      var self = this;
      T.opus = 'loading';
      this.opusLoading = new Promise(function (resolve) {
        var sc = document.createElement('script');
        sc.src = '/static/vendor/opus-decoder.min.js';
        sc.charset = 'UTF-8';
        sc.onload = function () {
          try {
            var d = new window['opus-decoder'].OpusDecoder({ channels: 1, sampleRate: 48000 });
            d.ready.then(function () { self.opus = d; T.opus = 'ready'; resolve(true); },
                         function (e) { T.opus = 'failed'; T.errors.push('opus init ' + e); resolve(false); });
          } catch (e) { T.opus = 'failed'; T.errors.push('opus ' + e); resolve(false); }
        };
        sc.onerror = function () { T.opus = 'failed'; resolve(false); };
        document.head.appendChild(sc);
        setTimeout(function () { if (!self.opus && T.opus === 'loading') { T.opus = 'timeout'; resolve(false); } }, 8000);
      });
      return this.opusLoading;
    },
    stop: function () {
      this.sources.forEach(function (s) { try { s.stop(); } catch (e) { /* already ended */ } });
      this.sources = [];
      this.playAt = 0;
    },
    frame: function (buf) {
      var dv = new DataView(buf);
      if (buf.byteLength < 40 || dv.getUint8(0) !== 0x53 || dv.getUint8(1) !== 1) return;
      var codec = dv.getUint8(2), flags = dv.getUint8(3), hlen = dv.getUint8(5), npk = dv.getUint16(6, true);
      var c = chan(S.lang);
      if (!c || dv.getUint8(4) !== c.index) return;          // in flight from a previous language
      var seg = dv.getUint32(8, true), seq = dv.getUint32(12, true), sr = dv.getUint32(16, true), ns = dv.getUint32(20, true);
      var tSrc = dv.getFloat64(24, true);
      T.frames++;
      if (S.lastSeq !== null && seq !== S.lastSeq + 1 && !(S.dropUntil !== null && seq === S.dropUntil + 1)) T.seqGaps++;
      S.lastSeq = seq; S.dropUntil = null;
      if (!wantAudio() || !this.ctx || this.ctx.state !== 'running') return;
      var f32 = null, rate = sr;
      try {
        if (codec === 0) {
          var s16 = (hlen % 2 === 0) ? new Int16Array(buf, hlen, ns) : new Int16Array(buf.slice(hlen, hlen + 2 * ns));
          f32 = new Float32Array(ns);
          for (var i = 0; i < ns; i++) f32[i] = s16[i] / 32768;
        } else if (codec === 1) {
          var u8 = new Uint8Array(buf, hlen, ns);
          f32 = new Float32Array(ns);
          for (var j = 0; j < ns; j++) f32[j] = ULAW[u8[j]];
        } else if (codec === 2) {
          if (!this.opus || npk === 0) { if (npk) T.decodeErrors++; return; }
          var pk = [], off = hlen;
          for (var k = 0; k < npk; k++) { var n = dv.getUint16(off, true); off += 2; pk.push(new Uint8Array(buf, off, n)); off += n; }
          var r = this.opus.decodeFrames(pk);
          if (r.errors && r.errors.length) T.decodeErrors += r.errors.length;
          f32 = r.channelData[0]; rate = r.sampleRate;
        }
      } catch (e) { T.decodeErrors++; T.errors.push('decode ' + e); return; }
      if (f32 && f32.length) { T.samples += f32.length; this.play(f32, rate, (flags & 1) !== 0, seg, tSrc); }
    },
    play: function (f32, rate, first, seg, tSrc) {
      var ctx = this.ctx, buffer;
      try { buffer = ctx.createBuffer(1, f32.length, rate); }
      catch (e) {                                         // very old WebKit: rates < 22050 rejected
        f32 = resample(f32, rate, ctx.sampleRate); rate = ctx.sampleRate;
        buffer = ctx.createBuffer(1, f32.length, rate);
      }
      if (buffer.copyToChannel) buffer.copyToChannel(f32, 0); else buffer.getChannelData(0).set(f32);
      var now = ctx.currentTime;
      if (this.playAt < now + 0.005) {                     // idle (new burst) or underrun
        if (this.playAt > 0 && !first && seg === this.lastSeg) {
          T.underruns++; this.lastUnder = now;
          this.jb = Math.min(this.jb + 0.05, 0.6);        // adapt the jitter buffer upward
        }
        this.playAt = now + this.jb;
      } else if (this.playAt - now > this.maxAhead) {     // far behind: drop the backlog, go live
        this.stop(); T.resets++;
        this.playAt = now + this.jb;
      }
      if (now - this.lastUnder > 30 && this.jb > this.base) { this.jb = Math.max(this.base, this.jb - 0.02); this.lastUnder = now; }
      T.jitter = this.jb;
      var src = ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(this.out);
      src.start(this.playAt);
      var self = this;
      src.onended = function () { var i = self.sources.indexOf(src); if (i >= 0) self.sources.splice(i, 1); };
      this.sources.push(src);
      if (first && tSrc) {                                // when will this segment be heard?
        var lat = (ctx.outputLatency || ctx.baseLatency || 0);
        var heardEpoch = Date.now() / 1000 + (this.playAt - now) + lat + S.clockOffset;
        var l = heardEpoch - tSrc;
        if (l > -2 && l < 60) S.audioLag = S.audioLag === null ? l : S.audioLag * 0.7 + l * 0.3;
      }
      this.playAt += buffer.duration;
      this.lastSeg = seg;
      T.scheduled++;
    }
  };
  function resample(x, from, to) {
    var n = Math.max(1, Math.round(x.length * to / from)), y = new Float32Array(n), r = from / to;
    for (var i = 0; i < n; i++) { var p = i * r, k = Math.floor(p), f = p - k; y[i] = (x[k] || 0) * (1 - f) + (x[k + 1] || 0) * f; }
    return y;
  }
  function wantAudio() { return S.audioOn && !S.voiceOn; }

  // ------------------------------------------------------------------ phone voice (Web Speech API)
  var voice = {
    ok: 'speechSynthesis' in window && typeof window.SpeechSynthesisUtterance === 'function',
    v: null, pending: 0,
    refresh: function () {
      if (!this.ok || !S.lang) { this.v = null; updateButtons(); return; }
      var c = chan(S.lang), tag = c.bcp47.toLowerCase(), base = tag.split('-')[0], best = null;
      var vs = speechSynthesis.getVoices() || [];
      for (var i = 0; i < vs.length; i++) {
        var l = (vs[i].lang || '').toLowerCase().replace('_', '-');
        if (l === tag) { best = vs[i]; break; }
        if (!best && (l === base || l.indexOf(base + '-') === 0)) best = vs[i];
      }
      this.v = best;
      updateButtons();
    },
    unlock: function () {
      if (!this.ok) return;
      try { var u = new SpeechSynthesisUtterance(' '); u.volume = 0; speechSynthesis.speak(u); } catch (e) { /* ignore */ }
    },
    say: function (text) {
      if (!this.ok || !this.v || !text) return;
      if (this.pending >= 2) { speechSynthesis.cancel(); this.pending = 0; }   // stay live
      var u = new SpeechSynthesisUtterance(text), self = this;
      u.voice = this.v; u.lang = this.v.lang; u.rate = 1.05;
      u.onend = u.onerror = function () { self.pending = Math.max(0, self.pending - 1); };
      this.pending++;
      speechSynthesis.speak(u);
    },
    stop: function () { if (this.ok) { try { speechSynthesis.cancel(); } catch (e) { /* ignore */ } } this.pending = 0; }
  };
  if (voice.ok && 'onvoiceschanged' in speechSynthesis) speechSynthesis.onvoiceschanged = function () { voice.refresh(); };

  // ------------------------------------------------------------------ wake lock
  var wake = null;
  function keepAwake() {
    if (!('wakeLock' in navigator)) return Promise.resolve(false);   // needs https (secure context)
    return navigator.wakeLock.request('screen').then(function (l) {
      wake = l; l.addEventListener('release', function () { wake = null; }); return true;
    }, function () { return false; });
  }
  function unlockAll() {
    var p = (S.audioOn && !S.voiceOn) ? audio.unlock() : Promise.resolve(false);
    if (S.voiceOn) voice.unlock();
    keepAwake().then(function (ok) {
      if (!ok && !store.get('awakeHint', false)) {
        hint('Tip: keep the screen on while listening' +
             (('wakeLock' in navigator) ? '.' : ' (this page cannot do it over http).'), 6000);
        store.set('awakeHint', true);
      }
    });
    $('start').classList.add('hidden');
    return p.then(function (ok) {
      if (ok && wantAudio()) {
        audio.loadOpus().then(function () {
          if (S.ws && S.ws.readyState === 1) send({ type: 'set', audio: true, codec: audio.pref() });
        });
      }
    });
  }

  // ------------------------------------------------------------------ connection
  function send(o) { if (S.ws && S.ws.readyState === 1) S.ws.send(JSON.stringify(o)); }
  function setStatus(text, cls) { $('statusText').textContent = text; $('dot').className = 'dot' + (cls ? ' ' + cls : ''); }
  function connect() {
    if (!S.lang) return;
    if (S.ws) { S.ws.onclose = null; try { S.ws.close(); } catch (e) { /* ignore */ } }
    S.want = true;
    var proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
    var a = wantAudio() && audio.unlocked ? 1 : 0;
    var url = proto + location.host + '/ws/listen?lang=' + encodeURIComponent(S.lang) + '&audio=' + a +
      '&codec=' + encodeURIComponent(audio.pref()) + '&src=' + (S.srcOn ? 1 : 0) +
      (S.code ? '&code=' + encodeURIComponent(S.code) : '');
    var ws = S.ws = new WebSocket(url);
    ws.binaryType = 'arraybuffer';
    setStatus('Connecting…', 'warn');
    ws.onopen = function () { S.retry = 0; S.lastMsg = Date.now(); T.connects++; ping(); };
    ws.onmessage = function (ev) {
      S.lastMsg = Date.now();
      if (typeof ev.data !== 'string') { audio.frame(ev.data); return; }
      var m;
      try { m = JSON.parse(ev.data); } catch (e) { return; }
      handle(m);
    };
    ws.onclose = function () {
      if (S.ws !== ws) return;
      S.ws = null;
      if (!S.want) { setStatus('Stopped.'); return; }
      S.retry = Math.min(S.retry + 1, 5);
      var wait = [0, 500, 1000, 2000, 4000, 5000][S.retry];
      setStatus('Reconnecting…', 'warn');
      setTimeout(function () { if (S.want && !S.ws) connect(); }, wait);
    };
  }
  function handle(m) {
    switch (m.type) {
      case 'hello':
        T.hellos++; S.hello = m; S.live = !!m.live; T.codec = m.audio ? m.codec : null;
        S.lastFseq = m.seq ? m.seq.fseq : null; S.lastSeq = null;
        if (m.jitter_ms) { audio.base = m.jitter_ms / 1000; audio.jb = Math.max(audio.jb, audio.base); }
        // the tap may have unlocked audio (or loaded Opus) while this socket was still connecting
        if (wantAudio() && audio.unlocked && (!m.audio || (audio.opus && m.codec !== 'opus'))) {
          send({ type: 'set', audio: true, codec: audio.pref() });
        } else if (!wantAudio() && m.audio) {
          send({ type: 'set', audio: false });
        }
        showStatus();
        break;
      case 'history':
        (m.items || []).forEach(function (it) { caps.text(it); });
        if (m.partial) caps.text(m.partial);
        if (m.en) { (m.en.items || []).forEach(function (it) { caps.source(it); }); if (m.en.partial) caps.source(m.en.partial); }
        break;
      case 'text':
        if (m.lang === S.lang) {
          T.text++;
          if (m.final) {
            T.finals++;
            if (S.lastFseq !== null && m.fseq !== S.lastFseq + 1) T.fseqGaps++;
            S.lastFseq = m.fseq;
            T.lastText = m.text;
            if (m.t_src_end) {
              var l = Date.now() / 1000 + S.clockOffset - m.t_src_end;
              if (l > -2 && l < 60) { S.lag = S.lag === null ? l : S.lag * 0.7 + l * 0.3; S.lagT = Date.now(); }
            }
            if (S.voiceOn) voice.say(m.text);
          } else T.partials++;
          caps.text(m);
          showStatus();
        } else if (m.lang === 'en' && S.srcOn) {
          caps.source(m);
        }
        break;
      case 'audio':
        T.codec = m.on ? m.codec : null;
        S.lastSeq = null;                                 // the stream restarts at the next frame
        if (!m.on) audio.stop();
        break;
      case 'drop':
        T.drops += m.frames || 0;
        if (m.ranges && m.ranges.length) S.dropUntil = m.ranges[m.ranges.length - 1][1];
        audio.stop();
        break;
      case 'live':
        S.live = !!m.on; showStatus();
        break;
      case 'notice':
        if (m.code === 'session_end') hint('The session has ended.', 5000);
        else if (m.text) hint(m.text, 5000);
        break;
      case 'pong':
        onPong(m);
        break;
      case 'error':
        setStatus(m.message || 'Error', 'warn');
        if (m.code === 'bad_code') {
          S.want = false;
          var c = window.prompt('Listener code');
          if (c !== null) { S.code = c.trim(); store.set('code', S.code); connect(); }
        }
        break;
    }
  }
  function ping() { send({ type: 'ping', t: performance.now() }); }
  function onPong(m) {
    var rtt = performance.now() - m.t;
    if (!(rtt >= 0 && rtt < 5000) || !m.ts) return;
    var off = m.ts - (Date.now() / 1000 - rtt / 2000);
    if (S.pongs === 0 || rtt <= S.bestRtt * 1.5) {
      S.clockOffset = S.pongs === 0 ? off : S.clockOffset * 0.7 + off * 0.3;
      S.bestRtt = Math.min(S.bestRtt, rtt);
    }
    S.pongs++;
  }
  function showStatus() {
    if (!S.ws || S.ws.readyState !== 1) return;
    var parts = [], recent = Date.now() - S.lagT < 20000;
    parts.push(S.live ? 'Live' : (recent ? 'Live' : 'Waiting for the speaker'));
    if (recent && S.lag !== null) parts.push('text ≈' + Math.max(0, S.lag).toFixed(1) + ' s');
    if (recent && S.audioLag !== null && wantAudio() && T.codec) parts.push('voice ≈' + Math.max(0, S.audioLag).toFixed(1) + ' s');
    setStatus(parts.join(' · '), S.live || recent ? 'live' : 'ok');
  }
  setInterval(function () {
    if (S.ws && S.ws.readyState === 1) {
      ping();
      if (Date.now() - S.lastMsg > 25000) { try { S.ws.close(); } catch (e) { /* ignore */ } }   // stale: reconnect
      showStatus();
    }
  }, 10000);
  document.addEventListener('visibilitychange', function () {
    if (document.visibilityState !== 'visible') return;
    if (S.want && !S.ws) connect();
    if (audio.ctx && audio.ctx.state !== 'running' && wantAudio()) {
      audio.ctx.resume().then(function () {
        if (audio.ctx.state !== 'running') { $('startBtn').textContent = 'Tap to resume sound'; $('start').classList.remove('hidden'); }
      });
    }
    if (wake === null && audio.unlocked) keepAwake();
  });
  window.addEventListener('online', function () { if (S.want && !S.ws) connect(); });

  // ------------------------------------------------------------------ controls
  function updateButtons() {
    $('audioBtn').setAttribute('aria-pressed', String(wantAudio()));
    $('voiceBtn').setAttribute('aria-pressed', String(S.voiceOn));
    $('voiceBtn').disabled = !voice.ok;
    $('srcBtn').setAttribute('aria-pressed', String(S.srcOn));
    $('srcBtn').classList.toggle('hidden', S.lang === 'en');
    document.documentElement.style.setProperty('--cap', (1.6 * S.size).toFixed(2) + 'rem');
  }
  var hintTimer = null;
  function hint(text, ms) {
    var h = $('hint');
    h.textContent = text; h.classList.remove('hidden');
    clearTimeout(hintTimer);
    hintTimer = setTimeout(function () { h.classList.add('hidden'); }, ms || 4000);
  }
  $('audioBtn').onclick = function () {
    S.audioOn = !wantAudio();
    if (S.audioOn && S.voiceOn) { S.voiceOn = false; voice.stop(); store.set('voice', false); }
    store.set('audio', S.audioOn);
    updateButtons();
    if (S.audioOn) {
      audio.unlock().then(function (ok) {
        if (!ok) { hint('Sound is blocked by the browser. Tap again.'); return; }
        audio.loadOpus().then(function () { send({ type: 'set', audio: true, codec: audio.pref() }); });
      });
    } else {
      send({ type: 'set', audio: false });
      audio.stop();
    }
  };
  $('voiceBtn').onclick = function () {
    if (!S.voiceOn) {
      voice.refresh();
      if (!voice.v) { hint('This phone has no voice for ' + chan(S.lang).name + '. Use Audio to hear the device.', 5000); return; }
      S.voiceOn = true;
      voice.unlock();
      if (S.audioOn) { send({ type: 'set', audio: false }); audio.stop(); }   // one voice at a time; saves device CPU
    } else {
      S.voiceOn = false;
      voice.stop();
      if (S.audioOn) audio.unlock().then(function (ok) { if (ok) send({ type: 'set', audio: true, codec: audio.pref() }); });
    }
    store.set('voice', S.voiceOn);
    updateButtons();
  };
  $('srcBtn').onclick = function () {
    S.srcOn = !S.srcOn; store.set('src', S.srcOn); updateButtons();
    send({ type: 'set', src: S.srcOn });
  };
  $('smaller').onclick = function () { S.size = Math.max(0.6, S.size / 1.12); store.set('size', S.size); updateButtons(); };
  $('bigger').onclick = function () { S.size = Math.min(3.0, S.size * 1.12); store.set('size', S.size); updateButtons(); };
  $('langBtn').onclick = function () { showPicker(true); };
  $('startBtn').onclick = function () { $('startBtn').textContent = 'Tap to start'; unlockAll(); };

  // ------------------------------------------------------------------ start-up
  function init() {
    fetch('/api/info', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(function (info) {
      S.info = info; S.ch = info.channels;
      S.ch.forEach(function (c) { S.byId[c.id] = c; });
      if (info.jitter_ms) { audio.base = info.jitter_ms / 1000; audio.jb = audio.base; }
      updateButtons();
      if (S.audioOn && !S.voiceOn) audio.loadOpus();                 // ready before the first tap
      var lang = findLang(qs.get('lang')) || findLang(store.get('lang', null));
      if (lang) choose(lang, false); else showPicker(true);
    }, function () {
      setStatus('Cannot reach the device. Retrying…', 'warn');
      setTimeout(init, 2000);
    });
  }
  updateButtons();
  init();
})();
