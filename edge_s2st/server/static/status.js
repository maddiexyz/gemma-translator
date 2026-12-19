// Status page: polls /status.json once a second and renders it.
'use strict';
(function () {
  var $ = function (id) { return document.getElementById(id); };
  function el(tag, text, cls) { var e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; }
  function pct(s) { return s && s.n ? s.p50 + ' / ' + s.p90 : '–'; }
  function kv(box, pairs) {
    box.textContent = '';
    pairs.forEach(function (p) { var d = el('div'); d.appendChild(el('span', p[0])); d.appendChild(document.createTextNode(p[1])); if (p[2]) d.className = p[2]; box.appendChild(d); });
  }
  function bytes(n) { return n > 1e6 ? (n / 1e6).toFixed(1) + ' MB' : n > 1e3 ? (n / 1e3).toFixed(1) + ' kB' : n + ' B'; }
  function row(tr, cells, nums) {
    cells.forEach(function (c, i) { var td = el(tr.parentNode && tr.parentNode.tagName === 'THEAD' ? 'th' : 'td'); if (c instanceof Node) td.appendChild(c); else td.textContent = c; if (nums && nums[i]) td.className = 'num'; tr.appendChild(td); });
  }
  function render(s) {
    var sv = s.server;
    kv($('server'), [
      ['Name', sv.name], ['Uptime', Math.round(sv.uptime_s) + ' s'], ['Listeners', String(sv.clients)],
      ['Congested now', String(sv.congested), sv.congested ? 'warn' : ''], ['Connections so far', String(sv.connects)],
      ['Audio demand', s.audio_demand.length ? s.audio_demand.join(', ') : 'none'],
      ['Codecs', sv.codecs.join(', ') + (sv.opus ? ' (' + sv.opus + ')' : '')], ['Send mode', sv.send_mode],
      ['Frame', sv.frame_ms + ' ms'], ['Speaker live', sv.live ? 'yes' : 'no', sv.live ? 'ok' : ''],
      ['Dropped audio frames', String(sv.dropped_audio_frames), sv.dropped_audio_frames ? 'warn' : ''],
      ['Coalesced partials', String(sv.coalesced_partials)],
      ['Closes', Object.keys(sv.closes).map(function (k) { return k + ' ' + sv.closes[k]; }).join(', ') || 'none'],
      ['Thread hand-off ms p50/p90', pct(sv.handoff_ms)], ['Fan-out ms p50/p90', pct(sv.fanout_ms)]
    ]);
    var t = $('channels'); t.textContent = '';
    var th = el('thead'), hr = el('tr'); th.appendChild(hr); t.appendChild(th);
    row(hr, ['Channel', '', 'Listeners', 'Audio (opus/ulaw/pcm)', 'EN too', 'Finals', 'Partials', 'Audio s', 'Sent',
             'Text latency ms', 'First audio ms', 'Encode ms'], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    var tb = el('tbody'); t.appendChild(tb);
    s.channels.forEach(function (c) {
      var tr = el('tr'); tb.appendChild(tr);
      var nat = el('span', c.native); nat.lang = { npi_Deva: 'ne', dzo_Tibt: 'dz', urd_Arab: 'ur', mya_Mymr: 'my', sin_Sinh: 'si' }[c.id] || 'en';
      row(tr, [c.id, nat, String(c.listeners), (c.audio.opus || 0) + ' / ' + (c.audio.ulaw || 0) + ' / ' + (c.audio.pcm || 0),
               String(c.src_listeners), String(c.finals), String(c.partials), String(c.audio_s), bytes(c.bytes_out),
               pct(c.latency_final_ms), pct(c.latency_audio_first_ms), pct(c.encode_ms)], [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    });
    var st = $('stages'); st.textContent = '';
    var p = s.pipeline;
    if (p && p.stages && typeof p.stages === 'object') {
      var names = Object.keys(p.stages), cols = [];
      names.forEach(function (n) { Object.keys(p.stages[n] || {}).forEach(function (k) { if (cols.indexOf(k) < 0) cols.push(k); }); });
      var h2 = el('thead'), r2 = el('tr'); h2.appendChild(r2); st.appendChild(h2);
      row(r2, ['Stage'].concat(cols), [0].concat(cols.map(function () { return 1; })));
      var b2 = el('tbody'); st.appendChild(b2);
      names.forEach(function (n) {
        var r = el('tr'); b2.appendChild(r);
        row(r, [n].concat(cols.map(function (k) { var v = p.stages[n][k]; return v === undefined ? '' : (typeof v === 'object' ? JSON.stringify(v) : String(v)); })),
            [0].concat(cols.map(function () { return 1; })));
      });
      $('stagesNote').textContent = 'Reported by the pipeline ' + (s.pipeline_age_s !== null ? s.pipeline_age_s + ' s ago' : '') + (p.source ? ' · source: ' + p.source : '');
    } else {
      $('stagesNote').textContent = 'The pipeline has not reported stage statistics (set_stats).';
    }
    var sy = s.system || {};
    kv($('system'), [
      ['Temperature', sy.temp_c !== undefined ? sy.temp_c + ' °C' : 'n/a', sy.temp_c > 80 ? 'bad' : (sy.temp_c > 70 ? 'warn' : '')],
      ['Load average', sy.loadavg ? sy.loadavg.join(' ') : 'n/a'],
      ['CPU % per core', sy.cpu_percent ? sy.cpu_percent.join(' ') : 'n/a'],
      ['Process RSS', sy.rss_mb !== undefined ? sy.rss_mb + ' MB' : 'n/a'],
      ['Memory available', sy.mem_available_mb !== undefined ? sy.mem_available_mb + ' MB' : 'n/a']
    ]);
    $('raw').textContent = p ? JSON.stringify(p, null, 1) : '–';
    $('updated').textContent = '· ' + new Date().toLocaleTimeString();
  }
  function poll() {
    fetch('/status.json', { cache: 'no-store' }).then(function (r) { return r.json(); }).then(render, function () {
      $('updated').textContent = '· device not reachable';
    }).then(function () { setTimeout(poll, 1000); });
  }
  poll();
})();
