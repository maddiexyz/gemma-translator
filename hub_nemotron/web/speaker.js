// Speaker: microphone -> AudioWorklet (16 kHz s16le, 20 ms packets) -> /ws/speak -> hub :9001.
// Closing the socket ends the session; the hub then translates and speaks the last words.
// A text-only monitor shows what listeners on one channel receive.
'use strict';

const $ = id => document.getElementById(id);
let ws = null, ctx = null, stream = null, node = null, live = false, mon = null, info = null;
let current = null;

function setStatus(text, cls) {
  $('status').textContent = text;
  $('dot').className = 'dot' + (cls ? ' ' + cls : '');
}

async function init() {
  try { info = await (await fetch('/api/info')).json(); } catch (e) { setStatus('Cannot reach the hub.', 'warn'); }
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    $('insecure').classList.remove('hidden');
    $('panel').classList.add('hidden');
    $('httpsLink').href = `https://${location.hostname}:${info?.https_port || 8443}/speak`;
  }
  $('code').value = localStorage.getItem('speakerCode') || '';
  for (const c of info?.channels || []) {
    const o = document.createElement('option');
    o.value = c.id; o.textContent = c.label;
    $('monitor').appendChild(o);
  }
  $('monitor').onchange = startMonitor;
  startMonitor();
  listMics();
}

async function listMics() {
  try {
    const devs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'audioinput');
    const keep = $('mic').value;
    $('mic').innerHTML = '<option value="">Default microphone</option>';
    for (const d of devs) {
      if (!d.deviceId || d.deviceId === 'default') continue;
      const o = document.createElement('option');
      o.value = d.deviceId; o.textContent = d.label || 'Microphone';
      $('mic').appendChild(o);
    }
    $('mic').value = keep;
  } catch (e) { /* not available before permission on some browsers */ }
}

async function start() {
  const code = $('code').value.trim();
  if (!code) { setStatus('Enter the speaker code (shown in the hub log).', 'warn'); return; }
  localStorage.setItem('speakerCode', code);
  $('startBtn').disabled = true;
  setStatus('Opening the microphone…', 'warn');
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: {
      deviceId: $('mic').value ? { exact: $('mic').value } : undefined,
      channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.audioWorklet.addModule('/static/mic-worklet.js');
    await ctx.resume();
  } catch (e) {
    setStatus('Microphone not available: ' + e.message, 'warn');
    cleanup();
    return;
  }
  listMics();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/speak?code=${encodeURIComponent(code)}`);
  ws.binaryType = 'arraybuffer';
  setStatus('Connecting to the hub…', 'warn');
  ws.onmessage = ev => {
    if (typeof ev.data !== 'string') return;
    const m = JSON.parse(ev.data);
    if (m.type === 'ready') goLive();
    else if (m.type === 'error') setStatus(m.message, 'warn');
  };
  ws.onclose = () => {
    const wasLive = live;
    cleanup();
    if (wasLive) setStatus('Disconnected from the hub. Press Start to go live again.', 'warn');
  };
}

function goLive() {
  const src = ctx.createMediaStreamSource(stream);
  node = new AudioWorkletNode(ctx, 'mic-to-16k');
  node.port.onmessage = e => {
    if (e.data.pcm && ws && ws.readyState === WebSocket.OPEN) ws.send(e.data.pcm);
    else if (e.data.level !== undefined) {
      $('level').style.width = Math.min(100, Math.round(e.data.level * 400)) + '%';
    }
  };
  const sink = ctx.createGain();           // keep the graph running without playing the mic back
  sink.gain.value = 0;
  src.connect(node).connect(sink).connect(ctx.destination);
  live = true;
  setStatus('LIVE: listeners are hearing you.', 'live');
  $('startBtn').classList.add('hidden');
  $('stopBtn').classList.remove('hidden');
}

function stop() {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send('stop');
  ws?.close();
  cleanup();
  setStatus('Stopped. The last sentence is still being translated.', '');
}

function cleanup() {
  live = false;
  try { node?.disconnect(); } catch (e) { /* ignore */ }
  stream?.getTracks().forEach(t => t.stop());
  ctx?.close();
  node = null; stream = null; ctx = null; ws = null;
  $('level').style.width = '0%';
  $('startBtn').disabled = false;
  $('startBtn').classList.remove('hidden');
  $('stopBtn').classList.add('hidden');
}

function startMonitor() {
  if (mon) { mon.onclose = null; mon.close(); }
  const ch = $('monitor').value;
  if (!ch) return;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const code = encodeURIComponent(localStorage.getItem('listenerCode') || '');
  mon = new WebSocket(`${proto}://${location.host}/ws/listen?ch=${encodeURIComponent(ch)}&code=${code}`);
  mon.binaryType = 'arraybuffer';
  mon.onmessage = ev => {
    if (typeof ev.data !== 'string') return;           // audio is not played on the speaker page
    const m = JSON.parse(ev.data);
    if (m.type === 'start') addCaption(m);
    else if (m.type === 'error') {
      const n = document.createElement('p');
      n.className = 'note';
      n.textContent = m.message;
      $('captions').replaceChildren(n);
    }
  };
  mon.onclose = () => setTimeout(startMonitor, 3000);
}

function addCaption(m) {
  const box = $('captions');
  if (box.querySelector('p.note')) box.innerHTML = '';
  const el = document.createElement('div');
  el.className = 'cap' + (m.skipped ? ' skipped' : '');
  const src = document.createElement('div');
  src.className = 'tr';
  src.textContent = m.src_text || '';
  const tr = document.createElement('div');
  tr.className = 'src';
  tr.textContent = '→ ' + (m.text || '');
  el.append(src, tr);
  box.prepend(el);
  while (box.childElementCount > 40) box.lastElementChild.remove();
  current = el;
}

$('startBtn').onclick = start;
$('stopBtn').onclick = stop;
window.addEventListener('beforeunload', () => { if (live) ws?.close(); });
init();
