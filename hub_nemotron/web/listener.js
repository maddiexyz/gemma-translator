// Listener: one WebSocket per chosen channel (/ws/listen?ch=..). Text messages carry
// segment start/end (with the translation and English source); binary messages are
// s16le mono PCM at the channel's sample rate (from "hello"). Audio is scheduled on
// a Web Audio timeline with a small jitter buffer.
'use strict';

const PREBUFFER_S = 0.35;   // delay before the first chunk plays (absorbs Wi-Fi jitter)
const MAX_AHEAD_S = 4.0;    // if more than this is queued, drop the backlog and catch up
const $ = id => document.getElementById(id);

let info = null, channel = null, ws = null, wantOn = false, retry = 0;
let ctx = null, gain = null, sampleRate = 22050, playAt = 0, wakeLock = null;
let current = null;  // caption element of the segment being spoken

function setStatus(text, cls) {
  $('status').textContent = text;
  $('dot').className = 'dot' + (cls ? ' ' + cls : '');
}

async function loadInfo() {
  try {
    info = await (await fetch('/api/info')).json();
  } catch (e) {
    setStatus('Cannot reach the hub.', 'warn');
    return;
  }
  $('spkDot').className = 'dot' + (info.speaker_live ? ' live' : '');
  $('spkStatus').textContent = info.speaker_live ? 'Speaker is live.' : 'Waiting for the speaker.';
  if ($('channels').childElementCount) return;
  $('codeRow').classList.toggle('hidden', !info.listener_code_required);
  $('code').value = localStorage.getItem('listenerCode') || '';
  const saved = localStorage.getItem('channel');
  for (const c of info.channels) {
    const b = document.createElement('button');
    b.textContent = c.label;
    b.dataset.ch = c.id;
    b.setAttribute('aria-pressed', 'false');
    b.onclick = () => pick(c.id);
    $('channels').appendChild(b);
  }
  pick(info.channels.some(c => c.id === saved) ? saved : info.channels[0]?.id);
}

function pick(ch) {
  channel = ch;
  localStorage.setItem('channel', ch);
  for (const b of $('channels').children) b.setAttribute('aria-pressed', String(b.dataset.ch === ch));
  $('startBtn').disabled = !ch;
  if (wantOn) { closeSocket(); connect(); }   // switch channel while listening
}

function ensureAudio() {
  if (!ctx) {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    gain = ctx.createGain();
    gain.gain.value = Number($('vol').value);
    gain.connect(ctx.destination);
  }
  return ctx.resume();
}

function playPcm(buf) {
  if ($('mute').checked || !ctx) return;
  const s16 = new Int16Array(buf);
  if (!s16.length) return;
  const f32 = new Float32Array(s16.length);
  for (let i = 0; i < s16.length; i++) f32[i] = s16[i] / 32768;
  const ab = ctx.createBuffer(1, f32.length, sampleRate);
  ab.copyToChannel(f32, 0);
  const now = ctx.currentTime;
  if (playAt < now) playAt = now + PREBUFFER_S;           // start, or recover from an underrun
  else if (playAt - now > MAX_AHEAD_S) playAt = now + PREBUFFER_S;  // drop a backlog
  const src = ctx.createBufferSource();
  src.buffer = ab;
  src.connect(gain);
  src.start(playAt);
  playAt += ab.duration;
}

function addCaption(m) {
  const box = $('captions');
  if (box.querySelector('p.note')) box.innerHTML = '';
  const el = document.createElement('div');
  el.className = 'cap' + (m.skipped ? ' skipped' : '');
  const tr = document.createElement('div');
  tr.className = 'tr';
  tr.textContent = m.text || '';
  const src = document.createElement('div');
  src.className = 'src' + ($('showSrc').checked ? '' : ' hidden');
  src.textContent = m.src_text || '';
  const meta = document.createElement('div');
  meta.className = 'meta';
  const late = m.t_src_end ? Date.now() / 1000 - m.t_src_end : null;
  meta.textContent = new Date().toLocaleTimeString() +
    (late !== null && late > -5 && late < 120 ? ` · about ${late.toFixed(1)} s after the speaker` : '');
  el.append(tr, src, meta);
  box.prepend(el);
  while (box.childElementCount > 60) box.lastElementChild.remove();
  current = el;
}

function connect() {
  if (!channel) return;
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const code = encodeURIComponent($('code').value.trim());
  ws = new WebSocket(`${proto}://${location.host}/ws/listen?ch=${encodeURIComponent(channel)}&code=${code}`);
  ws.binaryType = 'arraybuffer';
  setStatus('Connecting…', 'warn');
  ws.onopen = () => { retry = 0; setStatus(`Connected to ${labelOf(channel)}. Waiting for speech…`, 'ok'); };
  ws.onmessage = ev => {
    if (typeof ev.data !== 'string') { playPcm(ev.data); return; }
    const m = JSON.parse(ev.data);
    if (m.type === 'hello') { sampleRate = m.sample_rate || 22050; }
    else if (m.type === 'start') { addCaption(m); setStatus(`Listening to ${labelOf(channel)}.`, 'live'); }
    else if (m.type === 'end') { if (current) current.dataset.done = '1'; }
    else if (m.type === 'error') { setStatus(m.message, 'warn'); if (/code/i.test(m.message)) wantOn = false; }
  };
  ws.onclose = () => {
    if (!wantOn) { setStatus('Stopped.'); return; }
    retry = Math.min(retry + 1, 6);
    const wait = Math.min(1000 * 2 ** (retry - 1), 15000);
    setStatus(`Connection lost. Reconnecting in ${Math.round(wait / 1000)} s…`, 'warn');
    setTimeout(() => { if (wantOn) connect(); }, wait);
  };
}

function closeSocket() {
  if (ws) { ws.onclose = null; ws.close(); ws = null; }
  playAt = 0;
}

function labelOf(ch) { return info?.channels.find(c => c.id === ch)?.label || ch; }

$('startBtn').onclick = async () => {
  localStorage.setItem('listenerCode', $('code').value.trim());
  await ensureAudio();                 // must happen in a tap/click (iOS, Chrome autoplay rules)
  wantOn = true;
  $('startBtn').classList.add('hidden');
  $('stopBtn').classList.remove('hidden');
  try { wakeLock = await navigator.wakeLock?.request('screen'); } catch (e) { /* optional */ }
  connect();
};
$('stopBtn').onclick = () => {
  wantOn = false;
  closeSocket();
  setStatus('Stopped.');
  $('stopBtn').classList.add('hidden');
  $('startBtn').classList.remove('hidden');
  wakeLock?.release?.();
};
$('vol').oninput = () => { if (gain) gain.gain.value = Number($('vol').value); };
$('showSrc').onchange = () => {
  for (const e of document.querySelectorAll('.cap .src')) e.classList.toggle('hidden', !$('showSrc').checked);
};
document.addEventListener('visibilitychange', async () => {
  if (document.visibilityState === 'visible' && wantOn) {
    try { await ctx?.resume(); wakeLock = await navigator.wakeLock?.request('screen'); } catch (e) { /* ignore */ }
  }
});

loadInfo();
setInterval(loadInfo, 5000);
