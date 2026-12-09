/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// WebSocket client for realtime translation (backend/realtime.py, port 3001).
// See the protocol description at the top of backend/realtime.py.
//
// The socket is opened once and kept alive (auto-reconnect with backoff).
// Messages sent while it is (re)connecting are queued and flushed on open,
// so mic audio captured in the first few ms of an utterance isn't lost.

export const REALTIME_PORT = 3001

// The backend (e.g. the headless Docker container) may run on another host:
// set VITE_REALTIME_URL=ws://<host>:3001 when starting/building the frontend.
// Default: same host as the page, port 3001.
export function realtimeUrl() {
  if (import.meta.env.VITE_REALTIME_URL) return import.meta.env.VITE_REALTIME_URL
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:"
  return `${proto}//${window.location.hostname}:${REALTIME_PORT}/`
}

export class RealtimeClient {
  constructor(url = realtimeUrl()) {
    this.url = url
    this.ws = null
    this.pending = []
    this.listeners = new Set()
    this.statusListeners = new Set()
    this.closed = false
    this.retryMs = 500
    this.lastPrepare = null
    this.connect()
  }

  get isOpen() {
    return this.ws?.readyState === WebSocket.OPEN
  }

  connect() {
    if (this.closed) return
    const ws = new WebSocket(this.url)
    ws.binaryType = "arraybuffer"
    this.ws = ws

    ws.onopen = () => {
      this.retryMs = 500
      // Re-send the last prepare after a reconnect (server restarted, etc).
      if (this.lastPrepare) ws.send(JSON.stringify(this.lastPrepare))
      for (const msg of this.pending) ws.send(msg)
      this.pending = []
      this.emitStatus(true)
    }
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return
      let msg
      try {
        msg = JSON.parse(e.data)
      } catch {
        return
      }
      for (const fn of this.listeners) fn(msg)
    }
    ws.onclose = () => {
      this.emitStatus(false)
      if (this.closed) return
      setTimeout(() => this.connect(), this.retryMs)
      this.retryMs = Math.min(this.retryMs * 2, 5000)
    }
    ws.onerror = () => {
      // onclose follows and handles the reconnect
    }
  }

  emitStatus(open) {
    for (const fn of this.statusListeners) fn(open)
  }

  onMessage(fn) {
    this.listeners.add(fn)
    return () => this.listeners.delete(fn)
  }

  onStatus(fn) {
    this.statusListeners.add(fn)
    fn(this.isOpen)
    return () => this.statusListeners.delete(fn)
  }

  send(data) {
    if (this.isOpen) {
      this.ws.send(data)
    } else {
      // Cap the queue (~10 s of audio) so a dead server can't grow memory.
      if (this.pending.length > 400) this.pending.shift()
      this.pending.push(data)
    }
  }

  sendJSON(obj) {
    this.send(JSON.stringify(obj))
  }

  // Preload STT for src and the TTS voice for dst, and warm the translation
  // engine (mt: "gemma" | "mozilla").
  prepare(src, dst, tts, model, mt) {
    this.lastPrepare = { type: "prepare", src, dst, tts, model, mt }
    if (this.isOpen) this.ws.send(JSON.stringify(this.lastPrepare))
  }

  // dictionary: optional list of expected terms for the backend's STT engine.
  start({ session, src, dst, srcName, dstName, tts, model, mt, dictionary }) {
    this.sendJSON({ type: "start", session, src, dst, srcName, dstName, tts, model, mt, dictionary })
  }

  // Float32Array of 16 kHz mono samples.
  sendAudio(samples) {
    // Copy into a standalone buffer: `samples` may be a view on a larger one.
    this.send(samples.slice().buffer)
  }

  stop(session) {
    this.sendJSON({ type: "stop", session })
  }

  close() {
    this.closed = true
    this.ws?.close()
  }
}
