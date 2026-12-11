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

import React, { useState, useEffect, useRef, useCallback } from "react"
import LanguageLane from "./components/LanguageLane"
import ResponseDrawer, { ArrowIcon } from "./components/ResponseDrawer"
import Visualizer from "./components/Visualizer"
import { useAudioRecorder } from "./hooks/useAudioRecorder"
import { playBlip } from "./utils/audio-blip"
import { RealtimeClient } from "./utils/realtimeClient"

// Core orchestrator for the English → German / Spanish / French translator.
//
// While the talk key is held, mic audio streams over a WebSocket
// (utils/realtimeClient.js → backend/realtime.py). The backend cuts it at
// pauses, transcribes each piece with Whisper small.en (biased toward the
// Settings vocabulary), translates it with Mozilla's Firefox Translations
// models and sends back text plus one Piper speech clip per sentence, while
// the speaker keeps talking.

const SOURCE_LANGUAGE = { code: "en", name: "English", short: "EN" }

const TARGET_LANGUAGES = [
  { code: "de", name: "German", short: "DE" },
  { code: "es", name: "Spanish", short: "ES" },
  { code: "fr", name: "French", short: "FR" },
]
const DEFAULT_TARGET = "es"

// Hold any of these to talk (Z / X are the kiosk's physical buttons).
const TALK_KEYS = new Set(["z", "x", " "])

// Settings "Vocabulary" text (one term per line) -> list of terms.
function parseVocabulary(text) {
  return (text || "")
    .split(/[\n,]/)
    .map((t) => t.trim())
    .filter(Boolean)
}

function TranslatorApp({ config }) {
  const [targetCode, setTargetCode] = useState(
    () => localStorage.getItem("targetLang") || DEFAULT_TARGET,
  )
  const targetIndex = Math.max(
    0,
    TARGET_LANGUAGES.findIndex((l) => l.code === targetCode),
  )
  const target = TARGET_LANGUAGES[targetIndex]

  // Displayed result
  const [hasData, setHasData] = useState(false)
  const [sourceText, setSourceText] = useState("")
  const [sourcePartial, setSourcePartial] = useState("")
  const [targetText, setTargetText] = useState("")
  const [phase, setPhase] = useState("idle") // idle | listening | working | error
  const [lastLatency, setLastLatency] = useState(null) // seconds, pause → voice/text
  const [metaText, setMetaText] = useState("")

  // Playback: the current audio element and queued WAV clips
  const playerRef = useRef(null)
  const ttsQueueRef = useRef([])

  // Realtime (WebSocket)
  const rtRef = useRef(null)
  const [rtConnected, setRtConnected] = useState(false)
  const rtSessionRef = useRef(null) // { id, tts, lines, lineOrder, partial, segs, segOrder }
  const recordingRef = useRef(false) // a recording is active
  const holdKeyRef = useRef(null) // key currently held for push-to-talk

  const { isRecording, startRecording, stopRecording, analyser, micError } =
    useAudioRecorder()

  useEffect(() => {
    if (micError) {
      setHasData(true)
      setPhase("error")
      setSourceText("Microphone access failed")
      setSourcePartial("")
      setTargetText(`${micError} (HTTPS is required when accessing from remote devices)`)
    }
  }, [micError])

  // ---- Playback ---------------------------------------------------------
  const stopSpeaking = useCallback(() => {
    ttsQueueRef.current = []
    if (playerRef.current) {
      playerRef.current.pause()
      playerRef.current = null
    }
  }, [])

  // Play queued sentence clips back to back, in arrival order.
  const playNextQueued = useCallback(() => {
    if (playerRef.current) return // already playing; onended continues
    const b64 = ttsQueueRef.current.shift()
    if (!b64) return
    const player = new Audio(`data:audio/wav;base64,${b64}`)
    playerRef.current = player
    const next = () => {
      if (playerRef.current === player) playerRef.current = null
      playNextQueued()
    }
    player.onended = next
    player.onerror = next
    player.play().catch((e) => {
      console.error("Audio play error:", e)
      next()
    })
  }, [])

  // ---- Realtime (WebSocket) -----------------------------------------------
  const renderSession = useCallback(() => {
    const s = rtSessionRef.current
    if (!s) return
    setSourceText(s.lineOrder.map((id) => s.lines[id]).join(" "))
    setSourcePartial(s.partial?.text || "")
    setTargetText(s.segOrder.map((id) => s.segs[id]).join(" ").trim())
  }, [])

  // One persistent socket (auto-reconnects).
  useEffect(() => {
    const client = new RealtimeClient()
    rtRef.current = client
    const offStatus = client.onStatus(setRtConnected)
    const offMsg = client.onMessage((msg) => {
      const s = rtSessionRef.current
      if (!s || msg.session !== s.id) return // stale session, or prepared/pong
      switch (msg.type) {
        case "partial":
          if (!(msg.line in s.lines)) s.partial = { line: msg.line, text: msg.text }
          break
        case "final":
          if (!(msg.line in s.lines)) s.lineOrder.push(msg.line)
          s.lines[msg.line] = msg.text
          if (s.partial?.line === msg.line) s.partial = null
          break
        case "translation":
          if (!(msg.seg in s.segs)) s.segOrder.push(msg.seg)
          s.segs[msg.seg] = msg.text
          if (!s.tts) setLastLatency(msg.mtMs / 1000)
          break
        case "tts":
          if (s.tts) {
            ttsQueueRef.current.push(msg.audio)
            playNextQueued()
            setLastLatency(msg.ttsMs / 1000)
          }
          break
        case "error":
          console.error("[realtime]", msg.message)
          setMetaText(`Error: ${msg.message}`)
          setPhase("error")
          return
        case "done":
          if (!recordingRef.current) setPhase("idle")
          return
        default:
          return
      }
      renderSession()
    })
    return () => {
      offStatus()
      offMsg()
      client.close()
      rtRef.current = null
      setRtConnected(false)
    }
  }, [playNextQueued, renderSession])

  // Preload Whisper, the translation model and the target's voice so the
  // first utterance doesn't wait on a model load. Re-sent on target change.
  useEffect(() => {
    if (!rtConnected || !rtRef.current) return
    rtRef.current.prepare(target.code, !!config.enableTts)
  }, [config.enableTts, rtConnected, target.code])

  // ---- Recording ------------------------------------------------------------
  const stopActiveRecording = useCallback(async () => {
    if (!recordingRef.current) return
    recordingRef.current = false
    await stopRecording()
    // The server flushes the last line, then translates/speaks what's queued.
    setPhase("working")
    if (rtSessionRef.current) rtRef.current?.stop(rtSessionRef.current.id)
  }, [stopRecording])

  const startActiveRecording = useCallback(async () => {
    if (recordingRef.current) return
    stopSpeaking()
    setHasData(true)
    setSourceText("")
    setSourcePartial("")
    setTargetText("")
    setMetaText("")

    const rt = rtRef.current
    if (!rt?.isOpen) {
      setPhase("error")
      setMetaText("Backend offline: start the backend container (port 3001).")
      return
    }
    playBlip("ping")
    setPhase("listening")
    recordingRef.current = true
    const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`
    rtSessionRef.current = {
      id,
      tts: !!config.enableTts,
      lines: {},
      lineOrder: [],
      partial: null,
      segs: {},
      segOrder: [],
    }
    rt.start({
      session: id,
      dst: target.code,
      tts: !!config.enableTts,
      dictionary: parseVocabulary(config.vocabulary),
    })
    const ok = await startRecording({ onChunk: (chunk) => rt.sendAudio(chunk) })
    if (!ok) {
      rt.stop(id)
      recordingRef.current = false
      setPhase("error")
      return
    }
    // Key already released while the mic was opening: stop right away.
    if (!holdKeyRef.current) stopActiveRecording()
  }, [config, target, stopSpeaking, startRecording, stopActiveRecording])

  const rotateTarget = useCallback(
    (direction) => {
      if (recordingRef.current) return
      playBlip("language")
      const N = TARGET_LANGUAGES.length
      const code = TARGET_LANGUAGES[(targetIndex + direction + N) % N].code
      setTargetCode(code)
      localStorage.setItem("targetLang", code)
    },
    [targetIndex],
  )

  // ---- Keyboard: hold Z / X / Space to talk; ← → (or − +) pick the target ----
  useEffect(() => {
    const isField = (e) => ["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)

    const handleKeyDown = (e) => {
      if (isField(e)) return
      const key = e.key.toLowerCase()
      if (TALK_KEYS.has(key)) {
        e.preventDefault()
        if (e.repeat || holdKeyRef.current) return
        holdKeyRef.current = key
        startActiveRecording()
      } else if (e.key === "ArrowLeft" || key === "-" || key === "_") {
        e.preventDefault()
        rotateTarget(-1)
      } else if (e.key === "ArrowRight" || key === "+" || key === "=") {
        e.preventDefault()
        rotateTarget(1)
      }
    }

    const handleKeyUp = (e) => {
      if (isField(e)) return
      const key = e.key.toLowerCase()
      if (key !== holdKeyRef.current) return
      holdKeyRef.current = null
      stopActiveRecording()
    }

    window.addEventListener("keydown", handleKeyDown)
    window.addEventListener("keyup", handleKeyUp)
    return () => {
      window.removeEventListener("keydown", handleKeyDown)
      window.removeEventListener("keyup", handleKeyUp)
    }
  }, [startActiveRecording, stopActiveRecording, rotateTarget])

  // ---- Render ---------------------------------------------------------------
  const status = (() => {
    if (phase === "listening") return "● LISTENING"
    if (phase === "working") return "TRANSLATING…"
    if (phase === "error") return "ERROR"
    if (!rtConnected) return "OFFLINE"
    return lastLatency != null ? `LIVE · ${lastLatency.toFixed(1)}s` : "LIVE"
  })()

  return (
    <div className="translator-envelope">
      <ResponseDrawer
        routeFrom={SOURCE_LANGUAGE.short}
        routeTo={target.short}
        status={status}
        hasData={hasData}
        placeholderText="Hold Z and speak English"
        sourceLabel={SOURCE_LANGUAGE.name}
        sourceText={sourceText || (phase === "listening" && !sourcePartial ? "— listening —" : "")}
        sourcePartial={sourcePartial}
        targetLabel={target.name}
        targetText={targetText || (phase === "working" || sourceText ? "…" : "")}
        metaText={metaText}
      />

      <main className="translator-workspace">
        <div className="languages-container">
          <LanguageLane
            laneId={1}
            laneLabel="FROM"
            keyHint="HOLD Z"
            languages={[SOURCE_LANGUAGE]}
            currentIndex={0}
            isRecording={isRecording}
            isActivePerson={false}
            onRotate={() => {}}
          />
          <div className="lane-arrow" aria-hidden="true">
            <ArrowIcon size={18} />
          </div>
          <LanguageLane
            laneId={2}
            laneLabel="TO"
            keyHint="← →"
            languages={TARGET_LANGUAGES}
            currentIndex={targetIndex}
            isRecording={false}
            isActivePerson={false}
            onRotate={rotateTarget}
          />
        </div>

        <Visualizer
          activePerson={1}
          isRecording={isRecording}
          analyser={analyser}
          barsCount={parseInt(config.visualizerBars, 10)}
        />
      </main>
    </div>
  )
}

export default TranslatorApp
