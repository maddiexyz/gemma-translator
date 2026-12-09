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
import {
  transcribeAudio,
  translateText,
  splitTextIntoSpeechChunks,
  parseVocabulary,
} from "./utils/api"
import { playBlip } from "./utils/audio-blip"
import { RealtimeClient } from "./utils/realtimeClient"

// Core orchestrator for the English → N-language kiosk translator.
//
// Input is always English: it is the only language with a streaming Moonshine
// STT model (the backend enforces this via STT_INPUT_LANGS). The user picks
// one target language.
//
// Realtime flow (config.realtime, default): while the talk key is held, mic
// audio streams over a WebSocket (utils/realtimeClient.js →
// backend/realtime.py); each line is transcribed, translated and spoken as
// soon as the speaker pauses, while they keep talking.
// Batch flow (realtime off, or WebSocket down): record → POST /api/stt →
// LLM translation via /proxy (strict-JSON prompt) → /api/tts playback.

const SOURCE_LANGUAGE = { code: "en", name: "English", short: "EN" }

// Translation targets; code doubles as the backend TTS language.
const TARGET_LANGUAGES = [
  { code: "ar", name: "Arabic", short: "AR", dir: "rtl" },
  { code: "es", name: "Spanish", short: "ES" },
  { code: "ja", name: "Japanese", short: "JA" },
  { code: "zh", name: "Chinese", short: "ZH" },
  { code: "ko", name: "Korean", short: "KO" },
]

function initialTargetIndex() {
  const saved = localStorage.getItem("targetLang")
  const i = TARGET_LANGUAGES.findIndex((l) => l.code === saved)
  return i >= 0 ? i : 1 // Spanish
}

// Hold any of these to talk (Z / X are the kiosk's physical buttons).
const TALK_KEYS = new Set(["z", "x", " "])

function TranslatorApp({ config }) {
  const [targetIndex, setTargetIndex] = useState(initialTargetIndex)
  const target = TARGET_LANGUAGES[targetIndex]

  // Displayed result
  const [hasData, setHasData] = useState(false)
  const [sourceText, setSourceText] = useState("")
  const [sourcePartial, setSourcePartial] = useState("")
  const [targetText, setTargetText] = useState("")
  const [phase, setPhase] = useState("idle") // idle | listening | working | error
  const [lastLatency, setLastLatency] = useState(null) // seconds, pause → voice/text
  const [metaText, setMetaText] = useState("")

  // Playback: the current audio element and (realtime) queued WAV clips
  const onlineAudioPlayerRef = useRef(null)
  const ttsQueueRef = useRef([])

  // Realtime (WebSocket)
  const rtRef = useRef(null)
  const [rtConnected, setRtConnected] = useState(false)
  const rtSessionRef = useRef(null) // { id, tts, lines, lineOrder, partial, segs, segOrder }
  const recordingModeRef = useRef(null) // "rt" | "batch" for the active recording
  const holdKeyRef = useRef(null) // key currently held for push-to-talk

  const { isRecording, startRecording, stopRecording, analyser, micError } =
    useAudioRecorder()

  useEffect(() => {
    localStorage.setItem("targetLang", target.code)
  }, [target.code])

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
    if (onlineAudioPlayerRef.current) {
      onlineAudioPlayerRef.current.pause()
      onlineAudioPlayerRef.current = null
    }
  }, [])

  // Batch mode: speak text via /api/tts in ~180-char chunks, chained.
  const playTTS = useCallback(
    (text, lang) => {
      if (!text) return
      stopSpeaking()
      const chunks = splitTextIntoSpeechChunks(text)
      let chunkIndex = 0
      const playNextChunk = () => {
        if (chunkIndex >= chunks.length) {
          stopSpeaking()
          return
        }
        const player = new Audio(
          `/api/tts?text=${encodeURIComponent(chunks[chunkIndex])}&lang=${encodeURIComponent(lang)}`,
        )
        onlineAudioPlayerRef.current = player
        player.onended = () => {
          chunkIndex++
          playNextChunk()
        }
        player.onerror = () => {
          stopSpeaking()
          setMetaText("TTS playback failed. Backend server may be offline.")
        }
        player.play().catch((e) => {
          console.error("Audio play error:", e)
          stopSpeaking()
        })
      }
      playNextChunk()
    },
    [stopSpeaking],
  )

  // Realtime: play queued sentence clips back to back, in arrival order.
  const playNextQueued = useCallback(() => {
    if (onlineAudioPlayerRef.current) return // already playing; onended continues
    const b64 = ttsQueueRef.current.shift()
    if (!b64) return
    const player = new Audio(`data:audio/wav;base64,${b64}`)
    onlineAudioPlayerRef.current = player
    const next = () => {
      if (onlineAudioPlayerRef.current === player) onlineAudioPlayerRef.current = null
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
  const renderRealtime = useCallback(() => {
    const s = rtSessionRef.current
    if (!s) return
    setSourceText(s.lineOrder.map((id) => s.lines[id]).join(" "))
    setSourcePartial(s.partial?.text || "")
    setTargetText(s.segOrder.map((id) => s.segs[id]).join(" ").trim())
  }, [])

  // One persistent socket while realtime mode is on.
  useEffect(() => {
    if (!config.realtime) return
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
        case "mt_delta":
          if (!(msg.seg in s.segs)) {
            s.segOrder.push(msg.seg)
            s.segs[msg.seg] = ""
          }
          s.segs[msg.seg] += msg.text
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
          if (recordingModeRef.current !== "rt") setPhase("idle")
          return
        default:
          return
      }
      renderRealtime()
    })
    return () => {
      offStatus()
      offMsg()
      client.close()
      rtRef.current = null
      setRtConnected(false)
    }
  }, [config.realtime, playNextQueued, renderRealtime])

  // Preload English STT + the target's TTS voice (and warm the LLM) so the
  // first utterance doesn't wait on a model load. Re-sent on target change.
  useEffect(() => {
    if (!config.realtime || !rtConnected || !rtRef.current) return
    rtRef.current.prepare(SOURCE_LANGUAGE.code, target.code, !!config.enableTts, config.modelName)
  }, [config.realtime, config.enableTts, config.modelName, rtConnected, target.code])

  const resetDisplay = useCallback(() => {
    setHasData(true)
    setSourceText("")
    setSourcePartial("")
    setTargetText("")
    setMetaText("")
  }, [])

  // ---- Batch pipeline -------------------------------------------------------
  const processTranslation = useCallback(
    async (base64Data) => {
      setPhase("working")
      const dst = target
      try {
        const transcribedText = await transcribeAudio(
          base64Data,
          SOURCE_LANGUAGE.code,
          parseVocabulary(config.vocabulary),
        )
        setSourceText(transcribedText || "(No speech detected)")
        if (!transcribedText.trim()) {
          setPhase("idle")
          return
        }
        const result = await translateText(transcribedText, {
          ...config,
          systemPrompt: `You are a high-performance translator. Your task is to translate text from English into ${dst.name}.\nYou MUST format your response as a valid JSON object matching this structure:\n{\n  "translation": "High-quality, natural translation into ${dst.name}"\n}\nDo NOT return anything else except this JSON object. No Markdown block wraps (no \`\`\`json), no introductory text, no conversational text. Start directly with "{" and end directly with "}".`,
        })
        setTargetText(result.translation)
        setLastLatency(parseFloat(result.duration))
        setMetaText(`Duration: ${result.duration}s | Tokens: ${result.tokens}`)
        if (config.enableTts) playTTS(result.translation, dst.code)
        setPhase("idle")
      } catch (err) {
        console.error(err)
        setTargetText(`Error: ${err.message}`)
        setPhase("error")
      }
    },
    [config, target, playTTS],
  )

  // ---- Recording ------------------------------------------------------------
  const stopActiveRecording = useCallback(async () => {
    const mode = recordingModeRef.current
    if (!mode) return
    recordingModeRef.current = null
    const audioData = await stopRecording()
    if (mode === "rt") {
      // The server flushes the last line, then translates/speaks what's queued.
      setPhase("working")
      if (rtSessionRef.current) rtRef.current?.stop(rtSessionRef.current.id)
    } else if (audioData) {
      processTranslation(audioData.base64Data)
    } else {
      setPhase("idle")
    }
  }, [stopRecording, processTranslation])

  const startActiveRecording = useCallback(async () => {
    if (recordingModeRef.current) return
    stopSpeaking()
    playBlip("ping")
    resetDisplay()
    setPhase("listening")

    const rt = rtRef.current
    let ok
    if (config.realtime && rt?.isOpen) {
      recordingModeRef.current = "rt"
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
        src: SOURCE_LANGUAGE.code,
        dst: target.code,
        srcName: SOURCE_LANGUAGE.name,
        dstName: target.name,
        tts: !!config.enableTts,
        model: config.modelName,
        dictionary: parseVocabulary(config.vocabulary),
      })
      ok = await startRecording({ onChunk: (chunk) => rt.sendAudio(chunk) })
      if (!ok) rt.stop(id)
    } else {
      recordingModeRef.current = "batch"
      ok = await startRecording()
    }

    if (!ok) {
      recordingModeRef.current = null
      setPhase("error")
      return
    }
    // Key already released while the mic was opening: stop right away.
    if (!holdKeyRef.current) stopActiveRecording()
  }, [config, target, stopSpeaking, resetDisplay, startRecording, stopActiveRecording])

  const rotateTarget = useCallback(
    (direction) => {
      if (recordingModeRef.current) return
      playBlip("language")
      const N = TARGET_LANGUAGES.length
      setTargetIndex((i) => (i + direction + N) % N)
    },
    [],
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
  const live = config.realtime && rtConnected
  const status = (() => {
    if (phase === "listening") return "● LISTENING"
    if (phase === "working") return "TRANSLATING…"
    if (phase === "error") return "ERROR"
    const mode = live ? "LIVE" : "BATCH"
    return lastLatency != null ? `${mode} · ${lastLatency.toFixed(1)}s` : mode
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
        targetDir={target.dir || "ltr"}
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
