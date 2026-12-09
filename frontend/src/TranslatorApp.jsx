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
import ResponseDrawer from "./components/ResponseDrawer"
import Visualizer from "./components/Visualizer"
import { useAudioRecorder } from "./hooks/useAudioRecorder"
import {
  transcribeAudio,
  translateText,
  splitTextIntoSpeechChunks,
} from "./utils/api"
import { playBlip } from "./utils/audio-blip"
import { RealtimeClient } from "./utils/realtimeClient"

// Core orchestrator for the two-person kiosk translator.
// Batch flow: hold a key → record mic (useAudioRecorder) → POST /api/stt
// (Moonshine) → LLM translation via /proxy (Gemma, strict-JSON prompt) →
// /api/tts playback.
// Realtime flow (config.realtime): while the key is held, mic audio streams
// over a WebSocket (utils/realtimeClient.js → backend/realtime.py); each line
// is transcribed, translated and spoken as soon as the speaker pauses, so
// translation starts while they are still talking. Falls back to the batch
// flow if the WebSocket is not connected.

// Languages offered on each lane's revolver; ttsLang selects the backend voice.
const AVAILABLE_LANGUAGES = [
  { code: "ar", name: "Arabic", voice: "tts", ttsLang: "ar" },
  { code: "en", name: "English", voice: "tts", ttsLang: "en" },
  { code: "es", name: "Spanish", voice: "tts", ttsLang: "es" },
  { code: "ja", name: "Japanese", voice: "tts", ttsLang: "ja" },
  { code: "zh", name: "Chinese", voice: "tts", ttsLang: "zh" },
  { code: "ko", name: "Korean", voice: "tts", ttsLang: "ko" },
]

function TranslatorApp({ config }) {
  // UI State
  const [isDrawerOpen, setIsDrawerOpen] = useState(false)
  const [activePerson, setActivePerson] = useState(1)

  // Translation State
  const [transcriptionData, setTranscriptionData] = useState({
    source: "",
    text: "— listening —",
  })
  const [translationData, setTranslationData] = useState({
    target: "",
    text: "— waiting —",
  })
  const [metaText, setMetaText] = useState("")

  // Currently-playing TTS audio element (chunked playback chain)
  const onlineAudioPlayerRef = useRef(null)

  // Realtime (WebSocket) state
  const rtRef = useRef(null)
  const [rtConnected, setRtConnected] = useState(false)
  const rtSessionRef = useRef(null) // { id, lines, lineOrder, partial, segs, segOrder }
  const recordingModeRef = useRef(null) // "rt" | "batch" for the active recording
  const ttsQueueRef = useRef([]) // base64 WAVs waiting to play (realtime)

  // Language Lanes State
  const [lang1Index, setLang1Index] = useState(0)
  const [lang2Index, setLang2Index] = useState(1)
  const [activeLaneRecording, setActiveLaneRecording] = useState(null) // 1 or 2

  const { isRecording, startRecording, stopRecording, analyser, micError } =
    useAudioRecorder()

  useEffect(() => {
    if (micError) {
      setIsDrawerOpen(true)
      setTranscriptionData({ source: "Microphone", text: "Access Failed" })
      setTranslationData({
        target: "Error",
        text: `${micError} (HTTPS is required when accessing from remote devices)`,
      })
    }
  }, [micError])

  const stopSpeaking = useCallback(() => {
    ttsQueueRef.current = []
    if (onlineAudioPlayerRef.current) {
      onlineAudioPlayerRef.current.pause()
      onlineAudioPlayerRef.current = null
    }
  }, [])

  // Speak text via /api/tts, splitting into ~180-char chunks and chaining
  // playback so long translations don't overflow a single TTS request.
  const playTTS = useCallback(
    (text, targetLang) => {
      if (!text) return
      stopSpeaking()

      const chunks = splitTextIntoSpeechChunks(text)
      if (chunks.length === 0) return

      let chunkIndex = 0

      const playNextChunk = () => {
        if (chunkIndex >= chunks.length) {
          stopSpeaking()
          return
        }
        const ttsUrl = `/api/tts?text=${encodeURIComponent(chunks[chunkIndex])}&lang=${encodeURIComponent(targetLang)}`
        const player = new Audio(ttsUrl)
        player.volume = 1.0
        onlineAudioPlayerRef.current = player

        player.onended = () => {
          chunkIndex++
          playNextChunk()
        }
        player.onerror = () => {
          stopSpeaking()
          alert("TTS playback failed. Backend server may be offline.")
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

  // ---- Realtime (WebSocket) ----------------------------------------------

  // Play realtime TTS sentences back to back, in arrival order.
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

  const renderRealtime = useCallback(() => {
    const s = rtSessionRef.current
    if (!s) return
    const finals = s.lineOrder.map((id) => s.lines[id]).join(" ")
    const source = [finals, s.partial?.text].filter(Boolean).join(" ")
    const translated = s.segOrder.map((id) => s.segs[id]).join(" ").trim()
    setTranscriptionData((prev) => ({ ...prev, text: source || "— listening —" }))
    setTranslationData((prev) => ({
      ...prev,
      text: translated || (s.lineOrder.length ? "Translating..." : "— waiting —"),
    }))
  }, [])

  // One persistent socket while realtime mode is on.
  useEffect(() => {
    if (!config.realtime) return
    const client = new RealtimeClient()
    rtRef.current = client
    const offStatus = client.onStatus(setRtConnected)
    const offMsg = client.onMessage((msg) => {
      const s = rtSessionRef.current
      if (!s || msg.session !== s.id) return // stale session or prepared/pong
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
          s.lastMtMs = msg.mtMs
          break
        case "tts":
          if (s.tts) {
            ttsQueueRef.current.push(msg.audio)
            playNextQueued()
          }
          s.lastTtsMs = msg.ttsMs
          break
        case "error":
          console.error("[realtime]", msg.message)
          s.error = msg.message
          break
        case "done":
          s.done = true
          break
        default:
          return
      }
      renderRealtime()
      const parts = ["Realtime"]
      if (s.lastMtMs != null) parts.push(`pause→text ${(s.lastMtMs / 1000).toFixed(1)}s`)
      if (s.lastTtsMs != null) parts.push(`pause→voice ${(s.lastTtsMs / 1000).toFixed(1)}s`)
      if (s.error) parts.push(`Error: ${s.error}`)
      setMetaText(parts.join(" | "))
    })
    return () => {
      offStatus()
      offMsg()
      client.close()
      rtRef.current = null
      setRtConnected(false)
    }
  }, [config.realtime, playNextQueued, renderRealtime])

  // Preload STT/TTS for both lanes so the first utterance doesn't wait on a
  // model load (re-sent whenever a lane's language changes).
  useEffect(() => {
    if (!config.realtime || !rtConnected || !rtRef.current) return
    rtRef.current.prepare(
      [AVAILABLE_LANGUAGES[lang1Index].code, AVAILABLE_LANGUAGES[lang2Index].code],
      !!config.enableTts,
      config.modelName,
    )
  }, [config.realtime, config.enableTts, config.modelName, rtConnected, lang1Index, lang2Index])

  const laneLanguages = useCallback(
    (lane) => {
      const a = AVAILABLE_LANGUAGES[lang1Index]
      const b = AVAILABLE_LANGUAGES[lang2Index]
      return lane === 1 ? { src: a, dst: b } : { src: b, dst: a }
    },
    [lang1Index, lang2Index],
  )

  const startRealtimeSession = useCallback(
    (lane) => {
      const { src, dst } = laneLanguages(lane)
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
      setIsDrawerOpen(true)
      setTranscriptionData({ source: `${src.name} (Source)`, text: "— listening —" })
      setTranslationData({ target: `${dst.name} (Translation)`, text: "— waiting —" })
      setMetaText("Realtime")
      rtRef.current.start({
        session: id,
        src: src.code,
        dst: dst.ttsLang,
        srcName: src.name,
        dstName: dst.name,
        tts: !!config.enableTts,
        model: config.modelName,
      })
      return id
    },
    [laneLanguages, config.enableTts, config.modelName],
  )

  // Rotate a lane's language, skipping the slot held by the other lane
  // (the two lanes may never show the same language).
  const handleRotateLanguage = useCallback(
    (lane, direction) => {
      if (isRecording) return
      const N = AVAILABLE_LANGUAGES.length

      playBlip("language")

      if (lane === 1) {
        let ni = (lang1Index + direction + N) % N
        if (ni === lang2Index) ni = (ni + direction + N) % N
        setLang1Index(ni)
      } else {
        let ni = (lang2Index + direction + N) % N
        if (ni === lang1Index) ni = (ni + direction + N) % N
        setLang2Index(ni)
      }
    },
    [lang1Index, lang2Index, isRecording],
  )

  // Recording triggers
  const handleRecordStart = useCallback(
    async (lane) => {
      if (isRecording) return
      stopSpeaking()

      setActivePerson((prev) => {
        if (prev !== lane) playBlip("speaker")
        return lane
      })
      setActiveLaneRecording(lane)
      playBlip("ping")

      // Realtime when enabled and connected; otherwise the batch pipeline.
      const rt = rtRef.current
      if (config.realtime && rt?.isOpen) {
        recordingModeRef.current = "rt"
        const id = startRealtimeSession(lane)
        const ok = await startRecording({ onChunk: (chunk) => rt.sendAudio(chunk) })
        if (!ok) {
          rt.stop(id)
          recordingModeRef.current = null
          setActiveLaneRecording(null)
        }
        return
      }

      recordingModeRef.current = "batch"
      const ok = await startRecording()
      if (!ok) {
        recordingModeRef.current = null
        setActiveLaneRecording(null)
      }
    },
    [isRecording, stopSpeaking, startRecording, config.realtime, startRealtimeSession],
  )

  const handleRecordStop = useCallback(async () => {
    if (!isRecording) return

    const recordedLane = activeLaneRecording
    setActiveLaneRecording(null)
    const mode = recordingModeRef.current
    recordingModeRef.current = null
    const audioData = await stopRecording()

    if (mode === "rt") {
      // Server flushes the last line, then translates/speaks what's queued.
      if (rtSessionRef.current) rtRef.current?.stop(rtSessionRef.current.id)
      return
    }
    if (audioData) {
      processTranslation(recordedLane, audioData.base64Data)
    }
  }, [isRecording, activeLaneRecording, stopRecording])

  // Translation Pipeline
  const processTranslation = async (lane, base64Data) => {
    setIsDrawerOpen(true)

    const src =
      lane === 1
        ? AVAILABLE_LANGUAGES[lang1Index]
        : AVAILABLE_LANGUAGES[lang2Index]
    const dst =
      lane === 1
        ? AVAILABLE_LANGUAGES[lang2Index]
        : AVAILABLE_LANGUAGES[lang1Index]

    setTranscriptionData({
      source: `${src.name} (Source)`,
      text: "Analyzing voice input...",
    })
    setTranslationData({
      target: `${dst.name} (Translation)`,
      text: "Translating...",
    })
    setMetaText("")

    try {
      // 1. Transcription
      setTranscriptionData((prev) => ({ ...prev, text: "Listening..." }))
      const transcribedText = await transcribeAudio(base64Data, src.code)
      setTranscriptionData((prev) => ({ ...prev, text: transcribedText }))

      if (!transcribedText.trim()) {
        setTranslationData((prev) => ({
          ...prev,
          text: "(No speech detected)",
        }))
        return
      }

      // 2. Translation
      const result = await translateText(transcribedText, {
        ...config,
        modelName: config.modelName,
        systemPrompt: `You are a high-performance translator. Your task is to translate text from ${src.name.split(" ")[0]} into ${dst.name.split(" ")[0]}.\nYou MUST format your response as a valid JSON object matching this structure:\n{\n  "translation": "High-quality, natural translation into ${dst.name.split(" ")[0]}"\n}\nDo NOT return anything else except this JSON object. No Markdown block wraps (no \`\`\`json), no introductory text, no conversational text. Start directly with "{" and end directly with "}".`,
      })

      setTranslationData((prev) => ({ ...prev, text: result.translation }))
      setMetaText(`Duration: ${result.duration}s | Tokens: ${result.tokens}`)

      if (config.enableTts) {
        playTTS(result.translation, dst.ttsLang)
      }
    } catch (err) {
      console.error(err)
      setTranscriptionData((prev) => ({
        ...prev,
        text: prev.text === "Listening..." ? "(Transcription failed)" : prev.text,
      }))
      setTranslationData((prev) => ({ ...prev, text: `Error: ${err.message}` }))
    }
  }

  // Push-to-talk keyboard control (two modes, see README):
  // landscape = one "active person" driven by Space/Z/arrows;
  // vertical   = independent per-lane keys (Z/X for record, arrows and -/+).
  // keydown starts recording, keyup stops — e.repeat guards auto-repeat.
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return
      const key = e.key.toLowerCase()

      if (config.keyboardMode === "landscape") {
        if (key === " " || e.key === "Spacebar") {
          e.preventDefault()
          if (!isRecording) {
            playBlip("speaker")
            setActivePerson((p) => (p === 1 ? 2 : 1))
          }
        } else if (key === "z") {
          e.preventDefault()
          if (!e.repeat && !isRecording) handleRecordStart(activePerson)
        } else if (e.key === "ArrowLeft") {
          e.preventDefault()
          handleRotateLanguage(activePerson, -1)
        } else if (e.key === "ArrowRight") {
          e.preventDefault()
          handleRotateLanguage(activePerson, 1)
        }
      } else {
        if (key === "z") {
          e.preventDefault()
          if (!e.repeat && !isRecording) handleRecordStart(1)
        } else if (key === "x") {
          e.preventDefault()
          if (!e.repeat && !isRecording) handleRecordStart(2)
        } else if (e.key === "ArrowLeft") {
          e.preventDefault()
          handleRotateLanguage(1, -1)
        } else if (e.key === "ArrowRight") {
          e.preventDefault()
          handleRotateLanguage(1, 1)
        } else if (key === "-" || key === "_") {
          e.preventDefault()
          handleRotateLanguage(2, -1)
        } else if (key === "+" || key === "=") {
          e.preventDefault()
          handleRotateLanguage(2, 1)
        }
      }
    }

    const handleKeyUp = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target.tagName)) return
      const key = e.key.toLowerCase()

      if (config.keyboardMode === "landscape") {
        if (key === "z" && isRecording) handleRecordStop()
      } else {
        if (key === "z" && activeLaneRecording === 1) handleRecordStop()
        if (key === "x" && activeLaneRecording === 2) handleRecordStop()
      }
    }

    window.addEventListener("keydown", handleKeyDown)
    window.addEventListener("keyup", handleKeyUp)
    return () => {
      window.removeEventListener("keydown", handleKeyDown)
      window.removeEventListener("keyup", handleKeyUp)
    }
  }, [
    config.keyboardMode,
    isRecording,
    activePerson,
    activeLaneRecording,
    handleRecordStart,
    handleRecordStop,
    handleRotateLanguage,
  ])

  return (
    <div className="translator-envelope">
      <ResponseDrawer
        isActive={isDrawerOpen}
        onClose={() => setIsDrawerOpen(false)}
        transcriptionSource={transcriptionData.source}
        transcriptionText={transcriptionData.text}
        translationTarget={translationData.target}
        translationText={translationData.text}
        metaText={metaText}
      />

      <main className="translator-workspace">
        <div className="languages-container">
          <LanguageLane
            laneId={1}
            laneLabel="1"
            languages={AVAILABLE_LANGUAGES}
            currentIndex={lang1Index}
            isRecording={activeLaneRecording === 1}
            isActivePerson={
              config.keyboardMode === "landscape" && activePerson === 1
            }
            onRotate={(dir) => handleRotateLanguage(1, dir)}
          />
          <LanguageLane
            laneId={2}
            laneLabel="2"
            languages={AVAILABLE_LANGUAGES}
            currentIndex={lang2Index}
            isRecording={activeLaneRecording === 2}
            isActivePerson={
              config.keyboardMode === "landscape" && activePerson === 2
            }
            onRotate={(dir) => handleRotateLanguage(2, dir)}
          />
        </div>

        <Visualizer
          activePerson={activePerson}
          isRecording={isRecording}
          analyser={analyser}
          barsCount={parseInt(config.visualizerBars, 10)}
        />
      </main>
    </div>
  )
}

export default TranslatorApp
