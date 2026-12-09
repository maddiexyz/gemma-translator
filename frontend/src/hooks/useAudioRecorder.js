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

import { useState, useRef, useCallback, useEffect } from "react"
import {
  getMergedSamples,
  resample,
  blobToBase64,
  StreamingResampler,
} from "../utils/audioHelpers"

// Mic capture hook: records raw Float32 PCM via Web Audio, resamples to
// 16 kHz mono, and returns it base64-encoded — the exact payload format
// expected by POST /api/stt (backend/server.py).
// ScriptProcessorNode is deprecated but used deliberately: it needs no
// separately-served AudioWorklet module and is fine for short push-to-talk
// clips on the kiosk's Chromium.
//
// Streaming mode (realtime translation): pass { onChunk } to startRecording
// and every mic callback is resampled to 16 kHz on the fly and handed to
// onChunk(Float32Array) instead of being buffered; stopRecording then
// returns null.
export function useAudioRecorder() {
  const [isRecording, setIsRecording] = useState(false)
  const [micError, setMicError] = useState(null)

  const audioContextRef = useRef(null)
  const analyserRef = useRef(null)
  const sourceRef = useRef(null)
  const scriptProcessorRef = useRef(null)
  const streamRef = useRef(null)
  const recordedSamplesRef = useRef([])
  const streamingRef = useRef(false)
  // Mirrors isRecording for callbacks that may hold a stale closure (e.g. a
  // key released while startRecording was still awaiting the mic).
  const isRecordingRef = useRef(false)

  useEffect(() => {
    return () => {
      if (audioContextRef.current && audioContextRef.current.state !== "closed") {
        audioContextRef.current.close()
      }
    }
  }, [])

  const startRecording = useCallback(async ({ onChunk } = {}) => {
    setMicError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        // Echo cancellation matters in streaming mode: translated speech can
        // play through the speaker while this person is still talking.
        audio: { echoCancellation: true, noiseSuppression: true },
      })

      streamRef.current = stream

      const AudioContext = window.AudioContext || window.webkitAudioContext
      audioContextRef.current = new AudioContext()
      if (audioContextRef.current.state === "suspended") {
        await audioContextRef.current.resume()
      }
      const source = audioContextRef.current.createMediaStreamSource(stream)
      sourceRef.current = source

      // Small FFT — the analyser only feeds the low-res bar visualizer.
      analyserRef.current = audioContextRef.current.createAnalyser()
      analyserRef.current.fftSize = 256
      source.connect(analyserRef.current)

      recordedSamplesRef.current = []
      streamingRef.current = !!onChunk

      // Streaming uses a smaller buffer (~43 ms at 48 kHz) so audio reaches the
      // server sooner; push-to-talk batch mode keeps the original 4096.
      const scriptProcessor = audioContextRef.current.createScriptProcessor(
        onChunk ? 2048 : 4096,
        1,
        1,
      )
      scriptProcessorRef.current = scriptProcessor

      if (onChunk) {
        const resampler = new StreamingResampler(
          audioContextRef.current.sampleRate,
          16000, // Moonshine STT expects 16 kHz mono
        )
        scriptProcessor.onaudioprocess = (e) => {
          const chunk = resampler.process(e.inputBuffer.getChannelData(0))
          if (chunk.length) onChunk(chunk)
        }
      } else {
        scriptProcessor.onaudioprocess = (e) => {
          const inputData = e.inputBuffer.getChannelData(0)
          recordedSamplesRef.current.push(new Float32Array(inputData))
        }
      }

      source.connect(scriptProcessor)
      scriptProcessor.connect(audioContextRef.current.destination)

      isRecordingRef.current = true
      setIsRecording(true)
      return true
    } catch (err) {
      console.error("Error accessing microphone:", err)
      const msg = err.message || "Microphone access failed (HTTPS required for remote devices)"
      setMicError(msg)
      return false
    }
  }, [])

  const stopRecording = useCallback(async () => {
    if (!isRecordingRef.current) return null

    isRecordingRef.current = false
    setIsRecording(false)
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop())
    }

    if (scriptProcessorRef.current) {
      scriptProcessorRef.current.disconnect()
      scriptProcessorRef.current.onaudioprocess = null
      scriptProcessorRef.current = null
    }
    if (sourceRef.current) {
      sourceRef.current.disconnect()
      sourceRef.current = null
    }
    if (analyserRef.current) {
      analyserRef.current.disconnect()
    }

    const actualSampleRate = audioContextRef.current?.sampleRate || 16000
    if (audioContextRef.current && audioContextRef.current.state !== "closed") {
      await audioContextRef.current.close()
    }

    if (streamingRef.current) {
      streamingRef.current = false
      return null // audio was already delivered via onChunk
    }

    if (recordedSamplesRef.current.length === 0) {
      console.warn("No audio samples recorded")
      return null
    }

    const mergedSamples = getMergedSamples(recordedSamplesRef.current)
    recordedSamplesRef.current = []
    const targetSampleRate = 16000 // Moonshine STT expects 16 kHz mono
    const resampledSamples = resample(
      mergedSamples,
      actualSampleRate,
      targetSampleRate,
    )
    const rawBlob = new Blob([resampledSamples.buffer], {
      type: "application/octet-stream",
    })

    try {
      const base64Data = await blobToBase64(rawBlob)
      return { rawBlob, base64Data }
    } catch (err) {
      console.error("Base64 encoding failed:", err)
      return null
    }
  }, [])

  return {
    isRecording,
    startRecording,
    stopRecording,
    analyser: analyserRef.current,
    micError,
    setMicError,
  }
}
