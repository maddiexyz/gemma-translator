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
import { StreamingResampler } from "../utils/audioHelpers"

// Mic capture hook for realtime translation: startRecording({ onChunk })
// resamples every mic callback to 16 kHz mono on the fly and hands it to
// onChunk(Float32Array), which streams it to the backend.
// ScriptProcessorNode is deprecated but used deliberately: it needs no
// separately-served AudioWorklet module and works on the kiosk's Chromium.
export function useAudioRecorder() {
  const [isRecording, setIsRecording] = useState(false)
  const [micError, setMicError] = useState(null)

  const audioContextRef = useRef(null)
  const analyserRef = useRef(null)
  const sourceRef = useRef(null)
  const scriptProcessorRef = useRef(null)
  const streamRef = useRef(null)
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

  const startRecording = useCallback(async ({ onChunk }) => {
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

      // Small buffer (~43 ms at 48 kHz) so audio reaches the server sooner.
      const scriptProcessor = audioContextRef.current.createScriptProcessor(2048, 1, 1)
      scriptProcessorRef.current = scriptProcessor

      const resampler = new StreamingResampler(
        audioContextRef.current.sampleRate,
        16000, // Whisper expects 16 kHz mono
      )
      scriptProcessor.onaudioprocess = (e) => {
        const chunk = resampler.process(e.inputBuffer.getChannelData(0))
        if (chunk.length) onChunk(chunk)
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
    if (!isRecordingRef.current) return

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

    if (audioContextRef.current && audioContextRef.current.state !== "closed") {
      await audioContextRef.current.close()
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
