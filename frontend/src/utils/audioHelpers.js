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

// Audio utilities for the recorder's streaming Float32 PCM pipeline.

// Stateful linear resampler for streaming: converts each mic callback chunk
// as it arrives, carrying the fractional read position and last sample across
// chunk boundaries so the output is seamless (no per-chunk rounding drift).
export class StreamingResampler {
  constructor(inputRate, outputRate) {
    this.ratio = inputRate / outputRate
    this.pos = 0 // read position relative to the current chunk; may be in [-1, 0)
    this.last = 0 // final sample of the previous chunk (index -1)
  }

  process(input) {
    if (this.ratio === 1) return new Float32Array(input)
    const out = new Float32Array(Math.ceil((input.length - this.pos) / this.ratio) + 1)
    let n = 0
    while (true) {
      const idx = Math.floor(this.pos)
      if (idx + 1 >= input.length) break
      const frac = this.pos - idx
      const a = idx < 0 ? this.last : input[idx]
      const b = input[idx + 1]
      out[n++] = a + frac * (b - a)
      this.pos += this.ratio
    }
    this.pos -= input.length
    this.last = input[input.length - 1]
    return out.subarray(0, n)
  }
}
