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

import React from "react"

// Fullscreen settings: theme color, vocabulary (Whisper hotwords), speech
// output and visualizer density.
export default function SettingsOverlay({ isActive, onClose, config, setConfig }) {
  const THEME_COLORS = [
    { name: "RED", value: "#ff4444" },
    { name: "WHITE", value: "#ffffff" },
    { name: "YELLOW", value: "#ffeb3b" },
    { name: "BLUE", value: "#2196f3" },
    { name: "GREEN", value: "#4caf50" },
    { name: "ORANGE", value: "#ffa500" },
  ];

  if (!isActive) return null

  const handleChange = (key, value) => {
    setConfig((prev) => ({ ...prev, [key]: value }))
  }

  return (
    <div
      className={`settings-overlay ${isActive ? "active" : ""}`}
      style={{ display: isActive ? "flex" : "none" }}
    >
      <header className="overlay-header">
        <h2>Settings</h2>
        <button className="overlay-close-btn" onClick={onClose}>
          ✕
        </button>
      </header>
      <div className="overlay-body">
        <div className="form-group">
          <label>Theme Color</label>
          <div style={{ display: 'flex', gap: '10px', marginTop: '5px' }}>
            {THEME_COLORS.map((c) => (
              <button
                key={c.name}
                onClick={() => handleChange("themeColor", c.value)}
                title={c.name}
                style={{
                  width: '30px',
                  height: '30px',
                  borderRadius: '50%',
                  backgroundColor: c.value,
                  border: config.themeColor === c.value ? '2px solid #000' : '2px solid transparent',
                  boxShadow: config.themeColor === c.value ? '0 0 0 2px #fff' : 'none',
                  cursor: 'pointer',
                  padding: 0
                }}
              />
            ))}
          </div>
        </div>

        <div className="form-group">
          <label>Vocabulary (one per line: names, places, terms)</label>
          <textarea
            className="vocab-input"
            rows={4}
            placeholder={"Rajesh Kumar\nKoramangala\nAadhaar"}
            value={config.vocabulary}
            onChange={(e) => handleChange("vocabulary", e.target.value)}
          />
        </div>

        <div className="form-row-checkboxes">
          <label className="checkbox-container">
            <input
              type="checkbox"
              checked={config.enableTts}
              onChange={(e) => handleChange("enableTts", e.target.checked)}
            />
            <span className="checkbox-label">Enable Speech Output</span>
          </label>
        </div>

        <div className="form-group">
          <label>Visualizer</label>
          <div className="slider-row">
            <div className="slider-group">
              <label>
                Bars: <span>{config.visualizerBars}</span>
              </label>
              <input
                type="range"
                min="8"
                max="128"
                step="8"
                value={config.visualizerBars}
                onChange={(e) => handleChange("visualizerBars", e.target.value)}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
