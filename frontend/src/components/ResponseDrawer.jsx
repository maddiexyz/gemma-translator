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

import React, { useLayoutEffect, useRef, useState } from "react"

// Result area: a slim header (route + status) over two stacked, full-width
// panels — what was said (English) and its translation. Each panel has a
// fixed share of the height and scrolls internally, pinned to the newest
// text, so long or streaming sentences never spill into the other panel.
// A fade at the top marks that older text has scrolled out of view.

// Drawn rather than a "→" character: the kiosk font (Roboto Mono) has no
// arrow glyph, and the fallback font renders it small and off-baseline.
export function ArrowIcon({ size = 14 }) {
  return (
    <svg
      className="arrow-icon"
      width={size}
      height={Math.round(size * 0.72)}
      viewBox="0 0 14 10"
      aria-hidden="true"
    >
      <path
        d="M0 5h12M8 1l4 4-4 4"
        stroke="currentColor"
        strokeWidth="2"
        fill="none"
        strokeLinecap="square"
      />
    </svg>
  )
}

function TextPanel({ className, label, dir, children }) {
  const textRef = useRef(null)
  const [overflowing, setOverflowing] = useState(false)

  // After every render: keep the newest text in view, and toggle the fade.
  useLayoutEffect(() => {
    const el = textRef.current
    if (!el) return
    el.scrollTop = el.scrollHeight
    setOverflowing(el.scrollHeight > el.clientHeight + 1)
  })

  return (
    <section className={`text-panel ${className}`}>
      <div className="panel-label">{label}</div>
      <div
        ref={textRef}
        dir={dir}
        className={`panel-text ${overflowing ? "overflowing" : ""}`}
      >
        {children}
      </div>
    </section>
  )
}

export default function ResponseDrawer({
  routeFrom,
  routeTo,
  status,
  hasData,
  placeholderText,
  sourceLabel,
  sourceText,
  sourcePartial,
  targetLabel,
  targetText,
  targetDir,
  metaText,
  engineLabel,
  onToggleEngine,
}) {
  return (
    <div className="response-drawer active" id="response-drawer">
      <header className="drawer-header">
        <span className="drawer-route">
          {routeFrom} <ArrowIcon size={12} /> {routeTo}
        </span>
        {engineLabel && (
          <button
            type="button"
            className="engine-toggle"
            onClick={onToggleEngine}
            title="Translation engine (M to switch)"
          >
            {engineLabel}
          </button>
        )}
        <span className="drawer-status">{status}</span>
      </header>
      <div className="chat-panel">
        {!hasData ? (
          <div className="initial-placeholder">{placeholderText}</div>
        ) : (
          <>
            <TextPanel className="panel-source" label={sourceLabel}>
              {sourceText}
              {sourcePartial ? (
                <span className="text-partial">
                  {sourceText ? " " : ""}
                  {sourcePartial}
                </span>
              ) : null}
            </TextPanel>
            <TextPanel className="panel-target" label={targetLabel} dir={targetDir}>
              {targetText}
            </TextPanel>
          </>
        )}
      </div>
      <div className="chat-meta">{metaText}</div>
    </div>
  )
}
