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

import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"

// Vite serves the UI on :5173 and proxies API routes to the Python backend
// (the headless Docker container, or start.sh). Point at a backend on another
// machine with BACKEND_URL=http://<host>:3000 (and VITE_REALTIME_URL for the
// WebSocket, see src/utils/realtimeClient.js). On the Pi kiosk
// (start.sh --prod) the backend serves frontend/dist itself instead.
const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:3000"

export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    proxy: {
      "/api": {
        target: BACKEND_URL,
        changeOrigin: true,
      },
      "/proxy": {
        target: BACKEND_URL,
        changeOrigin: true,
      },
    },
  },
})
