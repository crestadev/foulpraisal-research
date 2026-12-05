import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API is local only. In development, Vite proxies /api to the FastAPI service.
export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5173, proxy: { "/api": "http://127.0.0.1:8765" } },
  test: { environment: "node" },
});
