/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "Segoe UI", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Mono", "Consolas", "monospace"],
      },
      colors: { ink: { 950: "#0b1220", 900: "#111a2e", 800: "#1a2540" }, team1: "#3b82f6", team2: "#ef4444" },
    },
  },
  plugins: [],
};
