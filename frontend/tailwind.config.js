/** @type {import('tailwindcss').Config} */
// Sandwich Gateway brand tokens (v2: lime / forest / milk white).
// Colour rule: forest green = work done on this laptop, lime = the slice that goes to the cloud.
// Lime is only ever a fill with dark text on light surfaces (it is too pale for lines or text there).
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        // Surfaces
        milk: "#F7F4F1", // app background
        paper: "#FFFFFF", // cards, inputs
        mist: {
          DEFAULT: "#F1EFEB", // inset rows, tracks, user bubbles
          deep: "#E7E4DE", // pressed / segmented control
        },
        line: "#E4E1DB", // hairlines
        // Text
        ink: {
          DEFAULT: "#1C211D", // headings and body
          soft: "#5A5F5A", // secondary text, big uppercase headlines
          faint: "#989C96", // meta labels only
        },
        // The cloud slice: electric lime
        lime: {
          DEFAULT: "#D3FF5B",
          soft: "#E3FAA5",
          pale: "#F2FCD5",
          deep: "#B6E43C",
        },
        // On this laptop: forest green
        forest: {
          DEFAULT: "#244F28",
          deep: "#17351A",
          soft: "#557A58",
        },
        // Dark panels
        coal: {
          DEFAULT: "#2C2C2C",
          soft: "#383838",
          line: "#474747",
        },
        // Charts: the "without Sandwich Gateway" comparison line on coal (checked against lime: ΔE 34.6)
        ash: "#8C8F89",
      },
      fontFamily: {
        display: ['"Archivo"', "ui-sans-serif", "system-ui", "sans-serif"],
        sans: ['"Instrument Sans"', "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      borderRadius: {
        card: "28px",
        tile: "18px",
      },
      boxShadow: {
        card: "0 1px 2px rgba(28,33,29,0.04), 0 18px 40px -28px rgba(28,33,29,0.28)",
        soft: "0 1px 2px rgba(28,33,29,0.05), 0 8px 20px -14px rgba(28,33,29,0.25)",
        glass: "0 24px 48px -24px rgba(28,33,29,0.35), inset 0 1px 0 rgba(255,255,255,0.8)",
      },
      keyframes: {
        rise: {
          "0%": { opacity: "0", transform: "translateY(10px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        stack: {
          "0%, 100%": { transform: "translateY(0)", opacity: "0.55" },
          "50%": { transform: "translateY(-3px)", opacity: "1" },
        },
        grow: {
          "0%": { transform: "scaleX(0)" },
          "100%": { transform: "scaleX(1)" },
        },
      },
      animation: {
        rise: "rise 0.6s cubic-bezier(0.22, 1, 0.36, 1) both",
        stack: "stack 1.1s ease-in-out infinite",
        grow: "grow 0.9s cubic-bezier(0.22, 1, 0.36, 1) both",
      },
    },
  },
  plugins: [],
};
