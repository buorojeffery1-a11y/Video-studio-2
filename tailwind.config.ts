import type { Config } from "tailwindcss";
const config: Config = {
  content: ["./app/**/*.{js,ts,jsx,tsx,mdx}", "./components/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: "#FAF9FF",
          panel: "#FFFFFF",
          line: "#E8E2F5",
          muted: "#766D88",
          teal: "#5B2BEA",
          violet: "#5B2BEA"
        }
      },
      boxShadow: {
        glow: "0 8px 28px rgba(43,24,87,.08)"
      }
    }
  },
  plugins: []
};
export default config;
