import type { Config } from "tailwindcss";
const config: Config = {
  content: ["./app/**/*.{js,ts,jsx,tsx,mdx}", "./components/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: "#090b12",
          panel: "#111521",
          line: "#222a3b",
          muted: "#8790a5",
          teal: "#51e0c1",
          violet: "#9a83ff"
        }
      },
      boxShadow: {
        glow: "0 0 50px rgba(81,224,193,.12)"
      }
    }
  },
  plugins: []
};
export default config;
