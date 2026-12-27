/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          'Inter',
          '"PingFang SC"',
          '"Hiragino Sans GB"',
          '"Noto Sans SC"',
          'system-ui',
          '-apple-system',
          'sans-serif',
        ],
        serif: [
          '"Newsreader"',
          '"Source Serif 4"',
          '"Noto Serif SC"',
          '"Songti SC"',
          'Georgia',
          'serif',
        ],
        mono: [
          '"JetBrains Mono"',
          '"Fira Code"',
          'ui-monospace',
          'SFMono-Regular',
          'Menlo',
          'monospace',
        ],
      },
      colors: {
        paper: {
          DEFAULT: '#FAF9F6',
          elevated: '#FFFFFF',
          subtle: '#F3F1EC',
          border: '#E6E3DC',
        },
        ink: {
          DEFAULT: '#18181B',
          muted: '#52525B',
          faint: '#71717A',
        },
        night: {
          DEFAULT: '#0B0F17',
          elevated: '#111827',
          subtle: '#161F30',
          border: '#243045',
        },
      },
      maxWidth: {
        prose: '72ch',
      },
    },
  },
  plugins: [],
};
