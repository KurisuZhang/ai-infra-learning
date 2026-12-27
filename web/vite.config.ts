import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DOCS_DIR = path.resolve(__dirname, '../docs');
const AUDIT_JSON_PATH = path.resolve(DOCS_DIR, 'source-audit.json');

/**
 * Virtual module plugin exposing ../docs/source-audit.json when present,
 * falling back cleanly to null while source-auditor is generating it.
 * Watches the file in dev mode so HMR refreshes automatically once ready.
 */
function sourceAuditVirtualPlugin(): Plugin {
  const virtualId = 'virtual:source-audit';
  const resolvedId = '\0' + virtualId;

  return {
    name: 'source-audit-virtual-loader',
    resolveId(id) {
      if (id === virtualId) return resolvedId;
      return null;
    },
    load(id) {
      if (id !== resolvedId) return null;
      if (fs.existsSync(AUDIT_JSON_PATH)) {
        try {
          const raw = fs.readFileSync(AUDIT_JSON_PATH, 'utf-8');
          JSON.parse(raw);
          return `export default ${raw};`;
        } catch {
          return 'export default null;';
        }
      }
      return 'export default null;';
    },
    configureServer(server) {
      server.watcher.add(DOCS_DIR);
      const handleFile = (changedPath: string) => {
        if (path.resolve(changedPath) === AUDIT_JSON_PATH) {
          const mod = server.moduleGraph.getModuleById(resolvedId);
          if (mod) {
            server.moduleGraph.invalidateModule(mod);
          }
          server.ws.send({ type: 'full-reload' });
        }
      };
      server.watcher.on('add', handleFile);
      server.watcher.on('change', handleFile);
    },
  };
}

export default defineConfig({
  plugins: [react(), sourceAuditVirtualPlugin()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
      '@docs': DOCS_DIR,
    },
  },
  server: {
    fs: {
      allow: [path.resolve(__dirname, '..')],
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('/src/data/modules/')) return 'curriculum-data';
          if (id.includes('node_modules/react-dom') || id.includes('node_modules/react/')) {
            return 'vendor-react';
          }
          if (id.includes('node_modules/katex')) return 'vendor-katex';
          if (id.includes('node_modules/prism-react-renderer')) return 'vendor-prism';
          if (id.includes('node_modules/lucide-react')) return 'vendor-icons';
          return undefined;
        },
      },
    },
  },
});
