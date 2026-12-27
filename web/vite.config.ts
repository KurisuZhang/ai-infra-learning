import fs from 'node:fs';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, '..');
const DOCS_DIR = path.resolve(REPO_ROOT, 'docs');
const AUDIT_JSON_PATH = path.resolve(DOCS_DIR, 'source-audit.json');

/**
 * Local-only read-only PDF map (never copied into web/public or web/dist).
 * Enables instant browser native PDF viewing with `#page=N` during `vite` and `vite preview`.
 */
const LOCAL_PDF_ROUTES: Record<string, { filePath: string; inlineName: string }> = {
  '/local-pdfs/AI-Infra-Book.pdf': {
    filePath: path.resolve(REPO_ROOT, 'AI-Infra-Book.pdf'),
    inlineName: 'AI-Infra-Book.pdf',
  },
  '/local-pdfs/hands-on-llms.pdf': {
    filePath: path.resolve(REPO_ROOT, '图解大模型_生成式AI原理与实战_Jay_Alammar,_Maartey.pdf'),
    inlineName: 'hands-on-llms.pdf',
  },
};

function createLocalPdfMiddleware() {
  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const rawUrl = req.url ?? '';
    const pathname = decodeURIComponent(rawUrl.split('?')[0]);
    const entry = LOCAL_PDF_ROUTES[pathname];
    if (!entry) {
      next();
      return;
    }

    const method = (req.method ?? 'GET').toUpperCase();
    if (method !== 'GET' && method !== 'HEAD') {
      res.statusCode = 405;
      res.setHeader('Allow', 'GET, HEAD');
      res.end('Method Not Allowed');
      return;
    }

    let stat: fs.Stats;
    try {
      stat = fs.statSync(entry.filePath);
    } catch {
      res.statusCode = 404;
      res.setHeader('Content-Type', 'text/plain; charset=utf-8');
      res.end('Local PDF file not found on disk.');
      return;
    }

    const fileSize = stat.size;
    const rangeHeader = req.headers.range;

    res.setHeader('Content-Type', 'application/pdf');
    res.setHeader('Content-Disposition', `inline; filename="${entry.inlineName}"`);
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Cache-Control', 'no-cache');

    if (rangeHeader) {
      const match = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader.trim());
      if (!match) {
        res.statusCode = 416;
        res.setHeader('Content-Range', `bytes */${fileSize}`);
        res.end();
        return;
      }

      let start: number;
      let end: number;
      if (match[1] === '' && match[2] !== '') {
        // Suffix range: bytes=-500
        const suffix = Number.parseInt(match[2], 10);
        start = Math.max(0, fileSize - suffix);
        end = fileSize - 1;
      } else {
        start = Number.parseInt(match[1], 10);
        end = match[2] ? Number.parseInt(match[2], 10) : fileSize - 1;
      }

      if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= fileSize) {
        res.statusCode = 416;
        res.setHeader('Content-Range', `bytes */${fileSize}`);
        res.end();
        return;
      }

      end = Math.min(end, fileSize - 1);
      const chunkSize = end - start + 1;
      res.statusCode = 206;
      res.setHeader('Content-Range', `bytes ${start}-${end}/${fileSize}`);
      res.setHeader('Content-Length', String(chunkSize));

      if (method === 'HEAD') {
        res.end();
        return;
      }

      const stream = fs.createReadStream(entry.filePath, { start, end });
      stream.on('error', () => {
        if (!res.headersSent) res.statusCode = 500;
        res.end();
      });
      stream.pipe(res);
      return;
    }

    res.statusCode = 200;
    res.setHeader('Content-Length', String(fileSize));
    if (method === 'HEAD') {
      res.end();
      return;
    }

    const stream = fs.createReadStream(entry.filePath);
    stream.on('error', () => {
      if (!res.headersSent) res.statusCode = 500;
      res.end();
    });
    stream.pipe(res);
  };
}

function localPdfServePlugin(): Plugin {
  return {
    name: 'local-pdf-deep-link-middleware',
    configureServer(server) {
      server.middlewares.use(createLocalPdfMiddleware());
    },
    configurePreviewServer(server) {
      server.middlewares.use(createLocalPdfMiddleware());
    },
  };
}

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
  base: process.env.VITE_BASE_PATH ?? '/',
  plugins: [react(), sourceAuditVirtualPlugin(), localPdfServePlugin()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
      '@docs': DOCS_DIR,
    },
  },
  server: {
    fs: {
      allow: [REPO_ROOT],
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
