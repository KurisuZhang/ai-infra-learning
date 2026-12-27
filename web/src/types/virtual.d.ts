/// <reference types="vite/client" />

declare module 'virtual:source-audit' {
  import type { SourceAuditDataset } from './curriculum';
  const dataset: SourceAuditDataset | null;
  export default dataset;
}
