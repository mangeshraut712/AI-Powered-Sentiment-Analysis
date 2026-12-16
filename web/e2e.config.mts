import type { E2EConfig } from 'e2e';
import { web } from '@e2e-dev/web';
export default {
 tests: 'tests/tester-army/**/*.e2e.ts', workers: 1, cleanupTimeout: 90000, retries: 0, timeout: 240000,
 targets: [{ name: 'chromium', engine: web(), app: { url: 'http://127.0.0.1:0', command: { executable: 'node', env: { SENTIMENT_QA_SYNTHETIC_BINARY: process.env.SENTIMENT_QA_SYNTHETIC_BINARY ?? '0' }, args: ['../tests/tester-army/server.mjs', '{port}'], log: '.e2e/logs/app.log', startupTimeout: 180000 } } }],
} satisfies E2EConfig;
