import { defineConfig, devices } from '@playwright/test';

export default defineConfig({
  testDir: './e2e',
  outputDir: 'edge-ai-orchestrator/experiments/results/research_validation/playwright-artifacts',
  fullyParallel: false,
  retries: 0,
  reporter: [['list'], ['json', { outputFile: 'edge-ai-orchestrator/experiments/results/research_validation/frontend_e2e_report.json' }]],
  use: {
    baseURL: 'http://127.0.0.1:3000',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    ...devices['Desktop Chrome'],
  },
  webServer: {
    command: 'npm run build && npm run start',
    url: 'http://127.0.0.1:3000/api/health',
    reuseExistingServer: false,
    env: {
      ...process.env,
      NODE_ENV: 'production',
      PORT: '3000',
      PYTHON_ORCHESTRATOR_URL: 'http://127.0.0.1:8000',
    },
    timeout: 120_000,
  },
});
