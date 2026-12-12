import { expect, test } from '@playwright/test';
import path from 'node:path';

const sampleImage = path.resolve(
  'edge-ai-orchestrator/experiments/test_images/samoyed.jpg',
);

test('real dashboard navigation, inference, decisions, benchmark, and error state', async ({ page }) => {
  test.setTimeout(120_000);
  await page.route('https://fonts.googleapis.com/**', (route) => route.abort());
  await page.route('https://fonts.gstatic.com/**', (route) => route.abort());
  const stateResponses: unknown[] = [];
  page.on('response', async (response) => {
    if (response.url().endsWith('/api/orchestrator/state') && response.ok()) {
      stateResponses.push(await response.json());
    }
  });

  await page.goto('/', { waitUntil: 'domcontentloaded', timeout: 60_000 });
  await expect(page.getByRole('button', { name: /Edge Fleet & Telemetry/ })).toBeVisible();
  await expect.poll(() => stateResponses.length).toBeGreaterThan(0);
  const firstState = stateResponses[0] as { nodes: Array<{ name: string }> };
  expect(firstState.nodes.length).toBeGreaterThanOrEqual(3);
  await expect(page.getByText(firstState.nodes[0].name, { exact: true })).toBeVisible();

  await page.getByRole('button', { name: /AI Inference Studio/ }).click();
  await expect(page.getByRole('heading', { name: 'AI Inference Workload Studio' })).toBeVisible();
  await page.locator('select').nth(1).selectOption('resnet18');
  await expect(page.getByRole('heading', { name: 'ResNet-18' })).toBeVisible();
  const deadlineSlider = page.locator('input[type="range"]').nth(0);
  await deadlineSlider.focus();
  await deadlineSlider.press('End');
  await page.getByLabel('Input image (required for real inference)').setInputFiles(sampleImage);

  const submitResponse = page.waitForResponse((response) =>
    response.url().endsWith('/api/orchestrator/tasks/submit') && response.request().method() === 'POST',
  );
  await page.getByRole('button', { name: 'Dispatch Task to Edge Mesh' }).click();
  const submitted = await (await submitResponse).json();
  expect(submitted.task.model_id).toBe('resnet18');
  expect(submitted.decision.action).toMatch(/KEEP|MIGRATE|SWITCH_MODEL|REPLICATE|CLOUD_FALLBACK/);
  await expect(page.getByText(submitted.decision.action, { exact: true })).toBeVisible();
  const taskId = submitted.task.task_id as string;

  await expect.poll(async () => {
    const response = await page.request.get('/api/orchestrator/state');
    const state = await response.json();
    return state.tasks.find((task: { taskId: string }) => task.taskId === taskId)?.status;
  }, { timeout: 90_000 }).toBe('COMPLETED');

  await page.getByRole('button', { name: /Autonomous Recovery Log/ }).click();
  await expect(page.getByRole('heading', { name: 'Autonomous Recovery & Orchestration Audit Trail' })).toBeVisible();
  await expect(page.getByRole('cell', { name: taskId, exact: true })).toBeVisible();

  let benchmarkResponse: Record<string, any> | undefined;
  await page.route('**/api/orchestrator/benchmark', async (route) => {
    const submittedBody = route.request().postDataJSON();
    expect(submittedBody.numTasks).toBe(1);
    const response = await route.fetch();
    benchmarkResponse = await response.json();
    await route.fulfill({ response, body: JSON.stringify(benchmarkResponse) });
  });
  await page.getByRole('button', { name: /Experimental Baselines/ }).click();
  await page.getByRole('button', { name: '1 Task (Smoke)' }).click();
  const benchmarkRequest = page.waitForResponse((response) =>
    response.url().endsWith('/api/orchestrator/benchmark') && response.request().method() === 'POST',
  );
  await page.getByRole('button', { name: 'Run Evaluation Experiment' }).click();
  await expect(page.getByRole('button', { name: 'Running Comparative Suite...' })).toBeVisible();
  await benchmarkRequest;
  await expect(page.getByRole('heading', { name: 'Empirical Performance Comparison Table' })).toBeVisible();
  expect(Object.keys(benchmarkResponse || {})).toEqual(expect.arrayContaining([
    'ROUND_ROBIN', 'LEAST_LOADED', 'FIXED_THRESHOLD', 'PROPOSED_RISK_AWARE',
  ]));
  await expect(page.getByText('1 Tasks / Algo', { exact: false })).toBeVisible();

  await page.unroute('**/api/orchestrator/benchmark');
  await page.route('**/api/orchestrator/benchmark', async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 300));
    await route.fulfill({
      status: 503,
      contentType: 'application/json',
      body: JSON.stringify({ detail: 'E2E controlled API error' }),
    });
  });
  await page.getByRole('button', { name: 'Run Evaluation Experiment' }).click();
  await expect(page.getByRole('button', { name: 'Running Comparative Suite...' })).toBeVisible();
  await expect(page.getByText('E2E controlled API error')).toBeVisible();
});
