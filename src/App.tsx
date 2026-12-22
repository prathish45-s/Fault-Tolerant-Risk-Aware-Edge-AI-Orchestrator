/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useState, useEffect, useCallback } from 'react';
import { Header } from './components/Header';
import { FleetGrid } from './components/FleetGrid';
import { InferenceStudio } from './components/InferenceStudio';
import { DecisionsLog } from './components/DecisionsLog';
import { BenchmarkLab } from './components/BenchmarkLab';
import { GeminiChat } from './components/GeminiChat';
import { ClusterState, BenchmarkMetrics, InferenceTask, OrchestratorDecision } from './types';

const camelize = (value: any): any => {
  if (Array.isArray(value)) return value.map(camelize);
  if (value && typeof value === 'object') {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [
        key.replace(/_([a-z])/g, (_match, letter: string) => letter.toUpperCase()),
        camelize(item),
      ]),
    );
  }
  return value;
};

export default function App() {
  const [clusterState, setClusterState] = useState<ClusterState | null>(null);
  const [activeTab, setActiveTab] = useState<'fleet' | 'inference' | 'decisions' | 'benchmark' | 'gemini'>('fleet');
  const [isAutoRefreshing, setIsAutoRefreshing] = useState<boolean>(true);
  const [errorToast, setErrorToast] = useState<string | null>(null);

  const fetchState = useCallback(async () => {
    try {
      const res = await fetch('/api/orchestrator/state');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: ClusterState = await res.json();
      setClusterState(data);
      setErrorToast(null);
    } catch (e: any) {
      console.warn('Failed to fetch orchestrator state:', e);
      setErrorToast('Connecting to Edge Orchestrator...');
    }
  }, []);

  useEffect(() => {
    fetchState();
    let interval: any = null;
    if (isAutoRefreshing) {
      interval = setInterval(fetchState, 2500);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [fetchState, isAutoRefreshing]);

  const handleInjectFault = async (nodeId: string, faultType: string, params?: Record<string, any>) => {
    try {
      await fetch('/api/orchestrator/fault', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ nodeId, faultType, params })
      });
      await fetchState();
    } catch (e: any) {
      console.error('Fault injection failed:', e);
    }
  };

  const handleRestartNode = async (nodeId: string) => {
    try {
      await fetch('/api/orchestrator/restart-node', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ nodeId })
      });
      await fetchState();
    } catch (e: any) {
      console.error('Restart failed:', e);
    }
  };

  const handleUpdateResources = async (
    nodeId: string,
    params: {
      cpuPercent?: number;
      ramPercent?: number;
      temperatureC?: number;
      batteryPercent?: number;
      networkLatencyMs?: number;
    }
  ) => {
    try {
      await fetch('/api/orchestrator/node-resources', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ nodeId, ...params })
      });
      await fetchState();
    } catch (e: any) {
      console.error('Resource update failed:', e);
    }
  };

  const handleTriggerTaskFailure = async (nodeId: string) => {
    try {
      const res = await fetch('/api/orchestrator/trigger-task-failure', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ nodeId })
      });
      const data = camelize(await res.json());
      if (!res.ok) throw new Error(data.detail || data.error || `Recovery request failed (${res.status})`);
      await fetchState();
      return { ...data, decision: data.decision ?? data.recoveryDecision };
    } catch (e: any) {
      console.error('Task failure trigger failed:', e);
      return null;
    }
  };

  const handleSubmitTask = async (taskParams: {
    deadlineMs: number;
    minAccuracyPct: number;
    modelId: string;
    sampleImageName: string;
    imageBase64: string;
    algorithm: string;
  }): Promise<{ task: InferenceTask; decision: OrchestratorDecision }> => {
    const res = await fetch('/api/orchestrator/tasks/submit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(taskParams)
    });
    const data = camelize(await res.json());
    if (!res.ok) throw new Error(data.detail || data.error || `Task submission failed (${res.status})`);
    await fetchState();
    return data;
  };

  const handleClaimCompletion = async (claimData: {
    taskId: string;
    nodeId: string;
    executionTimeMs: number;
    accuracyPct: number;
    predictedLabel: string;
    confidence: number;
    energyJoules: number;
  }) => {
    const res = await fetch('/api/orchestrator/tasks/claim', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(claimData)
    });
    const data = camelize(await res.json());
    if (!res.ok) throw new Error(data.detail || data.error || `Task result failed (${res.status})`);
    await fetchState();
    return data;
  };

  const handleRunBenchmark = async (numTasks: number): Promise<Record<string, BenchmarkMetrics>> => {
    const res = await fetch('/api/orchestrator/benchmark', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ numTasks })
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || data.error || `Benchmark request failed (${res.status})`);
    }
    await fetchState();
    return data;
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col font-sans">
      <Header
        clusterState={clusterState}
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        onRefresh={fetchState}
        isAutoRefreshing={isAutoRefreshing}
        setIsAutoRefreshing={setIsAutoRefreshing}
      />

      {errorToast && (
        <div className="bg-amber-500/10 border-b border-amber-500/20 px-4 py-2 text-center text-xs text-amber-300">
          {errorToast}
        </div>
      )}

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6">
        {activeTab === 'fleet' && clusterState && (
          <FleetGrid
            nodes={clusterState.nodes}
            cloudWorker={clusterState.cloudWorker}
            summary={clusterState.summary}
            onInjectFault={handleInjectFault}
            onRestartNode={handleRestartNode}
            onUpdateResources={handleUpdateResources}
            onTriggerTaskFailure={handleTriggerTaskFailure}
          />
        )}

        {activeTab === 'inference' && clusterState && (
          <InferenceStudio
            ddqnAvailable={clusterState.schedulingAlgorithms?.includes('RISK_AWARE_DDQN')}
            models={clusterState.models}
            nodes={clusterState.nodes}
            onSubmitTask={handleSubmitTask}
            onClaimCompletion={handleClaimCompletion}
          />
        )}

        {activeTab === 'decisions' && clusterState && (
          <DecisionsLog decisions={clusterState.decisions} tasks={clusterState.tasks} />
        )}

        {activeTab === 'benchmark' && (
          <BenchmarkLab onRunBenchmark={handleRunBenchmark} />
        )}

        {activeTab === 'gemini' && (
          <GeminiChat clusterState={clusterState} />
        )}

        {/* Fallback skeleton while loading initial state */}
        {!clusterState && (
          <div className="flex items-center justify-center py-20 text-slate-500 text-sm">
            <div className="animate-spin h-6 w-6 border-2 border-emerald-500 border-t-transparent rounded-full mr-3"></div>
            Connecting to Fault-Tolerant Edge Orchestrator Mesh...
          </div>
        )}
      </main>

      <footer className="border-t border-slate-900 bg-slate-950/80 py-4 px-4 text-center text-[11px] text-slate-500">
        Fault-Tolerant Risk-Aware Edge-AI Orchestrator &bull; Continuous Autonomous Inference Research Prototype &bull; Multi-Action Decision Engine
      </footer>
    </div>
  );
}
