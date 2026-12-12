import React, { useState } from 'react';
import { 
  BarChart3, 
  Play, 
  CheckCircle2, 
  AlertTriangle, 
  Zap, 
  Download, 
  TrendingUp, 
  ShieldCheck, 
  Layers,
  Sparkles,
  Info,
  Clock
} from 'lucide-react';
import { BenchmarkMetrics } from '../types';

interface BenchmarkLabProps {
  onRunBenchmark: (numTasks: number) => Promise<Record<string, BenchmarkMetrics>>;
}

export const BenchmarkLab: React.FC<BenchmarkLabProps> = ({ onRunBenchmark }) => {
  const [numTasks, setNumTasks] = useState<number>(30);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [results, setResults] = useState<Record<string, BenchmarkMetrics> | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setIsRunning(true);
    setError(null);
    try {
      const data = await onRunBenchmark(numTasks);
      setResults(data);
    } catch (cause) {
      setResults(null);
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setIsRunning(false);
    }
  };

  const downloadJson = () => {
    if (!results) return;
    const blob = new Blob([JSON.stringify(results, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `benchmark_evaluation_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const algorithmNames: Record<string, string> = {
    ROUND_ROBIN: '1. Round Robin',
    LEAST_LOADED: '2. Least Loaded',
    FIXED_THRESHOLD: '3. Fixed Threshold',
    PROPOSED_RISK_AWARE: '4. Proposed Risk-Aware Multi-Action'
  };

  return (
    <div className="space-y-6">
      {/* Intro Header */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 flex flex-col md:flex-row items-start md:items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-emerald-400" />
            Experimental Baseline Evaluation Lab
          </h2>
          <p className="text-xs text-slate-400">
            Run a bounded normal-operation inference smoke check across four schedulers. Fault-injection experiments are separate.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {results && (
            <button
              onClick={downloadJson}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 flex items-center gap-1.5 transition-colors"
            >
              <Download className="h-3.5 w-3.5" />
              Export JSON
            </button>
          )}
        </div>
      </div>

      {/* Control Card */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <label className="block text-xs font-medium text-slate-300 mb-1">
            Workload Batch Size (Tasks per Algorithm)
          </label>
          <div className="flex items-center gap-2">
            {[1, 20, 30, 50].map((count) => (
              <button
                key={count}
                onClick={() => setNumTasks(count)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono font-medium transition-colors ${
                  numTasks === count
                    ? 'bg-emerald-600 text-white font-bold'
                    : 'bg-slate-800 text-slate-400 hover:text-white'
                }`}
              >
                {count === 1 ? '1 Task (Smoke)' : `${count} Tasks`}
              </button>
            ))}
          </div>
          <p className="text-[11px] text-slate-400 mt-1.5">
            Runs real image inference for each scheduler in normal operation. CPU, RAM, energy, and recovery metrics show N/A when not measured.
          </p>
        </div>

        <button
          disabled={isRunning}
          onClick={handleRun}
          className="w-full sm:w-auto px-5 py-2.5 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-slate-950 font-bold text-xs shadow-lg shadow-emerald-950/40 flex items-center justify-center gap-2 transition-all disabled:opacity-50"
        >
          {isRunning ? (
            <>
              <Zap className="h-4 w-4 animate-spin" />
              Running Comparative Suite...
            </>
          ) : (
            <>
              <Play className="h-4 w-4 fill-slate-950" />
              Run Evaluation Experiment
            </>
          )}
        </button>
      </div>

      {/* Results Comparison Table & Visual Bars */}
      {results ? (
        <div className="space-y-6">
          {/* Metrics Table */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-2xl overflow-hidden shadow-sm">
            <div className="p-4 border-b border-slate-800 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                <TrendingUp className="h-4 w-4 text-emerald-400" />
                Empirical Performance Comparison Table
              </h3>
              <span className="text-[11px] font-mono text-slate-400">
                Evaluation Batch: {numTasks} Tasks / Algo
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs font-mono">
                <thead className="bg-slate-950/70 text-slate-400 uppercase text-[10px] border-b border-slate-800">
                  <tr>
                    <th className="py-3 px-4">Algorithm</th>
                    <th className="py-3 px-2.5 text-center">Comp %</th>
                    <th className="py-3 px-2.5 text-center">Fail %</th>
                    <th className="py-3 px-2.5 text-center">SLA Viol %</th>
                    <th className="py-3 px-2.5 text-center">Avg E2E Latency</th>
                    <th className="py-3 px-2.5 text-center">Avg CPU/RAM</th>
                    <th className="py-3 px-2.5 text-center">Throughput</th>
                    <th className="py-3 px-2.5 text-center">Rec Time</th>
                    <th className="py-3 px-2.5 text-center">Unnec Mig</th>
                    <th className="py-3 px-2.5 text-center">Succ Recov</th>
                    <th className="py-3 px-3 text-center">Energy</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {Object.entries(results).map(([algoKey, m]) => {
                    const isProposed = algoKey === 'PROPOSED_RISK_AWARE';
                    return (
                      <tr
                        key={algoKey}
                        className={`transition-colors ${
                          isProposed
                            ? 'bg-emerald-950/20 font-semibold text-emerald-300'
                            : 'hover:bg-slate-800/40 text-slate-300'
                        }`}
                      >
                        <td className="py-3.5 px-4 font-sans font-medium flex items-center gap-2 whitespace-nowrap">
                          {algorithmNames[algoKey] || algoKey}
                          {isProposed && (
                            <span className="px-1.5 py-0.5 rounded text-[9px] bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
                              PROPOSED
                            </span>
                          )}
                        </td>
                        <td className="py-3.5 px-2.5 text-center">
                          <span className={`px-2 py-0.5 rounded text-[11px] ${
                            m.completionRatePct >= 95 ? 'text-emerald-400' : 'text-amber-400'
                          }`}>
                            {m.completionRatePct.toFixed(1)}%
                          </span>
                        </td>
                        <td className="py-3.5 px-2.5 text-center text-slate-400">
                          {(m.failureRatePct ?? ((m.failed / m.totalTasks) * 100)).toFixed(1)}% ({m.failed})
                        </td>
                        <td className="py-3.5 px-2.5 text-center">
                          <span className={m.slaViolationRatePct === 0 ? 'text-emerald-400' : 'text-rose-400 font-bold'}>
                            {m.slaViolationRatePct.toFixed(1)}%
                          </span>
                        </td>
                        <td className="py-3.5 px-2.5 text-center">
                          {m.avgLatencyMs == null ? 'N/A' : `${m.avgLatencyMs.toFixed(1)} ms`}
                        </td>
                        <td className="py-3.5 px-2.5 text-center text-slate-400">
                          {m.avgCpuPct == null || m.avgRamPct == null
                            ? 'N/A'
                            : `${m.avgCpuPct.toFixed(0)}% / ${m.avgRamPct.toFixed(0)}%`}
                        </td>
                        <td className="py-3.5 px-2.5 text-center text-teal-400">
                          {m.throughputTasksPerSec == null ? 'N/A' : `${m.throughputTasksPerSec.toFixed(1)} /s`}
                        </td>
                        <td className="py-3.5 px-2.5 text-center text-slate-300">
                          {m.avgRecoveryTimeMs == null ? 'N/A' : `${m.avgRecoveryTimeMs.toFixed(1)} ms`}
                        </td>
                        <td className="py-3.5 px-2.5 text-center text-amber-400">
                          {m.unnecessaryMigrations == null ? 'N/A' : m.unnecessaryMigrations}
                        </td>
                        <td className="py-3.5 px-2.5 text-center">
                          <span className="font-bold text-cyan-400">
                            {m.successfulRecoveries ?? m.migrationsOrRecoveries}
                          </span>
                        </td>
                        <td className="py-3.5 px-3 text-center text-slate-400">
                          {m.avgEnergyJoules == null ? 'N/A' : `${m.avgEnergyJoules.toFixed(3)} J`}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Graphical Comparison Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
            {/* Latency Comparison Card */}
            <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm space-y-4">
              <h4 className="text-xs font-semibold text-white flex items-center justify-between">
                <span>Average Inference Latency (ms) - Lower is Better</span>
                <Clock className="h-3.5 w-3.5 text-amber-400" />
              </h4>

              <div className="space-y-3">
                {Object.entries(results).map(([algoKey, m]) => {
                  const isProposed = algoKey === 'PROPOSED_RISK_AWARE';
                  const maxLat = Math.max(...Object.values(results).map((r) => r.avgLatencyMs ?? 0), 1);
                  const pct = Math.min(100, ((m.avgLatencyMs ?? 0) / maxLat) * 100);

                  return (
                    <div key={algoKey} className="text-xs">
                      <div className="flex justify-between mb-1">
                        <span className={`text-[11px] font-medium ${isProposed ? 'text-emerald-400 font-bold' : 'text-slate-300'}`}>
                          {algorithmNames[algoKey] || algoKey}
                        </span>
                        <span className="font-mono text-white">{m.avgLatencyMs == null ? 'N/A' : `${m.avgLatencyMs.toFixed(1)} ms`}</span>
                      </div>
                      <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${
                            isProposed ? 'bg-emerald-500' : 'bg-slate-500'
                          }`}
                          style={{ width: `${pct}%` }}
                        ></div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* SLA Violation Rate Card */}
            <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm space-y-4">
              <h4 className="text-xs font-semibold text-white flex items-center justify-between">
                <span>SLA Deadline Violation Rate (%) - Lower is Better</span>
                <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
              </h4>

              <div className="space-y-3">
                {Object.entries(results).map(([algoKey, m]) => {
                  const isProposed = algoKey === 'PROPOSED_RISK_AWARE';
                  const pct = Math.max(2, Math.min(100, m.slaViolationRatePct));

                  return (
                    <div key={algoKey} className="text-xs">
                      <div className="flex justify-between mb-1">
                        <span className={`text-[11px] font-medium ${isProposed ? 'text-emerald-400 font-bold' : 'text-slate-300'}`}>
                          {algorithmNames[algoKey] || algoKey}
                        </span>
                        <span className={`font-mono ${m.slaViolationRatePct > 0 ? 'text-rose-400 font-bold' : 'text-emerald-400'}`}>
                          {m.slaViolationRatePct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${
                            m.slaViolationRatePct > 0 ? 'bg-rose-500' : 'bg-emerald-500'
                          }`}
                          style={{ width: `${pct}%` }}
                        ></div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      ) : error ? (
        <div role="alert" className="bg-rose-500/10 border border-rose-500/30 rounded-xl p-4 text-sm text-rose-200">
          Measured benchmark failed: {error}
        </div>
      ) : (
        <div className="bg-slate-900/40 border border-dashed border-slate-800 rounded-2xl p-10 text-center text-xs text-slate-500">
          <BarChart3 className="h-10 w-10 text-slate-700 mx-auto mb-2" />
          Click "Run Evaluation Experiment" to launch the automated benchmark comparing Round Robin, Least Loaded, Fixed Threshold, and Proposed Risk-Aware Multi-Action Orchestration.
        </div>
      )}
    </div>
  );
};
