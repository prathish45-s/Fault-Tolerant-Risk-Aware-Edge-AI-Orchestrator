import React, { useState } from 'react';
import { 
  Server, 
  Cpu, 
  HardDrive, 
  Thermometer, 
  BatteryCharging, 
  Wifi, 
  Layers, 
  AlertOctagon, 
  Flame, 
  RotateCcw, 
  PowerOff, 
  Sparkles, 
  ShieldCheck, 
  ShieldAlert, 
  Clock, 
  ChevronDown, 
  ChevronUp,
  Cloud,
  Sliders,
  ZapOff
} from 'lucide-react';
import { EdgeNodeTelemetry, RiskCategory, ClusterState } from '../types';

interface FleetGridProps {
  nodes: EdgeNodeTelemetry[];
  cloudWorker: EdgeNodeTelemetry | null;
  summary?: ClusterState['summary'];
  onInjectFault: (nodeId: string, faultType: string, params?: Record<string, any>) => Promise<void>;
  onRestartNode: (nodeId: string) => Promise<void>;
  onUpdateResources?: (
    nodeId: string,
    params: {
      cpuPercent?: number;
      ramPercent?: number;
      temperatureC?: number;
      batteryPercent?: number;
      networkLatencyMs?: number;
    }
  ) => Promise<void>;
  onTriggerTaskFailure?: (nodeId: string) => Promise<any>;
}

export const FleetGrid: React.FC<FleetGridProps> = ({
  nodes,
  cloudWorker,
  summary,
  onInjectFault,
  onRestartNode,
  onUpdateResources,
  onTriggerTaskFailure
}) => {
  const [expandedFactors, setExpandedFactors] = useState<Record<string, boolean>>({});
  const [expandedSliders, setExpandedSliders] = useState<Record<string, boolean>>({});
  const [loadingNode, setLoadingNode] = useState<string | null>(null);
  const [recoveryAlert, setRecoveryAlert] = useState<string | null>(null);

  const toggleFactors = (id: string) => {
    setExpandedFactors((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const toggleSliders = (id: string) => {
    setExpandedSliders((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const handleAction = async (nodeId: string, actionFn: () => Promise<void>) => {
    setLoadingNode(nodeId);
    try {
      await actionFn();
    } finally {
      setLoadingNode(null);
    }
  };

  const getRiskBadge = (category: RiskCategory, score: number) => {
    switch (category) {
      case 'LOW':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
            LOW ({score.toFixed(2)})
          </span>
        );
      case 'MEDIUM':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20">
            <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
            MEDIUM ({score.toFixed(2)})
          </span>
        );
      case 'HIGH':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-orange-500/10 text-orange-400 border border-orange-500/20 animate-pulse">
            <AlertOctagon className="h-3.5 w-3.5 text-orange-400" />
            HIGH ({score.toFixed(2)})
          </span>
        );
      case 'CRITICAL':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs font-semibold bg-rose-500/20 text-rose-300 border border-rose-500/30 animate-pulse">
            <Flame className="h-3.5 w-3.5 text-rose-400" />
            CRITICAL ({score.toFixed(2)})
          </span>
        );
    }
  };

  return (
    <div className="space-y-6">
      {/* 7 Top-Level Real-Time Telemetry KPIs */}
      {summary && (
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">1. Total Devices</div>
            <div className="text-lg font-bold text-white font-mono mt-0.5">{summary.totalNodes}</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">2. Healthy Nodes</div>
            <div className="text-lg font-bold text-emerald-400 font-mono mt-0.5">{summary.healthyNodes}</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">3. Overloaded</div>
            <div className="text-lg font-bold text-amber-400 font-mono mt-0.5">{summary.overloadedNodes}</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">4. Failed Nodes</div>
            <div className="text-lg font-bold text-rose-400 font-mono mt-0.5">{summary.failedNodes}</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">5. Active Tasks</div>
            <div className="text-lg font-bold text-cyan-400 font-mono mt-0.5">{summary.activeTasks}</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">6. Completed</div>
            <div className="text-lg font-bold text-emerald-400 font-mono mt-0.5">{summary.completedTasks}</div>
          </div>
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3">
            <div className="text-[10px] font-mono uppercase text-slate-400">7. Failed Tasks</div>
            <div className="text-lg font-bold text-rose-400 font-mono mt-0.5">{summary.failedTasks}</div>
          </div>
        </div>
      )}

      {recoveryAlert && (
        <div className="bg-emerald-950/50 border border-emerald-500/40 rounded-xl p-3.5 text-xs text-emerald-200 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-emerald-400 flex-shrink-0" />
            <span>{recoveryAlert}</span>
          </div>
          <button
            onClick={() => setRecoveryAlert(null)}
            className="text-[11px] font-mono text-slate-400 hover:text-white px-2 py-0.5 rounded bg-slate-900"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Banner */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Server className="h-4 w-4 text-emerald-400" />
            Active Edge Device Fleet
          </h2>
          <p className="text-xs text-slate-400">
            Continuously monitored nodes reporting independent telemetry. Use chaos controls or resource sliders below to test autonomous recovery actions.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span className="inline-block w-2.5 h-2.5 rounded-full bg-emerald-500"></span> Online
          <span className="inline-block w-2.5 h-2.5 rounded-full bg-amber-500 ml-2"></span> Stressed
          <span className="inline-block w-2.5 h-2.5 rounded-full bg-rose-500 ml-2"></span> Offline
        </div>
      </div>

      {/* Grid of 3 Edge Nodes */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
        {nodes.map((node) => {
          const isStressed = node.cpuPercent >= 80 || node.ramPercent >= 85 || !node.isAvailable;
          const isOffline = !node.isAvailable;
          const isLoading = loadingNode === node.nodeId;

          return (
            <div
              key={node.nodeId}
              className={`rounded-2xl border transition-all duration-300 bg-slate-900/80 backdrop-blur flex flex-col justify-between ${
                isOffline
                  ? 'border-rose-800/60 shadow-lg shadow-rose-950/30 ring-1 ring-rose-500/30'
                  : isStressed
                  ? 'border-amber-800/60 shadow-lg shadow-amber-950/20 ring-1 ring-amber-500/20'
                  : 'border-slate-800 hover:border-slate-700 shadow-md'
              }`}
            >
              {/* Header */}
              <div className="p-5 border-b border-slate-800/80">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="font-semibold text-white text-sm">{node.name}</h3>
                    </div>
                    <div className="flex items-center gap-2 mt-1">
                      <span className="text-[11px] font-mono uppercase px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                        {node.tier} TIER
                      </span>
                      <span className="text-xs text-slate-400 font-mono">
                        {node.nodeId}
                      </span>
                    </div>
                  </div>
                  <div>
                    {getRiskBadge(node.riskCategory, node.riskScore)}
                  </div>
                </div>

                {node.injectedFault && (
                  <div className="mt-3 px-2.5 py-1.5 rounded-lg bg-rose-500/10 border border-rose-500/20 text-rose-300 text-xs flex items-center gap-2">
                    <Flame className="h-3.5 w-3.5 text-rose-400 flex-shrink-0" />
                    <span className="font-mono">Fault Injected: {node.injectedFault}</span>
                  </div>
                )}
              </div>

              {/* Telemetry Body */}
              <div className="p-5 space-y-4 text-xs">
                {/* CPU Bar */}
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-slate-400 flex items-center gap-1.5">
                      <Cpu className="h-3.5 w-3.5 text-teal-400" />
                      CPU Load
                      {node.cpuTrend !== 0 && (
                        <span className={`text-[10px] font-mono ${node.cpuTrend > 0 ? 'text-amber-400' : 'text-emerald-400'}`}>
                          ({node.cpuTrend > 0 ? `+${node.cpuTrend.toFixed(1)}%` : `${node.cpuTrend.toFixed(1)}%`})
                        </span>
                      )}
                    </span>
                    <span className="font-mono font-medium text-white">{node.cpuPercent.toFixed(1)}%</span>
                  </div>
                  <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className={`h-full transition-all duration-500 ${
                        node.cpuPercent >= 85
                          ? 'bg-rose-500'
                          : node.cpuPercent >= 70
                          ? 'bg-amber-500'
                          : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.min(100, node.cpuPercent)}%` }}
                    ></div>
                  </div>
                </div>

                {/* RAM Bar */}
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-slate-400 flex items-center gap-1.5">
                      <HardDrive className="h-3.5 w-3.5 text-indigo-400" />
                      Memory (RAM)
                    </span>
                    <span className="font-mono font-medium text-white">
                      {node.ramUsedMb.toFixed(0)} / {node.ramTotalMb.toFixed(0)} MB ({node.ramPercent.toFixed(1)}%)
                    </span>
                  </div>
                  <div className="h-2 w-full bg-slate-800 rounded-full overflow-hidden">
                    <div
                      className={`h-full transition-all duration-500 ${
                        node.ramPercent >= 85
                          ? 'bg-rose-500'
                          : node.ramPercent >= 70
                          ? 'bg-amber-500'
                          : 'bg-indigo-500'
                      }`}
                      style={{ width: `${Math.min(100, node.ramPercent)}%` }}
                    ></div>
                  </div>
                </div>

                {/* Grid of Micro Metrics: Temp, Battery, Latency, Queue */}
                <div className="grid grid-cols-2 gap-2.5 pt-1">
                  {/* Temp */}
                  <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-2.5">
                    <div className="flex items-center justify-between text-slate-400 mb-1">
                      <span className="flex items-center gap-1">
                        <Thermometer className="h-3.5 w-3.5 text-amber-400" />
                        Thermal
                      </span>
                      <span className="text-[10px] text-slate-500">Simulated</span>
                    </div>
                    <div className={`font-mono text-sm font-semibold ${node.temperatureC >= 75 ? 'text-rose-400' : 'text-slate-200'}`}>
                      {node.temperatureC.toFixed(1)} °C
                    </div>
                  </div>

                  {/* Battery */}
                  <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-2.5">
                    <div className="flex items-center justify-between text-slate-400 mb-1">
                      <span className="flex items-center gap-1">
                        <BatteryCharging className="h-3.5 w-3.5 text-emerald-400" />
                        Battery
                      </span>
                      <span className="text-[10px] text-slate-500">
                        {node.isBatterySimulated ? 'Simulated' : 'Mains AC'}
                      </span>
                    </div>
                    <div className={`font-mono text-sm font-semibold ${node.batteryPercent <= 20 ? 'text-rose-400' : 'text-slate-200'}`}>
                      {node.batteryPercent.toFixed(1)}%
                    </div>
                  </div>

                  {/* Latency */}
                  <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-2.5">
                    <div className="flex items-center justify-between text-slate-400 mb-1">
                      <span className="flex items-center gap-1">
                        <Wifi className="h-3.5 w-3.5 text-cyan-400" />
                        Latency
                      </span>
                    </div>
                    <div className={`font-mono text-sm font-semibold ${node.networkLatencyMs >= 150 ? 'text-amber-400' : 'text-slate-200'}`}>
                      {node.networkLatencyMs.toFixed(1)} ms
                    </div>
                  </div>

                  {/* Queue */}
                  <div className="bg-slate-950/60 border border-slate-800/80 rounded-xl p-2.5">
                    <div className="flex items-center justify-between text-slate-400 mb-1">
                      <span className="flex items-center gap-1">
                        <Layers className="h-3.5 w-3.5 text-purple-400" />
                        Queue
                      </span>
                    </div>
                    <div className="font-mono text-sm font-semibold text-slate-200">
                      {node.queueLength} tasks waiting
                    </div>
                  </div>
                </div>

                {/* Contributing Risk Factors & Resource Sliders Accordions */}
                <div className="pt-2 border-t border-slate-800/80 space-y-2">
                  <button
                    onClick={() => toggleFactors(node.nodeId)}
                    className="w-full flex items-center justify-between text-slate-400 hover:text-slate-200 text-[11px] font-medium"
                  >
                    <span>Risk Factors ({node.contributingFactors?.length || 0})</span>
                    {expandedFactors[node.nodeId] ? (
                      <ChevronUp className="h-3 w-3" />
                    ) : (
                      <ChevronDown className="h-3 w-3" />
                    )}
                  </button>

                  {expandedFactors[node.nodeId] && (
                    <div className="p-2.5 rounded-lg bg-slate-950/80 border border-slate-800 space-y-1">
                      {node.contributingFactors?.map((f, i) => (
                        <div key={i} className="text-[11px] text-slate-300 flex items-start gap-1.5">
                          <span className="text-emerald-400 font-bold">•</span>
                          <span>{f}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* Interactive Resource Level Sliders */}
                  {onUpdateResources && (
                    <div>
                      <button
                        onClick={() => toggleSliders(node.nodeId)}
                        className="w-full flex items-center justify-between text-teal-400 hover:text-teal-300 text-[11px] font-medium pt-1"
                      >
                        <span className="flex items-center gap-1">
                          <Sliders className="h-3 w-3" />
                          Change Simulated Resource Levels
                        </span>
                        {expandedSliders[node.nodeId] ? (
                          <ChevronUp className="h-3 w-3" />
                        ) : (
                          <ChevronDown className="h-3 w-3" />
                        )}
                      </button>

                      {expandedSliders[node.nodeId] && (
                        <div className="mt-2 p-3 rounded-lg bg-slate-950/90 border border-slate-800 space-y-2.5 text-[11px]">
                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Simulated CPU %</span>
                              <span className="font-mono text-white">{node.cpuPercent.toFixed(0)}%</span>
                            </div>
                            <input
                              type="range"
                              min="5"
                              max="100"
                              value={Math.round(node.cpuPercent)}
                              onChange={(e) =>
                                onUpdateResources(node.nodeId, { cpuPercent: Number(e.target.value) })
                              }
                              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer accent-emerald-500"
                            />
                          </div>

                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Simulated RAM %</span>
                              <span className="font-mono text-white">{node.ramPercent.toFixed(0)}%</span>
                            </div>
                            <input
                              type="range"
                              min="10"
                              max="99"
                              value={Math.round(node.ramPercent)}
                              onChange={(e) =>
                                onUpdateResources(node.nodeId, { ramPercent: Number(e.target.value) })
                              }
                              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer accent-indigo-500"
                            />
                          </div>

                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Simulated Temp (°C)</span>
                              <span className="font-mono text-white">{node.temperatureC.toFixed(0)}°C</span>
                            </div>
                            <input
                              type="range"
                              min="30"
                              max="95"
                              value={Math.round(node.temperatureC)}
                              onChange={(e) =>
                                onUpdateResources(node.nodeId, { temperatureC: Number(e.target.value) })
                              }
                              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer accent-amber-500"
                            />
                          </div>

                          <div>
                            <div className="flex justify-between text-slate-400 mb-0.5">
                              <span>Network Latency (ms)</span>
                              <span className="font-mono text-white">{node.networkLatencyMs.toFixed(0)} ms</span>
                            </div>
                            <input
                              type="range"
                              min="5"
                              max="500"
                              step="5"
                              value={Math.round(node.networkLatencyMs)}
                              onChange={(e) =>
                                onUpdateResources(node.nodeId, { networkLatencyMs: Number(e.target.value) })
                              }
                              className="w-full h-1.5 bg-slate-800 rounded-lg cursor-pointer accent-cyan-500"
                            />
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>

              {/* Chaos Testing & Interactive Controls */}
              <div className="p-4 bg-slate-950/70 border-t border-slate-800/80 rounded-b-2xl">
                <div className="text-[11px] font-semibold text-slate-400 mb-2 flex items-center justify-between">
                  <span>Chaos Fault Injection</span>
                  {isLoading && <span className="text-emerald-400 animate-pulse text-[10px]">Applying...</span>}
                </div>

                <div className="grid grid-cols-3 gap-1.5 mb-1.5">
                  <button
                    disabled={isLoading}
                    onClick={() => handleAction(node.nodeId, () => onInjectFault(node.nodeId, 'cpu_overload', { cpuPercent: 96.0 }))}
                    className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-amber-300 text-[11px] font-medium border border-slate-700/80 flex items-center justify-center gap-1 transition-colors"
                    title="Simulate 96% CPU spike"
                  >
                    <Flame className="h-3 w-3 text-amber-400" />
                    CPU 96%
                  </button>

                  <button
                    disabled={isLoading}
                    onClick={() => handleAction(node.nodeId, () => onInjectFault(node.nodeId, 'ram_overload', { ramPercent: 94.0 }))}
                    className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-indigo-300 text-[11px] font-medium border border-slate-700/80 flex items-center justify-center gap-1 transition-colors"
                    title="Simulate RAM saturation"
                  >
                    <HardDrive className="h-3 w-3 text-indigo-400" />
                    RAM 94%
                  </button>

                  <button
                    disabled={isLoading}
                    onClick={() => handleAction(node.nodeId, () => onInjectFault(node.nodeId, 'network_failure', { latencyMs: 450.0 }))}
                    className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-cyan-300 text-[11px] font-medium border border-slate-700/80 flex items-center justify-center gap-1 transition-colors"
                    title="Simulate 450ms network latency jitter"
                  >
                    <Wifi className="h-3 w-3 text-cyan-400" />
                    Net 450ms
                  </button>
                </div>

                <div className="grid grid-cols-3 gap-1.5">
                  {node.isAvailable ? (
                    <button
                      disabled={isLoading}
                      onClick={() => handleAction(node.nodeId, () => onInjectFault(node.nodeId, 'stop_node'))}
                      className="px-2 py-1.5 rounded bg-rose-950/40 hover:bg-rose-900/60 text-rose-300 text-[11px] font-medium border border-rose-800/50 flex items-center justify-center gap-1 transition-colors"
                    >
                      <PowerOff className="h-3 w-3 text-rose-400" />
                      Stop Node
                    </button>
                  ) : (
                    <button
                      disabled={isLoading}
                      onClick={() => handleAction(node.nodeId, () => onRestartNode(node.nodeId))}
                      className="px-2 py-1.5 rounded bg-emerald-950/40 hover:bg-emerald-900/60 text-emerald-300 text-[11px] font-medium border border-emerald-800/50 flex items-center justify-center gap-1 transition-colors"
                    >
                      <RotateCcw className="h-3 w-3 text-emerald-400" />
                      Restart
                    </button>
                  )}

                  {onTriggerTaskFailure && (
                    <button
                      disabled={isLoading}
                      onClick={() =>
                        handleAction(node.nodeId, async () => {
                          const res = await onTriggerTaskFailure(node.nodeId);
                          if (res?.decision) {
                            setRecoveryAlert(
                              `Task ${res.task.taskId} failed on ${node.nodeId} -> Autonomous Recovery Action: ${res.decision.action} to ${res.decision.targetNodeId} (${res.decision.selectedModelId})`
                            );
                          }
                        })
                      }
                      className="px-2 py-1.5 rounded bg-orange-950/40 hover:bg-orange-900/60 text-orange-300 text-[11px] font-medium border border-orange-800/50 flex items-center justify-center gap-1 transition-colors"
                      title="Trigger runtime task failure and test automatic retry + migration"
                    >
                      <ZapOff className="h-3 w-3 text-orange-400" />
                      Fail Task
                    </button>
                  )}

                  <button
                    disabled={isLoading}
                    onClick={() => handleAction(node.nodeId, () => onInjectFault(node.nodeId, 'clear'))}
                    className="px-2 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 text-[11px] font-medium border border-slate-700/80 flex items-center justify-center gap-1 transition-colors"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Clear
                  </button>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Cloud Fallback Worker Card */}
      <div className="bg-gradient-to-r from-slate-900 via-slate-900/90 to-blue-950/40 border border-blue-900/40 rounded-2xl p-5 shadow-lg">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-blue-500/20 border border-blue-500/30 flex items-center justify-center">
              <Cloud className="h-5 w-5 text-blue-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h3 className="font-semibold text-white text-sm">{cloudWorker?.name || 'Cloud worker not registered'}</h3>
                <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-blue-500/10 text-blue-300 border border-blue-500/20">
                  REMOTE SLA BACKSTOP
                </span>
              </div>
              <p className="text-xs text-slate-400">
                {cloudWorker ? `Live agent telemetry · ${cloudWorker.gpuAvailable ? 'GPU available' : 'GPU unavailable'} · ${cloudWorker.isAvailable ? 'available' : 'unavailable'}` : 'Waiting for live cloud-worker registration'}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4 text-xs font-mono">
            <div className="bg-slate-950/80 px-3 py-1.5 rounded-lg border border-slate-800">
              <span className="text-slate-400">RTT Latency: </span>
              <span className="text-blue-300 font-semibold">{cloudWorker ? `${cloudWorker.networkLatencyMs.toFixed(0)} ms` : '—'}</span>
            </div>
            <div className="bg-slate-950/80 px-3 py-1.5 rounded-lg border border-slate-800">
              <span className="text-slate-400">Cost/Task: </span>
              <span className="text-emerald-400 font-semibold">Not measured</span>
            </div>
            <div className="bg-slate-950/80 px-3 py-1.5 rounded-lg border border-slate-800">
              <span className="text-slate-400">Risk: </span>
              <span className="text-emerald-400 font-semibold">{cloudWorker ? `${cloudWorker.riskScore.toFixed(2)} (${cloudWorker.riskCategory})` : '—'}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
