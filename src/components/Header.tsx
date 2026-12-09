import React from 'react';
import { 
  Cpu, 
  Activity, 
  ShieldAlert, 
  CheckCircle2, 
  AlertTriangle, 
  Server, 
  Cloud, 
  Bot, 
  BarChart3, 
  Zap,
  ListRestart
} from 'lucide-react';
import { ClusterState } from '../types';

interface HeaderProps {
  clusterState: ClusterState | null;
  activeTab: 'fleet' | 'inference' | 'decisions' | 'benchmark' | 'gemini';
  setActiveTab: (tab: 'fleet' | 'inference' | 'decisions' | 'benchmark' | 'gemini') => void;
  onRefresh: () => void;
  isAutoRefreshing: boolean;
  setIsAutoRefreshing: (val: boolean) => void;
}

export const Header: React.FC<HeaderProps> = ({
  clusterState,
  activeTab,
  setActiveTab,
  onRefresh,
  isAutoRefreshing,
  setIsAutoRefreshing
}) => {
  const summary = clusterState?.summary;

  return (
    <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur-md sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          
          {/* Logo & Title */}
          <div className="flex items-center gap-3">
            <div className="h-10 w-10 rounded-xl bg-gradient-to-tr from-emerald-600 via-teal-500 to-cyan-400 flex items-center justify-center shadow-lg shadow-emerald-500/20 ring-1 ring-emerald-400/30">
              <Zap className="h-5 w-5 text-slate-950 font-bold" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-lg font-bold tracking-tight text-white flex items-center gap-2">
                  Fault-Tolerant Edge-AI Orchestrator
                </h1>
                <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  Autonomous Mesh v2.4
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Continuous inference across resource-constrained nodes with proactive failure prediction & recovery
              </p>
            </div>
          </div>

          {/* Quick Stats & Live Poller */}
          <div className="flex items-center gap-2.5 flex-wrap">
            <div className="flex items-center gap-1.5 bg-slate-950/70 border border-slate-800 rounded-lg px-3 py-1.5 text-xs">
              <span className="flex h-2 w-2 relative">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
              </span>
              <span className="text-slate-400">Devices:</span>
              <span className="font-semibold text-white">{summary?.totalNodes ?? 3}</span>
              <span className="text-slate-600">|</span>
              <span className="text-emerald-400 font-medium">{summary?.healthyNodes ?? 3} OK</span>
              {summary && summary.overloadedNodes > 0 && (
                <span className="text-amber-400 font-medium">({summary.overloadedNodes} Stressed)</span>
              )}
              {summary && summary.failedNodes > 0 && (
                <span className="text-rose-400 font-medium">({summary.failedNodes} Down)</span>
              )}
            </div>

            <button
              onClick={() => setIsAutoRefreshing(!isAutoRefreshing)}
              aria-label={isAutoRefreshing ? "Pause live auto telemetry refresh" : "Resume live auto telemetry refresh"}
              className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition-colors ${
                isAutoRefreshing
                  ? 'bg-emerald-950/40 border-emerald-800/50 text-emerald-300 hover:bg-emerald-900/50'
                  : 'bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700'
              }`}
            >
              <Activity className={`h-3.5 w-3.5 ${isAutoRefreshing ? 'animate-pulse text-emerald-400' : 'text-slate-400'}`} />
              {isAutoRefreshing ? 'Live Stream' : 'Paused'}
            </button>

            <button
              onClick={onRefresh}
              aria-label="Refresh telemetry manually"
              className="p-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors"
              title="Manual refresh"
            >
              <ListRestart className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav aria-label="Dashboard views" className="flex items-center gap-1.5 mt-3 pt-2 border-t border-slate-800/70 overflow-x-auto">
          <button
            onClick={() => setActiveTab('fleet')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-2 transition-all ${
              activeTab === 'fleet'
                ? 'bg-emerald-600 text-white shadow-sm shadow-emerald-600/30 font-semibold'
                : 'text-slate-300 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <Server className="h-3.5 w-3.5" />
            Edge Fleet & Telemetry
            {summary && summary.failedNodes > 0 && (
              <span className="ml-1 px-1.5 py-0.2 bg-rose-500 text-white rounded-full text-[10px]">
                {summary.failedNodes}
              </span>
            )}
          </button>

          <button
            onClick={() => setActiveTab('inference')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-2 transition-all ${
              activeTab === 'inference'
                ? 'bg-emerald-600 text-white shadow-sm shadow-emerald-600/30 font-semibold'
                : 'text-slate-300 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <Cpu className="h-3.5 w-3.5" />
            AI Inference Studio
          </button>

          <button
            onClick={() => setActiveTab('decisions')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-2 transition-all ${
              activeTab === 'decisions'
                ? 'bg-emerald-600 text-white shadow-sm shadow-emerald-600/30 font-semibold'
                : 'text-slate-300 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <ShieldAlert className="h-3.5 w-3.5" />
            Autonomous Recovery Log
            {clusterState?.decisions && clusterState.decisions.length > 0 && (
              <span className="ml-1 px-1.5 py-0.2 bg-slate-800 text-slate-300 rounded-full text-[10px] border border-slate-700">
                {clusterState.decisions.length}
              </span>
            )}
          </button>

          <button
            onClick={() => setActiveTab('benchmark')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-2 transition-all ${
              activeTab === 'benchmark'
                ? 'bg-emerald-600 text-white shadow-sm shadow-emerald-600/30 font-semibold'
                : 'text-slate-300 hover:text-white hover:bg-slate-800/60'
            }`}
          >
            <BarChart3 className="h-3.5 w-3.5" />
            Experimental Baselines
          </button>

          <button
            onClick={() => setActiveTab('gemini')}
            className={`px-3.5 py-1.5 rounded-lg text-xs font-medium flex items-center gap-2 transition-all ${
              activeTab === 'gemini'
                ? 'bg-purple-600 text-white shadow-sm shadow-purple-600/30 font-semibold'
                : 'text-purple-300 hover:text-white hover:bg-purple-950/40'
            }`}
          >
            <Bot className="h-3.5 w-3.5 text-purple-400" />
            Gemini Edge Copilot
            <span className="px-1.5 py-0.2 bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded text-[10px]">
              AI Architect
            </span>
          </button>
        </nav>
      </div>
    </header>
  );
};
