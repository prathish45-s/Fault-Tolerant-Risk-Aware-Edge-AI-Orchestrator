import React, { useState } from 'react';
import { 
  Cpu, 
  Send, 
  Sparkles, 
  Clock, 
  Target, 
  CheckCircle2, 
  AlertTriangle, 
  ArrowRight, 
  Zap, 
  Sliders, 
  ShieldCheck, 
  Layers, 
  Copy,
  Info
} from 'lucide-react';
import { ModelProfile, InferenceTask, OrchestratorDecision, EdgeNodeTelemetry } from '../types';

interface InferenceStudioProps {
  ddqnAvailable?: boolean;
  models: ModelProfile[];
  nodes: EdgeNodeTelemetry[];
  onSubmitTask: (taskParams: {
    deadlineMs: number;
    minAccuracyPct: number;
    modelId: string;
    sampleImageName: string;
    imageBase64: string;
    algorithm: string;
  }) => Promise<{ task: InferenceTask; decision: OrchestratorDecision }>;
  onClaimCompletion: (claimData: {
    taskId: string;
    nodeId: string;
    executionTimeMs: number;
    accuracyPct: number;
    predictedLabel: string;
    confidence: number;
    energyJoules: number;
  }) => Promise<{ accepted: boolean; task: InferenceTask | null; reason: string }>;
}

const SAMPLE_PRESETS = [
  {
    id: 'drone',
    title: 'Drone Surveillance Tracking',
    category: 'Aerial Edge Vision',
    deadlineMs: 85,
    minAccuracyPct: 67,
    modelId: 'mobilenet_v3_small',
    predictedLabel: 'drone_surveillance_target',
    description: 'Real-time airborne object tracking requiring tight sub-100ms latency.'
  },
  {
    id: 'auto_drive',
    title: 'Autonomous Vehicle Obstacle Detection',
    category: 'Mission-Critical Safety',
    deadlineMs: 60,
    minAccuracyPct: 75,
    modelId: 'mobilenet_v3_large',
    predictedLabel: 'autonomous_vehicle',
    description: 'High-accuracy obstacle detection with zero tolerable deadline miss.'
  },
  {
    id: 'industrial',
    title: 'Industrial Machine Part Defect',
    category: 'Factory IoT Inspection',
    deadlineMs: 160,
    minAccuracyPct: 70,
    modelId: 'resnet18',
    predictedLabel: 'industrial_defect_gear',
    description: 'High-precision surface defect categorization on assembly line.'
  },
  {
    id: 'smart_meter',
    title: 'Smart Meter Reading OCR',
    category: 'Low-Power Utility',
    deadlineMs: 320,
    minAccuracyPct: 58,
    modelId: 'squeezenet_v1_1',
    predictedLabel: 'smart_meter_reading',
    description: 'Battery-friendly batch reading with relaxed SLA constraints.'
  }
];

export const InferenceStudio: React.FC<InferenceStudioProps> = ({
  models,
  ddqnAvailable,
  nodes,
  onSubmitTask,
  onClaimCompletion
}) => {
  const [selectedPreset, setSelectedPreset] = useState<string>('drone');
  const [deadlineMs, setDeadlineMs] = useState<number>(85);
  const [minAccuracyPct, setMinAccuracyPct] = useState<number>(67);
  const [selectedModelId, setSelectedModelId] = useState<string>('mobilenet_v3_small');
  const [selectedAlgorithm, setSelectedAlgorithm] = useState<string>('PROPOSED_RISK_AWARE');
  React.useEffect(() => {
    if (!ddqnAvailable && selectedAlgorithm === 'RISK_AWARE_DDQN') {
      setSelectedAlgorithm('PROPOSED_RISK_AWARE');
    }
  }, [ddqnAvailable, selectedAlgorithm]);
  const [imageFile, setImageFile] = useState<File | null>(null);
  
  const [isDispatching, setIsDispatching] = useState<boolean>(false);
  const [lastExecution, setLastExecution] = useState<{
    task: InferenceTask;
    decision: OrchestratorDecision;
    claimResult?: { accepted: boolean; task: InferenceTask | null; reason: string };
  } | null>(null);

  const applyPreset = (preset: typeof SAMPLE_PRESETS[0]) => {
    setSelectedPreset(preset.id);
    setDeadlineMs(preset.deadlineMs);
    setMinAccuracyPct(preset.minAccuracyPct);
    setSelectedModelId(preset.modelId);
  };

  const handleDispatch = async () => {
    if (!imageFile) {
      setLastExecution(null);
      window.alert('Choose an image file before submitting an inference task.');
      return;
    }
    setIsDispatching(true);
    try {
      const preset = SAMPLE_PRESETS.find((p) => p.id === selectedPreset);
      const imageBase64 = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onerror = () => reject(new Error('Could not read the selected image.'));
        reader.onload = () => resolve(String(reader.result).split(',')[1] || '');
        reader.readAsDataURL(imageFile);
      });
      const res = await onSubmitTask({
        deadlineMs,
        minAccuracyPct,
        modelId: selectedModelId,
        sampleImageName: imageFile.name || preset?.title || 'Uploaded image',
        imageBase64,
        algorithm: selectedAlgorithm
      });

      setLastExecution({
        task: res.task,
        decision: res.decision
      });
    } finally {
      setIsDispatching(false);
    }
  };

  const selectedModel = models.find((m) => m.id === selectedModelId) || models[0];

  return (
    <div className="space-y-6">
      {/* Intro Header */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-xl p-4 flex flex-col md:flex-row items-start md:items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Cpu className="h-4 w-4 text-emerald-400" />
            AI Inference Workload Studio
          </h2>
          <p className="text-xs text-slate-400">
            Submit image classification tasks with explicit latency SLA deadlines and accuracy constraints. The orchestrator autonomously chooses the device, model, or recovery action.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <span className="px-2.5 py-1 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 font-mono">
            5 Models Loaded in Registry
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* Left Column: Preset Selection & Configuration Form (7 cols) */}
        <div className="lg:col-span-7 space-y-5">
          {/* Workload Presets */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm">
            <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
              <Sliders className="h-4 w-4 text-teal-400" />
              Select Workload Profile Preset
            </h3>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {SAMPLE_PRESETS.map((preset) => {
                const isSelected = selectedPreset === preset.id;
                return (
                  <button
                    key={preset.id}
                    onClick={() => applyPreset(preset)}
                    className={`p-3.5 rounded-xl border text-left transition-all ${
                      isSelected
                        ? 'border-emerald-500 bg-emerald-950/20 shadow-md shadow-emerald-950/30 ring-1 ring-emerald-500/30'
                        : 'border-slate-800 bg-slate-950/60 hover:border-slate-700 hover:bg-slate-800/40'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                        {preset.category}
                      </span>
                      <span className="text-xs font-mono font-bold text-emerald-400">
                        SLA &le; {preset.deadlineMs}ms
                      </span>
                    </div>
                    <div className="font-semibold text-white text-xs mt-1">{preset.title}</div>
                    <p className="text-[11px] text-slate-400 mt-1 line-clamp-2 leading-relaxed">
                      {preset.description}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Interactive Parameters Form */}
          <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm space-y-4">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Target className="h-4 w-4 text-emerald-400" />
              Task Execution SLA & Constraints
            </h3>

            {/* Slider 1: SLA Deadline */}
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-300 font-medium flex items-center gap-1.5">
                  <Clock className="h-3.5 w-3.5 text-amber-400" />
                  Maximum Allowable Latency (SLA Deadline)
                </span>
                <span className="font-mono text-emerald-400 font-bold text-sm">{deadlineMs} ms</span>
              </div>
              <input
                type="range"
                min="40"
                max="450"
                step="10"
                value={deadlineMs}
                onChange={(e) => setDeadlineMs(parseInt(e.target.value, 10))}
                className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-emerald-500"
              />
              <div className="flex justify-between text-[10px] text-slate-500 mt-1 font-mono">
                <span>40ms (Hard Real-Time)</span>
                <span>200ms (Standard)</span>
                <span>450ms (Soft Batch)</span>
              </div>
            </div>

            {/* Slider 2: Min Accuracy */}
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-300 font-medium flex items-center gap-1.5">
                  <ShieldCheck className="h-3.5 w-3.5 text-blue-400" />
                  Minimum Top-1 Accuracy Requirement
                </span>
                <span className="font-mono text-blue-400 font-bold text-sm">{minAccuracyPct}%</span>
              </div>
              <input
                type="range"
                min="50"
                max="85"
                step="1"
                value={minAccuracyPct}
                onChange={(e) => setMinAccuracyPct(parseInt(e.target.value, 10))}
                className="w-full h-2 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-blue-500"
              />
              <div className="flex justify-between text-[10px] text-slate-500 mt-1 font-mono">
                <span>50% (Fast Classification)</span>
                <span>68% (Target)</span>
                <span>85% (High Precision)</span>
              </div>
            </div>

            {/* Model Selector */}
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5" htmlFor="inference-image">
                Input image (required for real inference)
              </label>
              <input
                id="inference-image"
                type="file"
                accept="image/*"
                onChange={(event) => setImageFile(event.target.files?.[0] ?? null)}
                className="w-full text-xs text-slate-300 file:mr-3 file:rounded-lg file:border-0 file:bg-slate-800 file:px-3 file:py-2 file:text-slate-100"
              />
              {imageFile && <p className="mt-1 text-[11px] text-slate-400">Selected: {imageFile.name}</p>}
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5" htmlFor="scheduling-algorithm">Scheduling algorithm</label>
              <select id="scheduling-algorithm" value={selectedAlgorithm} onChange={(event) => setSelectedAlgorithm(event.target.value)} className="w-full bg-slate-950 border border-slate-700 text-white rounded-xl px-3.5 py-2 text-xs">
                <option value="ROUND_ROBIN">Round Robin</option>
                <option value="LEAST_LOADED">Least Loaded</option>
                <option value="FIXED_THRESHOLD">Fixed Threshold</option>
                <option value="PROPOSED_RISK_AWARE">Proposed Risk Aware</option>
                {ddqnAvailable && <option value="RISK_AWARE_DDQN">Risk-aware Double DQN</option>}
              </select>
            </div>

            {/* Model Selector */}
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1.5">
                Requested AI Model Architecture
              </label>
              <select
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 text-white rounded-xl px-3.5 py-2 text-xs focus:ring-2 focus:ring-emerald-500 focus:outline-none"
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.modelSizeMb} MB, Top-1: {m.top1AccuracyPct}%, min RAM: {m.minRamMb} MB)
                  </option>
                ))}
              </select>
              <p className="text-[11px] text-slate-400 mt-1.5">
                Note: The Multi-Action Decision Engine may autonomously execute <strong className="text-emerald-400">SWITCH_MODEL</strong> if this model cannot satisfy the deadline on available hardware.
              </p>
            </div>

            {/* Submit Button */}
            <div className="pt-2">
              <button
                disabled={isDispatching}
                onClick={handleDispatch}
                className="w-full py-3 px-4 rounded-xl bg-gradient-to-r from-emerald-600 to-teal-500 hover:from-emerald-500 hover:to-teal-400 text-slate-950 font-bold text-sm shadow-lg shadow-emerald-950/40 flex items-center justify-center gap-2 transition-all active:scale-[0.99] disabled:opacity-50"
              >
                {isDispatching ? (
                  <>
                    <Zap className="h-4 w-4 animate-spin" />
                    Orchestrating Task Across Nodes...
                  </>
                ) : (
                  <>
                    <Send className="h-4 w-4" />
                    Dispatch Task to Edge Mesh
                  </>
                )}
              </button>
            </div>
          </div>
        </div>

        {/* Right Column: Active Model Card & Live Execution Result (5 cols) */}
        <div className="lg:col-span-5 space-y-5">
          {/* Selected Model Profile Card */}
          {selectedModel && (
            <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm">
              <div className="flex items-center justify-between mb-3">
                <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  Model Profile
                </span>
                <span className="text-xs text-slate-400 font-mono">{selectedModel.framework}</span>
              </div>
              
              <h3 className="text-base font-bold text-white">{selectedModel.name}</h3>
              <p className="text-xs text-slate-400 mt-1">
                Documented on ImageNet-1K benchmark dataset
              </p>

              <div className="grid grid-cols-2 gap-2 mt-4 text-xs font-mono">
                <div className="bg-slate-950/70 p-2.5 rounded-xl border border-slate-800">
                  <div className="text-slate-400 text-[10px]">Top-1 Accuracy</div>
                  <div className="text-emerald-400 font-bold text-sm">{selectedModel.top1AccuracyPct}%</div>
                </div>
                <div className="bg-slate-950/70 p-2.5 rounded-xl border border-slate-800">
                  <div className="text-slate-400 text-[10px]">Model Footprint</div>
                  <div className="text-indigo-300 font-bold text-sm">{selectedModel.modelSizeMb} MB</div>
                </div>
                <div className="bg-slate-950/70 p-2.5 rounded-xl border border-slate-800">
                  <div className="text-slate-400 text-[10px]">Min RAM Needed</div>
                  <div className="text-amber-300 font-bold text-sm">{selectedModel.minRamMb} MB</div>
                </div>
                <div className="bg-slate-950/70 p-2.5 rounded-xl border border-slate-800">
                  <div className="text-slate-400 text-[10px]">Compute FLOPs</div>
                  <div className="text-cyan-300 font-bold text-sm">{selectedModel.gflops} GFLOPs</div>
                </div>
              </div>

              {/* Expected latency per tier */}
              <div className="mt-3 pt-3 border-t border-slate-800 text-xs">
                <div className="text-[11px] text-slate-400 mb-1.5 font-medium">Expected Tier Latency:</div>
                <div className="grid grid-cols-4 gap-1 text-[11px] font-mono text-center">
                  <div className="bg-slate-950 p-1.5 rounded border border-slate-800">
                    <div className="text-slate-500 text-[9px]">LOW</div>
                    <div className="text-slate-300">{selectedModel.expectedLatencyMs.low}ms</div>
                  </div>
                  <div className="bg-slate-950 p-1.5 rounded border border-slate-800">
                    <div className="text-slate-500 text-[9px]">MED</div>
                    <div className="text-slate-300">{selectedModel.expectedLatencyMs.medium}ms</div>
                  </div>
                  <div className="bg-slate-950 p-1.5 rounded border border-slate-800">
                    <div className="text-slate-500 text-[9px]">HIGH</div>
                    <div className="text-slate-300">{selectedModel.expectedLatencyMs.high}ms</div>
                  </div>
                  <div className="bg-slate-950 p-1.5 rounded border border-slate-800">
                    <div className="text-slate-500 text-[9px]">CLOUD</div>
                    <div className="text-slate-300">{selectedModel.expectedLatencyMs.cloud}ms</div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Live Orchestrator Decision Output */}
          {lastExecution ? (
            <div className="bg-slate-900/90 border border-emerald-500/40 rounded-2xl p-5 shadow-xl ring-1 ring-emerald-500/20 space-y-3.5 animate-fadeIn">
              <div className="flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 flex items-center gap-1">
                  <CheckCircle2 className="h-3 w-3" />
                  Decision Evaluated
                </span>
                <span className="text-xs text-slate-400 font-mono">
                  {lastExecution.task.taskId}
                </span>
              </div>

              {/* Action Badge */}
              <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 flex items-center justify-between">
                <div>
                  <div className="text-[10px] text-slate-400 uppercase font-mono">Selected Action</div>
                  <div className="text-base font-bold text-white flex items-center gap-2 mt-0.5">
                    <span className={`px-2 py-0.5 rounded text-xs ${
                      lastExecution.decision.action === 'KEEP'
                        ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        : lastExecution.decision.action === 'MIGRATE'
                        ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                        : lastExecution.decision.action === 'SWITCH_MODEL'
                        ? 'bg-blue-500/20 text-blue-300 border border-blue-500/30'
                        : lastExecution.decision.action === 'REPLICATE'
                        ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30'
                        : 'bg-rose-500/20 text-rose-300 border border-rose-500/30'
                    }`}>
                      {lastExecution.decision.action}
                    </span>
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[10px] text-slate-400 uppercase font-mono">Assigned Device</div>
                  <div className="text-xs font-mono font-bold text-emerald-400 mt-0.5">
                    {lastExecution.decision.targetNodeId}
                  </div>
                </div>
              </div>

              {/* Rationale */}
              <div className="text-xs text-slate-300 bg-slate-950/60 p-3 rounded-xl border border-slate-800/80 leading-relaxed">
                <span className="text-slate-400 font-semibold">Orchestrator Rationale: </span>
                {lastExecution.decision.rationale}
              </div>

              {/* Claim / Execution Result */}
              {lastExecution.claimResult && (
                <div className="p-3 rounded-xl bg-emerald-950/30 border border-emerald-800/40 text-xs space-y-1.5">
                  <div className="flex items-center justify-between text-emerald-300 font-medium">
                    <span className="flex items-center gap-1.5">
                      <Sparkles className="h-3.5 w-3.5" />
                      Inference Completed On Node
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      Status: {lastExecution.claimResult.accepted ? 'ACCEPTED' : 'DUPLICATE_SUPPRESSED'}
                    </span>
                  </div>
                  {lastExecution.claimResult.task && (
                    <div className="grid grid-cols-2 gap-2 text-[11px] font-mono text-slate-300 pt-1">
                      <div>Latency: <strong className="text-emerald-400">{lastExecution.claimResult.task.executionTimeMs} ms</strong></div>
                      <div>Accuracy: <strong className="text-emerald-400">{lastExecution.claimResult.task.measuredAccuracyPct}%</strong></div>
                      <div>Prediction: <strong className="text-white">{lastExecution.claimResult.task.predictedLabel}</strong></div>
                      <div>Confidence: <strong className="text-cyan-300">{(lastExecution.claimResult.task.confidenceScore * 100).toFixed(0)}%</strong></div>
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : (
            <div className="bg-slate-900/40 border border-dashed border-slate-800 rounded-2xl p-6 text-center text-xs text-slate-500">
              <Zap className="h-8 w-8 text-slate-700 mx-auto mb-2" />
              Configure constraints and click "Dispatch Task" to watch the multi-action engine make real-time scheduling and recovery decisions.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
