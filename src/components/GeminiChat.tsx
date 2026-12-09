import React, { useState, useRef, useEffect } from 'react';
import { 
  Bot, 
  Send, 
  Sparkles, 
  Cpu, 
  Brain, 
  Flame, 
  ShieldCheck, 
  Layers, 
  ChevronRight, 
  RefreshCw,
  Zap,
  CheckCircle2,
  AlertCircle
} from 'lucide-react';
import { ClusterState } from '../types';

interface Message {
  role: 'user' | 'model';
  text: string;
  modelUsed?: string;
  thinkingEnabled?: boolean;
}

interface GeminiChatProps {
  clusterState: ClusterState | null;
}

export const GeminiChat: React.FC<GeminiChatProps> = ({ clusterState }) => {
  const [messages, setMessages] = useState<Message[]>([
    {
      role: 'model',
      text: "Greetings. I am your Senior Edge-AI Distributed Systems Architect and Fault-Tolerance Specialist. I continuously analyze edge device telemetry, thermal/battery proxies, model accuracy vs. latency trade-offs, and autonomous recovery actions (KEEP, MIGRATE, SWITCH_MODEL, REPLICATE, CLOUD_FALLBACK). How can I assist with your orchestration architecture today?",
      modelUsed: 'gemini-3.8-flash'
    }
  ]);

  const [input, setInput] = useState<string>('');
  const [selectedModel, setSelectedModel] = useState<string>('gemini-3.8-flash');
  const [enableHighThinking, setEnableHighThinking] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSend = async (customPrompt?: string) => {
    const textToSend = customPrompt || input.trim();
    if (!textToSend || isLoading) return;

    const userMsg: Message = { role: 'user', text: textToSend };
    setMessages((prev) => [...prev, userMsg]);
    if (!customPrompt) setInput('');
    setIsLoading(true);

    try {
      // Include fleet context if relevant
      const historyToSend = [...messages, userMsg].map((m) => ({
        role: m.role,
        text: m.text
      }));

      const res = await fetch('/api/gemini/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: historyToSend,
          preferredModel: selectedModel,
          enableHighThinking
        })
      });

      const data = await res.json();
      if (data.error) {
        setMessages((prev) => [
          ...prev,
          {
            role: 'model',
            text: `Architectural Engine Warning: ${data.error}`,
            modelUsed: selectedModel
          }
        ]);
      } else {
        setMessages((prev) => [
          ...prev,
          {
            role: 'model',
            text: data.text,
            modelUsed: data.modelUsed,
            thinkingEnabled: data.thinkingEnabled
          }
        ]);
      }
    } catch (e: any) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'model',
          text: `Service communication error: ${e.message || String(e)}`,
          modelUsed: selectedModel
        }
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleFleetAnalysis = async () => {
    if (!clusterState) return;
    const prompt = `Perform an emergency architectural fleet audit. The cluster currently has:
- Total Nodes: ${clusterState.nodes.length}
- Nodes Telemetry: ${JSON.stringify(
      clusterState.nodes.map((n) => ({
        node: n.nodeId,
        tier: n.tier,
        cpu: `${n.cpuPercent}%`,
        ram: `${n.ramPercent}%`,
        temp: `${n.temperatureC}°C`,
        battery: `${n.batteryPercent}%`,
        latency: `${n.networkLatencyMs}ms`,
        fault: n.injectedFault,
        risk: `${n.riskScore} (${n.riskCategory})`
      })),
      null,
      2
    )}
Explain any immediate failure degradation risks and recommend specific recovery actions.`;
    handleSend(prompt);
  };

  return (
    <div className="space-y-4">
      {/* Header and Controls */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-4 shadow-sm flex flex-col md:flex-row items-start md:items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Bot className="h-5 w-5 text-purple-400" />
            Gemini Edge-AI Systems Copilot
          </h2>
          <p className="text-xs text-slate-400">
            Multi-turn intelligent advisory for edge degradation diagnosis, model adaptation math, and chaos engineering scenarios.
          </p>
        </div>

        {/* Model Selector & High Thinking Toggle */}
        <div className="flex items-center gap-2.5 flex-wrap">
          {/* Model Selector */}
          <div className="flex items-center gap-1.5 bg-slate-950 border border-slate-800 rounded-xl px-2.5 py-1 text-xs">
            <span className="text-slate-400 text-[11px] font-medium">Model:</span>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="bg-transparent text-white text-xs font-semibold focus:outline-none cursor-pointer"
            >
              <option value="gemini-3.8-flash" className="bg-slate-900">
                gemini-3.8-flash (General Tasks)
              </option>
              <option value="gemini-3.1-flash-lite" className="bg-slate-900">
                gemini-3.1-flash-lite (Fast Tasks)
              </option>
              <option value="gemini-4-argon" className="bg-slate-900">
                gemini-4-argon (Complex STEM Tasks)
              </option>
            </select>
          </div>

          {/* High Thinking Toggle */}
          <button
            onClick={() => {
              const nextState = !enableHighThinking;
              setEnableHighThinking(nextState);
              if (nextState) setSelectedModel('gemini-4-argon');
            }}
            className={`px-3 py-1.5 rounded-xl border text-xs font-medium flex items-center gap-1.5 transition-all ${
              enableHighThinking
                ? 'bg-purple-950/50 border-purple-600/60 text-purple-300 ring-1 ring-purple-500/30'
                : 'bg-slate-950 border-slate-800 text-slate-400 hover:text-white'
            }`}
          >
            <Brain className={`h-3.5 w-3.5 ${enableHighThinking ? 'text-purple-400 animate-pulse' : 'text-slate-500'}`} />
            <span>High Thinking Mode</span>
            {enableHighThinking && (
              <span className="px-1.5 py-0.2 rounded text-[9px] bg-purple-500/20 text-purple-300 font-mono">
                HIGH
              </span>
            )}
          </button>

          {/* Quick Fleet Audit */}
          <button
            onClick={handleFleetAnalysis}
            disabled={isLoading}
            className="px-3 py-1.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5 text-purple-400" />
            Live Fleet Audit
          </button>
        </div>
      </div>

      {/* Suggestion Chips */}
      <div className="flex items-center gap-2 overflow-x-auto pb-1 text-xs">
        <span className="text-[11px] text-slate-500 font-mono flex-shrink-0">Suggestions:</span>
        <button
          onClick={() => handleSend("Why is MobileNetV3 preferred over ResNet-18 on Edge Node 1?")}
          className="px-2.5 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 border border-slate-800 text-slate-300 text-[11px] whitespace-nowrap transition-colors"
        >
          Why MobileNetV3 vs ResNet-18?
        </button>
        <button
          onClick={() => handleSend("Explain how the orchestrator prevents duplicate completion during replication.")}
          className="px-2.5 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 border border-slate-800 text-slate-300 text-[11px] whitespace-nowrap transition-colors"
        >
          How does duplicate prevention work?
        </button>
        <button
          onClick={() => handleSend("What is the mathematical formulation of the non-linear risk escalation function?")}
          className="px-2.5 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 border border-slate-800 text-slate-300 text-[11px] whitespace-nowrap transition-colors"
        >
          Explain risk scoring math
        </button>
        <button
          onClick={() => handleSend("Diagnose the impact of thermal throttling and battery discharge on edge node SLAs.")}
          className="px-2.5 py-1 rounded-lg bg-slate-900/80 hover:bg-slate-800 border border-slate-800 text-slate-300 text-[11px] whitespace-nowrap transition-colors"
        >
          Thermals & Battery impact on SLAs
        </button>
      </div>

      {/* Chat Thread Container */}
      <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 shadow-sm flex flex-col h-[520px]">
        {/* Messages List */}
        <div className="flex-1 overflow-y-auto space-y-4 pr-2 text-xs leading-relaxed">
          {messages.map((m, idx) => {
            const isUser = m.role === 'user';
            return (
              <div
                key={idx}
                className={`flex items-start gap-3 ${isUser ? 'flex-row-reverse' : 'flex-row'}`}
              >
                {/* Avatar */}
                <div
                  className={`h-7 w-7 rounded-xl flex items-center justify-center flex-shrink-0 text-xs font-bold ${
                    isUser
                      ? 'bg-emerald-600 text-white'
                      : 'bg-purple-900/50 border border-purple-700/50 text-purple-300'
                  }`}
                >
                  {isUser ? 'U' : <Bot className="h-4 w-4" />}
                </div>

                {/* Message Bubble */}
                <div
                  className={`max-w-[85%] rounded-2xl p-3.5 ${
                    isUser
                      ? 'bg-emerald-600 text-white rounded-tr-none'
                      : 'bg-slate-950/80 border border-slate-800 text-slate-200 rounded-tl-none shadow-sm'
                  }`}
                >
                  {!isUser && (
                    <div className="flex items-center gap-2 text-[10px] text-slate-500 font-mono mb-1.5 border-b border-slate-800/80 pb-1">
                      <span>Model: {m.modelUsed || selectedModel}</span>
                      {m.thinkingEnabled && (
                        <span className="text-purple-400 font-semibold flex items-center gap-1">
                          <Brain className="h-3 w-3" /> ThinkingLevel.HIGH
                        </span>
                      )}
                    </div>
                  )}

                  <div className="whitespace-pre-wrap leading-relaxed text-xs">
                    {m.text}
                  </div>
                </div>
              </div>
            );
          })}

          {isLoading && (
            <div className="flex items-start gap-3">
              <div className="h-7 w-7 rounded-xl bg-purple-900/50 border border-purple-700/50 text-purple-300 flex items-center justify-center">
                <Bot className="h-4 w-4 animate-spin" />
              </div>
              <div className="bg-slate-950/80 border border-slate-800 text-slate-400 rounded-2xl rounded-tl-none p-3.5 text-xs flex items-center gap-2">
                <Sparkles className="h-3.5 w-3.5 text-purple-400 animate-pulse" />
                <span>
                  {enableHighThinking
                    ? 'Gemini 4 Argon deep reasoning & multi-action synthesis...'
                    : 'Consulting Senior Edge-AI Distributed Systems Architect...'}
                </span>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Input Bar */}
        <div className="pt-3 border-t border-slate-800">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
            className="flex items-center gap-2"
          >
            <input
              type="text"
              placeholder={
                enableHighThinking
                  ? 'Ask complex query for gemini-4-argon with ThinkingLevel.HIGH...'
                  : 'Ask about edge telemetry, failure prediction, or model adaptation...'
              }
              value={input}
              onChange={(e) => setInput(e.target.value)}
              className="flex-1 bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-purple-500"
            />
            <button
              type="submit"
              disabled={isLoading || !input.trim()}
              className="px-4 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-500 text-white font-semibold text-xs flex items-center gap-1.5 shadow-md shadow-purple-950/50 transition-colors disabled:opacity-40"
            >
              <Send className="h-3.5 w-3.5" />
              Send
            </button>
          </form>
        </div>
      </div>
    </div>
  );
};
