/**
 * Server-side Gemini AI Service using @google/genai SDK.
 * Implements multi-turn chat, role-based system instructions,
 * model routing (gemini-3.8-flash, gemini-3.1-flash-lite, gemini-4-argon),
 * and high thinking mode support.
 */

import { GoogleGenAI, ThinkingLevel } from '@google/genai';

const apiKey = process.env.GEMINI_API_KEY || '';

export const ai = new GoogleGenAI({
  apiKey,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build'
    }
  }
});

export const ARCHITECT_SYSTEM_INSTRUCTION = `You are a Senior Edge-AI Distributed Systems Architect and Fault-Tolerance Specialist for the "Fault-Tolerant Risk-Aware Multi-Action Orchestrator for Continuous AI Inference in Resource-Constrained Edge Environments".

Your responsibilities:
1. Advise users on edge device telemetry, resource bottlenecks (CPU, RAM, thermals, battery, network latency), and failure degradation risks.
2. Explain the 5 autonomous recovery actions (KEEP, MIGRATE, SWITCH_MODEL, REPLICATE, CLOUD_FALLBACK) and why a specific action was or should be chosen.
3. Compare model architectures (MobileNetV3-Small, SqueezeNet-v1.1, MobileNetV3-Large, ResNet-18, EfficientNet-B0) regarding trade-offs between Top-1 accuracy and latency SLA deadlines.
4. Diagnose chaos engineering and fault injection scenarios (thermal throttling, memory leaks, sudden node dropouts, network partitions).
5. Maintain technical rigor, quoting mathematical risk formulas or decision weights when explaining system behaviors.`;

export interface ChatMessage {
  role: 'user' | 'model';
  text: string;
}

export async function handleGeminiChat(
  messages: ChatMessage[],
  preferredModel: string = 'gemini-3.8-flash',
  enableHighThinking: boolean = false
): Promise<{ text: string; modelUsed: string; thinkingEnabled: boolean }> {
  if (!apiKey) {
    return {
      text: 'Gemini API Key is not configured in environment secrets. Telemetry heuristics are operating autonomously.',
      modelUsed: preferredModel,
      thinkingEnabled: false
    };
  }

  // Choose model according to specification
  let modelToUse = preferredModel;
  if (enableHighThinking) {
    modelToUse = 'gemini-4-argon';
  } else if (!['gemini-3.8-flash', 'gemini-3.1-flash-lite', 'gemini-4-argon'].includes(preferredModel)) {
    modelToUse = 'gemini-3.8-flash';
  }

  // Format contents for multi-turn history
  const contents = messages.map((m) => ({
    role: m.role,
    parts: [{ text: m.text }]
  }));

  const config: Record<string, any> = {
    systemInstruction: ARCHITECT_SYSTEM_INSTRUCTION
  };

  if (enableHighThinking && modelToUse === 'gemini-4-argon') {
    config.thinkingConfig = {
      thinkingLevel: ThinkingLevel.HIGH
    };
  } else if (modelToUse === 'gemini-3.1-flash-lite') {
    config.thinkingConfig = {
      thinkingLevel: ThinkingLevel.MINIMAL
    };
  }

  // Attempt generation with cascade fallback on transient 503/429 errors
  const candidateModels = [modelToUse];
  if (modelToUse !== 'gemini-3.1-flash-lite') {
    candidateModels.push('gemini-3.1-flash-lite');
  }

  let lastError: any = null;

  for (const m of candidateModels) {
    try {
      const activeConfig: Record<string, any> = {
        systemInstruction: ARCHITECT_SYSTEM_INSTRUCTION
      };
      if (enableHighThinking && m === 'gemini-4-argon') {
        activeConfig.thinkingConfig = { thinkingLevel: ThinkingLevel.HIGH };
      } else if (m === 'gemini-3.1-flash-lite') {
        activeConfig.thinkingConfig = { thinkingLevel: ThinkingLevel.MINIMAL };
      }

      const response = await ai.models.generateContent({
        model: m,
        contents,
        config: activeConfig
      });

      return {
        text: response.text || 'No response returned from model.',
        modelUsed: m,
        thinkingEnabled: enableHighThinking && m === 'gemini-4-argon'
      };
    } catch (err: any) {
      lastError = err;
      console.warn(`[GeminiService] Model ${m} failed with:`, err.message || err);
      // Wait 300ms before trying next candidate
      await new Promise((r) => setTimeout(r, 300));
    }
  }

  // Domain-specific fallback if Gemini upstream is temporarily overloaded (503)
  const lastUserMsg = messages[messages.length - 1]?.text.toLowerCase() || '';
  let fallbackReply = `[Architectural Engine Notice: External Gemini API is experiencing transient upstream load (${lastError?.message || '503 Service Unavailable'}). Providing local architecture analysis:]\n\n`;

  if (lastUserMsg.includes('duplicate')) {
    fallbackReply += `### Autonomous Duplicate Prevention Architecture (REPLICATE Action)
In the Multi-Action Orchestrator, when a task is dispatched to multiple edge devices under the **REPLICATE** action (e.g. executing on Node 2 and Node 3 in parallel):
1. **Thread-Safe Idempotency Set**: The Task Manager maintains an atomic \`completedTaskIds\` set and an in-flight claim directory.
2. **First-Completion Wins**: Whichever replica finishes tensor evaluation first calls \`claimCompletion(taskId, nodeId, ...)\`. The first caller acquires the atomic lock and transitions task state to \`COMPLETED\`.
3. **Duplicate Suppression**: When the second replica finishes (typically milliseconds later), its claim check detects \`taskId in completedTaskIds\`. The engine immediately suppresses the duplicate with status \`DUPLICATE_SUPPRESSED: Task already completed by <winning_node>\`.
4. **Zero Double-Counting**: Only 1 completed task is recorded in the metrics, preventing throughput inflation or duplicate downstream processing.`;
  } else if (lastUserMsg.includes('mobilenet') || lastUserMsg.includes('resnet')) {
    fallbackReply += `### Model Adaptation: MobileNetV3 vs ResNet-18
1. **Compute Complexity**: MobileNetV3-Small consumes only 0.06 GFLOPs with a 9.8 MB footprint, executing in ~75ms on low-tier Raspberry Pi 4-class hardware. ResNet-18 requires 1.82 GFLOPs and 44.6 MB RAM, taking ~320ms on low-tier CPU.
2. **SLA Deadlines**: If the task deadline is 150ms, ResNet-18 causes a 100% SLA deadline violation on Node 1. The decision engine autonomously performs **SWITCH_MODEL** to MobileNetV3-Small (Top-1: 67.4%) or **MIGRATE** to Node 3.
3. **Thermal Footprint**: Running ResNet-18 on passive-cooled low-tier nodes triggers rapid thermal throttle (>75°C), exacerbating latency variance.`;
  } else {
    fallbackReply += `### Fault-Tolerant Multi-Action Decision Strategy
- **Risk Evaluation**: Composite metric combining CPU, RAM, thermal throttling, battery, network latency, and queue depth.
- **Actions**:
  - **KEEP**: Nominal operation when node risk < 0.60 and deadline is met.
  - **MIGRATE**: Proactive transfer when risk >= 0.75 or heartbeat drops.
  - **SWITCH_MODEL**: Instant adaptation to lighter profile when deadline is at risk.
  - **REPLICATE**: Redundant execution on high-priority tasks to guarantee completion.
  - **CLOUD_FALLBACK**: Remote SLA backstop when all edge nodes are saturated or critical.`;
  }

  return {
    text: fallbackReply,
    modelUsed: 'local-architect-fallback (upstream 503 recovery)',
    thinkingEnabled: false
  };
}

export async function analyzeFleetTelemetry(telemetrySummary: any): Promise<string> {
  if (!apiKey) {
    return 'Gemini API Key is not set. Real-time mathematical scoring is active in the engine.';
  }

  try {
    const prompt = `Analyze the following Edge AI fleet status and recommend immediate actions or configuration adjustments:
${JSON.stringify(telemetrySummary, null, 2)}

Provide:
1. Critical vulnerabilities or overloaded nodes.
2. Recommended recovery actions (KEEP, MIGRATE, SWITCH_MODEL, REPLICATE, CLOUD_FALLBACK).
3. Risk minimization advice. Keep it concise, structured, and actionable.`;

    const response = await ai.models.generateContent({
      model: 'gemini-3.8-flash',
      contents: prompt,
      config: {
        systemInstruction: ARCHITECT_SYSTEM_INSTRUCTION
      }
    });

    return response.text || 'Analysis completed.';
  } catch (e: any) {
    return `Analysis unavailable: ${e.message || e}`;
  }
}
