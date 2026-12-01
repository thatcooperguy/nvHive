'use client';

import { Suspense, useEffect, useReducer, useRef, useState, useCallback } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import Sidebar from '@/components/Sidebar';
import ChatMessage, { exportConversationMarkdown } from '@/components/ChatMessage';
import ChatInput, { type ChatInputAttachment } from '@/components/ChatInput';
import CouncilAdvancedDrawer, {
  DEFAULT_COUNCIL_OPTIONS,
  councilRequestOptions,
  type CouncilOptions,
} from '@/components/CouncilAdvancedDrawer';
import { HardwareWidgetCompact, HardwareWidgetHero } from '@/components/HardwareWidget';
import SessionCostPill from '@/components/SessionCostPill';
import WelcomeBackPanel from '@/components/WelcomeBackPanel';
import WizardThread from '@/components/chat/WizardThread';
import { useUIShell } from '@/components/UIShellProvider';
import {
  CONVERSATIONS_CHANGED_EVENT,
  appendConversationMessage,
  compare,
  createConversation,
  deleteConversation,
  getConversation,
  getConversations,
  getInstalledModels,
  getModels,
  getStudioModels,
  pinConversation,
  query,
  queryStream,
  renameConversation,
  streamCouncil,
} from '@/lib/api';
import { STREAM_IDLE_NOTE, STREAM_IDLE_TIMEOUT_MS, idleWaitMs, withIdleStop } from '@/lib/chatStream';
import { advisorLabel, downloadMarkdown, exportConversationById, messageText } from '@/lib/exportConversation';
import {
  installedLocalCount,
  mergeModelOptions,
  modelRequest,
  selectedModelId,
  type ModelOption,
} from '@/lib/modelChoice';
import { useProviderHealth } from '@/lib/useProviderHealth';
import { initialThreadKey, reduceThreadKey } from '@/lib/wizardThreadKey';
import type {
  ChatMessage as ChatMessageType,
  ChatMode,
  ConversationSummary,
  MemberStreamState,
  WsCouncilStart,
} from '@/lib/types';

function makeId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function titleFromMessage(msg: string): string {
  const clean = msg.trim().replace(/\s+/g, ' ');
  return clean.length > 50 ? clean.slice(0, 47) + '...' : clean;
}

function isChatMode(value: string | null): value is ChatMode {
  return value === 'wizard' || value === 'single' || value === 'council' || value === 'compare';
}

// The one chat home (0.47 S2, SIMPLIFY design §3): the Wizard is the default
// mode of `/`; Ask, Convene and Poll are the other modes of the same page.
const MODE_TABS: { mode: ChatMode; label: string; title: string }[] = [
  { mode: 'wizard', label: 'Wizard', title: 'The Wizard: knows this machine, uses tools, picks a hidden specialist per turn' },
  { mode: 'single', label: 'Ask', title: 'One model answers' },
  { mode: 'council', label: 'Convene', title: 'Several models deliberate; one synthesis answers' },
  { mode: 'compare', label: 'Poll', title: 'Several models answer side by side' },
];

// ─── Top-bar pills ────────────────────────────────────────────────────────────
// GPU pill is <HardwareWidgetCompact /> from components/HardwareWidget.tsx,
// which also renders persistent-mount status — useful on cloud sessions.
// The session cost pill is <SessionCostPill /> from components/SessionCostPill.tsx
// (0.46 §7): tab age, the hourly desktop-rate term and cloud spend since the tab opened.

// ─── Streaming council right panel ────────────────────────────────────────────

interface LiveCouncilPanelProps {
  memberOrder: string[];
  memberStates: Record<string, MemberStreamState>;
  synthesisContent: string;
  synthesisStatus: 'hidden' | 'streaming' | 'complete';
  phase: string;
}

function LiveCouncilPanel({ memberOrder, memberStates, synthesisContent, synthesisStatus, phase }: LiveCouncilPanelProps) {
  const COLORS = ['#2563eb', '#7c3aed', '#16a34a', '#d97706', '#0891b2', '#ea580c'];

  return (
    <div className="p-4 space-y-3">
      <div className="flex items-center gap-2 mb-3">
        <span className="h-2 w-2 bg-[#76B900]" />
        <span className="text-[10px] font-mono text-[#76B900] uppercase tracking-wider">Hive</span>
        {(phase === 'streaming' || phase === 'connecting') && (
          <span className="text-[9px] font-mono text-[#76B900] animate-pulse ml-1">LIVE</span>
        )}
        {phase === 'synthesis' && (
          <span className="text-[9px] font-mono text-[#2563eb] animate-pulse ml-1">SYNTHESIZING</span>
        )}
        {phase === 'done' && (
          <span className="text-[9px] font-mono text-[#16a34a] ml-1">COMPLETE</span>
        )}
      </div>

      {memberOrder.length === 0 && (
        <div className="text-center py-8 text-[#333333] text-xs font-mono dark:text-[#a3a3a3]">
          Connecting to council...
        </div>
      )}

      {memberOrder.map((label, i) => {
        const state = memberStates[label];
        if (!state) return null;
        const color = COLORS[i % COLORS.length];
        return (
          <div
            key={label}
            className="border p-3 bg-white transition-all dark:bg-[#0a0a0a]"
            style={{
              borderColor: state.status === 'streaming' ? color : `${color}30`,
            }}
          >
            <div className="flex items-center gap-2 mb-1.5">
              <span
                className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                  state.status === 'streaming' ? 'bg-[#76B900] animate-pulse' :
                  state.status === 'complete' ? 'bg-[#16a34a]' :
                  state.status === 'failed' ? 'bg-[#dc2626]' :
                  'bg-[#333333] dark:bg-[#525252]'
                }`}
              />
              <span className="text-xs font-mono font-bold" style={{ color }}>
                {state.provider.toUpperCase()}
              </span>
              {state.persona && (
                <span className="text-[9px] font-mono text-[#a3a3a3] dark:text-[#737373]">{state.persona}</span>
              )}
              {state.status === 'complete' && (
                <span className="ml-auto text-[9px] font-mono text-[#a3a3a3] dark:text-[#737373]">
                  {state.tokens > 0 ? `${state.tokens}t` : ''}
                </span>
              )}
            </div>
            <div className="text-[11px] text-[#525252] font-mono whitespace-pre-wrap leading-relaxed max-h-28 overflow-y-auto dark:text-[#a3a3a3]">
              {state.status === 'waiting' && (
                <span className="text-[#333333] italic dark:text-[#737373]">Waiting...</span>
              )}
              {state.status === 'failed' && (
                <span className="text-[#dc2626]">{state.error || 'Failed'}</span>
              )}
              {(state.status === 'streaming' || state.status === 'complete') && state.accumulated}
              {state.status === 'streaming' && (
                <span
                  className="inline-block w-[2px] h-[1em] bg-[#76B900] align-middle ml-0.5"
                  style={{ animation: 'blink 1s step-end infinite' }}
                />
              )}
            </div>
          </div>
        );
      })}

      {synthesisStatus !== 'hidden' && (
        <div className="border border-[#2563eb]/30 p-3 bg-[#eff6ff] dark:bg-[#2563eb]/10">
          <div className="text-[9px] font-mono text-[#2563eb] uppercase tracking-wider mb-2 flex items-center gap-1.5">
            <span className="h-2 w-2 bg-[#2563eb]" />
            <span>Synthesis</span>
            {synthesisStatus === 'streaming' && (
              <span className="animate-pulse">Generating...</span>
            )}
          </div>
          <div className="text-[11px] text-[#262626] font-mono whitespace-pre-wrap leading-relaxed max-h-40 overflow-y-auto dark:text-[#d4d4d4]">
            {synthesisContent}
            {synthesisStatus === 'streaming' && (
              <span
                className="inline-block w-[2px] h-[1em] bg-[#2563eb] align-middle ml-0.5"
                style={{ animation: 'blink 1s step-end infinite' }}
              />
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ─── Empty state ──────────────────────────────────────────────────────────────

function EmptyState({
  onPrompt,
  models,
  providerHealth,
  selectedModel,
}: {
  onPrompt: (p: string) => void;
  models: ModelOption[];
  providerHealth: Array<{ name: string; healthy: boolean; latency_ms: number | null; models_available: number; error: string | null }>;
  selectedModel: string;
}) {
  const suggestions = [
    'Help me debug this Python error',
    'Explain this calculus problem step by step',
    'Make a study guide from my notes',
    'Summarize this paper in plain English',
  ];
  const healthyProviders = providerHealth.filter(p => p.healthy);
  // Counted from the list the picker shows (lib/modelChoice.ts): the local
  // models that are on disk, whether or not a catalog names them.
  const localModelCount = installedLocalCount(models);
  const selected = models.find(m => m.model_id === selectedModel);
  const defaultModel = selected?.display_name || selectedModel || 'Select model';
  const readiness = [
    { label: 'AI Connections', value: providerHealth.length > 0 ? `${healthyProviders.length}/${providerHealth.length}` : 'checking' },
    { label: 'Installed Local Models', value: `${localModelCount}` },
    { label: 'Current Model', value: defaultModel },
  ];

  return (
    <div className="flex flex-1 items-center justify-center px-5 py-8">
      <div className="w-full max-w-5xl space-y-4">
        <WelcomeBackPanel />
        <div className="rounded-lg border border-[#262626] bg-white p-5 sm:p-6 shadow-[0_24px_80px_rgba(0,0,0,0.35)] dark:bg-[#0a0a0a]">
          <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
            <div>
              <div className="mb-2 flex items-center gap-2">
                <span className="h-2 w-2 bg-[#76B900]" />
                <span className="text-[10px] font-mono font-bold uppercase tracking-[0.24em] text-[#76B900]">
                  NVIDIA AI Workspace
                </span>
              </div>
              <h2 className="text-3xl font-semibold tracking-tight text-[#0a0a0a] sm:text-4xl dark:text-[#fafafa]">
                NVHive
              </h2>
              <p className="mt-3 max-w-2xl text-sm leading-6 text-[#525252] dark:text-[#a3a3a3]">
                Run a private AI assistant on your NVIDIA GPU, then add cloud models or a study group when you need a second opinion.
              </p>
              {localModelCount === 0 && (
                <Link
                  href="/setup"
                  className="mt-4 inline-flex items-center gap-2 rounded-md bg-[#76B900] px-4 py-2 text-xs font-mono font-bold uppercase tracking-wider text-black hover:bg-[#5a9100]"
                >
                  Install recommended local model
                </Link>
              )}
            </div>
            <div className="flex flex-col gap-3 lg:min-w-[420px]">
              <HardwareWidgetHero />
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                {readiness.map(item => (
                  <div key={item.label} className="rounded-md border border-[#e5e5e5] bg-white px-3 py-2 text-left dark:bg-[#0a0a0a] dark:border-[#262626]">
                    <div className="text-[9px] font-mono uppercase tracking-[0.16em] text-[#737373] dark:text-[#a3a3a3]">{item.label}</div>
                    <div className="mt-1 truncate text-sm font-semibold text-[#0a0a0a] dark:text-[#fafafa]">{item.value}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {suggestions.map((s, i) => (
            <button
              key={i}
              onClick={() => onPrompt(s)}
              className="group min-h-[72px] border border-[#e5e5e5] bg-white px-4 py-3 text-left transition-all hover:border-[#76B900]/50 hover:bg-[#f3f9e5] rounded-md dark:bg-[#0a0a0a] dark:border-[#262626]"
            >
              <div className="mb-2 flex items-center justify-between">
                <span className="text-[10px] font-mono uppercase tracking-[0.16em] text-[#737373] dark:text-[#a3a3a3]">
                  Try this
                </span>
                <span className="h-px w-8 bg-[#333333] transition-colors group-hover:bg-[#76B900] dark:bg-[#525252]" />
              </div>
              <div className="text-sm leading-snug text-[#404040] group-hover:text-[#0a0a0a] dark:text-[#d4d4d4]">
                {s}
              </div>
            </button>
          ))}
        </div>

        <div className="mt-3 flex items-center gap-2 rounded-md border border-[#e5e5e5] bg-[#fafafa] px-3 py-2 text-xs text-[#525252] dark:bg-[#141414] dark:border-[#262626] dark:text-[#a3a3a3]">
          <svg className="h-3.5 w-3.5 flex-shrink-0 text-[#76B900]" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.8}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M18.375 12.739l-7.693 7.693a4.5 4.5 0 01-6.364-6.364l10.94-10.94A3 3 0 1119.5 7.372L8.552 18.32m.009-.01l-.01.01m5.699-9.941l-7.81 7.81a1.5 1.5 0 002.112 2.13" />
          </svg>
          <span>
            Drag an image into the chat below to ask about it — vision-capable models will analyze it.
          </span>
        </div>
      </div>
    </div>
  );
}

// ─── Main chat page ───────────────────────────────────────────────────────────

export default function ChatPage() {
  const router = useRouter();

  // Conversation state — the server (/v1/conversations) is the only store.
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(null);
  // The Wizard thread's React key and the conversation it shows. The key
  // changes when the user opens another thread or starts a clean one, and
  // never when the mounted thread adopts the conversation it just created:
  // that remount would abort the first answer mid-stream
  // (lib/wizardThreadKey.ts).
  const [wizardThread, dispatchWizardThread] = useReducer(reduceThreadKey, initialThreadKey);
  const [messages, setMessages] = useState<ChatMessageType[]>([]);
  // Ids minted locally when the API was unreachable at first message. Such a
  // thread lives only until the next "New Chat" (it is not in the server
  // list), so the only thing it must never do is POST turns to the server.
  const ephemeralIdsRef = useRef<Set<string>>(new Set());

  // Input state
  const [inputValue, setInputValue] = useState('');
  const [mode, setMode] = useState<ChatMode>('wizard');
  // The model the person picked for Ask; '' until they pick one.
  const [pickedModel, setPickedModel] = useState('');
  const [models, setModels] = useState<ModelOption[]>([]);
  const [councilOptions, setCouncilOptions] = useState<CouncilOptions>(DEFAULT_COUNCIL_OPTIONS);
  // Live-polled provider health — updates every 30s so the "connected/
  // offline" split in the model picker stays accurate throughout the
  // session without a manual refresh.
  const { providers: providerHealth } = useProviderHealth();
  // What the picker shows: the person's pick, which a default never replaces,
  // or else an installed local model, then a cloud model whose provider is
  // healthy (lib/modelChoice.ts). The default follows the health poll until
  // the first question is asked with it (see handleSubmit).
  const selectedModel = selectedModelId(pickedModel, models, providerHealth);

  // Streaming state
  const [streaming, setStreaming] = useState(false);
  const stopStreamRef = useRef<(() => void) | null>(null);
  // When the open stream last delivered anything (a token, a council event),
  // for the idle timeout below. Null while nothing that streams is open.
  const streamActivityRef = useRef<number | null>(null);

  // Share / export toast
  const [shareToast, setShareToast] = useState(false);
  // Non-blocking notice that a turn did not reach server-side history.
  const [persistWarning, setPersistWarning] = useState(false);
  // Appends chained per conversation: callers fire and forget, but the user
  // turn must be sequenced before the assistant turn on the server.
  const persistQueueRef = useRef<Map<string, Promise<void>>>(new Map());

  // Mobile sidebar drawer
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  // Right panel (council mode)
  const [rightPanelOpen, setRightPanelOpen] = useState(false);
  const [councilPhase, setCouncilPhase] = useState<string>('idle');
  const [memberOrder, setMemberOrder] = useState<string[]>([]);
  const [memberStates, setMemberStates] = useState<Record<string, MemberStreamState>>({});
  const [synthesisContent, setSynthesisContent] = useState('');
  const [synthesisStatus, setSynthesisStatus] = useState<'hidden' | 'streaming' | 'complete'>('hidden');
  const wsRef = useRef<WebSocket | null>(null);
  const completedCostRef = useRef(0);
  const memberStatesRef = useRef<Record<string, MemberStreamState>>({});
  const memberModelByLabelRef = useRef<Record<string, string>>({});
  // Ref mirror of the live synthesis content. The WebSocket callbacks
  // are created once at submit time, so reading `synthesisContent`
  // state inside `onComplete` gives the stale closure value (empty
  // string on first council run) and wipes the message content the
  // user just watched stream in. Reading via ref always sees the
  // current value.
  const synthesisContentRef = useRef('');

  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Conversation list: fetched on mount and whenever any surface announces a
  // change (the legacy-store import in LayoutShell, a wizard /pin, ...).
  const refreshConversations = useCallback(() => {
    getConversations().then(setConversations).catch(() => {});
  }, []);

  useEffect(() => {
    refreshConversations();
    const onConversationsChanged = () => {
      refreshConversations();
      // A new wizard thread writes its id to ?c=; follow it in the sidebar.
      // `adopt` records the id without changing the thread's key, so the
      // thread that is streaming its first answer stays mounted.
      if (mode === 'wizard') {
        const id = new URLSearchParams(window.location.search).get('c');
        if (id) {
          setActiveConvId(id);
          dispatchWizardThread({ type: 'adopt', id });
        }
      }
    };
    window.addEventListener(CONVERSATIONS_CHANGED_EVENT, onConversationsChanged);
    return () => window.removeEventListener(CONVERSATIONS_CHANGED_EVENT, onConversationsChanged);
  }, [refreshConversations, mode]);

  // Load models once on mount. Provider health is handled separately
  // by useProviderHealth (polled every 30s). Three lists, merged by
  // lib/modelChoice.ts: the capability catalog (cloud rows), the bundled
  // local catalog, and what Ollama has on disk — a model pulled by hand is
  // only in the last one. Each call may fail on its own; the list is built
  // from whatever answered.
  useEffect(() => {
    let cancelled = false;
    Promise.allSettled([getModels(), getStudioModels(), getInstalledModels()])
      .then(([catalogResult, studioResult, installedResult]) => {
        if (cancelled) return;
        setModels(mergeModelOptions({
          catalog: catalogResult.status === 'fulfilled' ? catalogResult.value.models : [],
          studio: studioResult.status === 'fulfilled' ? studioResult.value.models : [],
          installed: installedResult.status === 'fulfilled' ? installedResult.value.models : [],
        }));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const updateMemberStates = useCallback((
    updater: Record<string, MemberStreamState> | ((prev: Record<string, MemberStreamState>) => Record<string, MemberStreamState>)
  ) => {
    setMemberStates(prev => {
      const next = typeof updater === 'function' ? updater(prev) : updater;
      memberStatesRef.current = next;
      return next;
    });
  }, []);

  const updateLastMessage = useCallback((updater: (msg: ChatMessageType) => ChatMessageType) => {
    setMessages(prev => {
      if (prev.length === 0) return prev;
      const updated = [...prev];
      updated[updated.length - 1] = updater(updated[updated.length - 1]);
      return updated;
    });
  }, []);

  // Move a conversation to the top of the list after a persisted turn.
  const touchConversation = useCallback((id: string, added: number) => {
    setConversations(prev => {
      const idx = prev.findIndex(c => c.id === id);
      if (idx < 0) return prev;
      const updated = { ...prev[idx], message_count: prev[idx].message_count + added, updated_at: Date.now() };
      return [updated, ...prev.slice(0, idx), ...prev.slice(idx + 1)];
    });
  }, []);

  const persistMessage = useCallback((convId: string, msg: ChatMessageType) => {
    if (msg.role === 'error' || ephemeralIdsRef.current.has(convId)) return;
    const role = msg.role;
    const content = messageText(msg);
    if (!content.trim()) return;
    const queue = persistQueueRef.current;
    const next = (queue.get(convId) ?? Promise.resolve())
      .then(() => appendConversationMessage(convId, {
        role,
        content,
        provider: msg.provider,
        model: msg.model,
        tokens: msg.tokens,
        cost_usd: msg.cost_usd,
        latency_ms: msg.latency_ms,
      }))
      .then(ok => {
        if (ok) {
          touchConversation(convId, 1);
          return;
        }
        setPersistWarning(true);
        setTimeout(() => setPersistWarning(false), 4000);
      });
    queue.set(convId, next);
  }, [touchConversation]);

  const resetCouncilState = useCallback(() => {
    setCouncilPhase('idle');
    setMemberOrder([]);
    memberStatesRef.current = {};
    memberModelByLabelRef.current = {};
    setMemberStates({});
    setSynthesisContent('');
    setSynthesisStatus('hidden');
  }, []);

  const teardownStreams = useCallback(() => {
    stopStreamRef.current?.();
    stopStreamRef.current = null;
    wsRef.current?.close();
    wsRef.current = null;
    setStreaming(false);
  }, []);

  // A new chat is just an empty composer; the server row is created lazily
  // on the first message so abandoned "New Chat" placeholders never exist.
  const handleNewChat = useCallback(() => {
    teardownStreams();
    setActiveConvId(null);
    setMessages([]);
    setInputValue('');
    setRightPanelOpen(false);
    resetCouncilState();
    // A wizard thread's id lives in the URL (`?c=`); a new chat drops it so
    // the remounted WizardThread starts clean.
    dispatchWizardThread({ type: 'fresh' });
    if (typeof window !== 'undefined' && window.location.search) router.replace('/');
  }, [teardownStreams, resetCouncilState, router]);

  const handleModeChange = useCallback((newMode: ChatMode) => {
    if (mode === 'wizard' && newMode !== 'wizard') {
      // Leaving the Wizard: its thread stays in the sidebar; this surface
      // starts clean rather than showing a wizard thread as a chat.
      setActiveConvId(null);
      setMessages([]);
      dispatchWizardThread({ type: 'fresh' });
      if (typeof window !== 'undefined' && window.location.search) router.replace('/');
    }
    setMode(newMode);
    setRightPanelOpen(newMode === 'council');
  }, [mode, router]);

  // A wizard thread resumes in Wizard mode on this page: `?c=<id>` is what
  // WizardThread reads, and opening a thread other than the one shown
  // remounts it (see the `key` below).
  const openWizardThread = useCallback((id: string) => {
    setActiveConvId(id);
    dispatchWizardThread({ type: 'open', id });
    setMessages([]);
    resetCouncilState();
    setRightPanelOpen(false);
    setMode('wizard');
    router.replace(`/?c=${encodeURIComponent(id)}`);
  }, [resetCouncilState, router]);

  const handleSelectConversation = useCallback(async (id: string) => {
    if (!id) {
      setActiveConvId(null);
      setMessages([]);
      return;
    }
    teardownStreams();
    // Wizard chats resume in Wizard mode — this page's message shapes
    // (council data, member streams) don't apply to a wizard thread.
    const meta = conversations.find(c => c.id === id);
    if (meta?.mode === 'wizard') {
      openWizardThread(id);
      return;
    }
    setActiveConvId(id);
    setMessages([]);
    resetCouncilState();
    setRightPanelOpen(false);

    const remote = await getConversation(id);
    // Deep-linked wizard chat before the list loaded — open it in Wizard mode.
    if (remote?.mode === 'wizard') {
      openWizardThread(id);
      return;
    }
    const resumedMode = remote?.mode ?? meta?.mode ?? null;
    if (resumedMode === 'single' || resumedMode === 'council' || resumedMode === 'compare') {
      setMode(resumedMode);
      setRightPanelOpen(resumedMode === 'council');
    } else if (mode === 'wizard') {
      setMode('single');
    }
    if (remote?.messages?.length) {
      setMessages(remote.messages
        .filter(m => m.role !== 'system')
        .map(m => ({
          id: m.id,
          role: m.role === 'user' ? 'user' : 'assistant',
          content: m.content,
          provider: m.provider,
          model: m.model,
          cost_usd: m.cost_usd,
          cost_known: m.cost_known,
          tokens: m.tokens,
          latency_ms: m.latency_ms,
          timestamp: m.timestamp,
        })));
    }
  }, [conversations, teardownStreams, resetCouncilState, openWizardThread, mode]);

  const handleRenameConversation = useCallback((id: string, title: string) => {
    setConversations(prev => prev.map(c => c.id === id ? { ...c, title } : c));
    void renameConversation(id, title);
  }, []);

  const handleDeleteConversation = useCallback((id: string) => {
    setConversations(prev => prev.filter(c => c.id !== id));
    void deleteConversation(id);
    if (activeConvId === id) {
      setActiveConvId(null);
      setMessages([]);
      // The open thread is gone: the Wizard starts clean and the URL stops
      // naming a conversation that no longer exists.
      dispatchWizardThread({ type: 'fresh' });
      if (typeof window !== 'undefined' && window.location.search) router.replace('/');
    }
  }, [activeConvId, router]);

  const handlePinConversation = useCallback((id: string) => {
    const nextPinned = !conversations.find(c => c.id === id)?.pinned;
    setConversations(prev => prev.map(c => c.id === id ? { ...c, pinned: nextPinned } : c));
    void pinConversation(id, nextPinned);
  }, [conversations]);

  // Deep links, read once on mount. window.location instead of
  // useSearchParams so the static prerender doesn't need a Suspense boundary.
  //   /?c=<id>                 open a conversation (shared sidebar on other pages)
  //   /?mode=council&prompt=…  WizardThread's "Convene council" hand-off
  const deepLinkHandledRef = useRef(false);
  useEffect(() => {
    if (deepLinkHandledRef.current || typeof window === 'undefined') return;
    deepLinkHandledRef.current = true;
    const params = new URLSearchParams(window.location.search);
    const target = params.get('c');
    if (target) {
      void handleSelectConversation(target);
      return;
    }
    const wantedMode = params.get('mode');
    if (isChatMode(wantedMode)) handleModeChange(wantedMode);
    // The Wizard's own deep links (`/?starter=…`, `/?profile=…`, `/?issue=…`,
    // formerly on /wizard) open in Wizard mode; WizardThread reads them.
    if (params.get('starter') || params.get('profile') || params.get('issue')) handleModeChange('wizard');
    const prompt = params.get('prompt');
    if (prompt) {
      setInputValue(prompt);
      setTimeout(() => document.querySelector('textarea')?.focus(), 50);
    }
  }, [handleSelectConversation, handleModeChange]);

  // Export a conversation from the sidebar context menu as a Markdown
  // download. The open thread exports from memory (keeps compare tables and
  // synthesis-less councils readable); anything else comes from the server.
  const handleExportConversation = useCallback((id: string) => {
    if (id !== activeConvId || messages.length === 0) {
      void exportConversationById(id);
      return;
    }
    const flat = messages.map(m => ({ ...m, content: messageText(m) }));
    const md = exportConversationMarkdown(flat, advisorLabel(flat), new Date().toISOString().slice(0, 10));
    downloadMarkdown(md, conversations.find(c => c.id === id)?.title ?? 'conversation');
  }, [activeConvId, messages, conversations]);

  const handleStop = useCallback(() => {
    teardownStreams();
    // Mark last message as no longer streaming
    updateLastMessage(msg => ({ ...msg, streaming: false }));
  }, [teardownStreams, updateLastMessage]);

  // Idle timeout for Ask and Convene: STREAM_IDLE_TIMEOUT_MS with nothing arriving ends
  // the wait. (The rule this replaces stopped every answer 60 s after it
  // began, however steadily it was still arriving.) What did arrive stays in
  // the thread and a line under it says why the answer stopped; a council's
  // panel stops reading as live.
  const handleIdleStop = useCallback(() => {
    teardownStreams();
    setCouncilPhase(phase => (phase === 'idle' || phase === 'done' ? phase : 'error'));
    const note: ChatMessageType = {
      id: makeId(),
      role: 'error',
      content: STREAM_IDLE_NOTE,
      timestamp: Date.now(),
    };
    setMessages(prev => withIdleStop(prev, note));
  }, [teardownStreams]);

  // The timer is not reset on every token. It sleeps until the earliest
  // moment the stream could have been silent for the whole window, then
  // looks at when the last token or event arrived and sleeps again if that
  // was more recent (`idleWaitMs`, lib/chatStream.ts).
  useEffect(() => {
    if (!streaming) return;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const look = () => {
      const last = streamActivityRef.current;
      // Poll and a question with an image are one request each: nothing
      // streams, so there is no silence to measure. They end when the
      // request does, or with Stop.
      if (last === null) return;
      const wait = idleWaitMs(last, Date.now());
      if (wait > 0) {
        timer = setTimeout(look, wait);
        return;
      }
      console.warn('nvHive: nothing arrived within the idle window — stopping the stream');
      handleIdleStop();
    };
    timer = setTimeout(look, STREAM_IDLE_TIMEOUT_MS);
    return () => clearTimeout(timer);
  }, [streaming, handleIdleStop]);

  const handleSubmit = useCallback(async (
    promptOverride?: string,
    attachments: ChatInputAttachment[] = []
  ) => {
    const prompt = (promptOverride ?? inputValue).trim();
    if (!prompt || streaming) return;
    const imageAttachments = attachments
      .filter(att => att.isImage)
      .map(att => ({
        name: att.name,
        content: att.content,
        mime_type: att.mimeType,
        is_image: true,
      }));
    const hasImageAttachments = imageAttachments.length > 0;

    // The model this turn goes to. A switch confirmed in the gate below
    // applies to this turn as well as to the picker.
    let turnModel = selectedModel;

    // Pre-flight health gate: in 'single' mode, if the user has a
    // specific model selected and its backing provider is currently
    // offline, warn them inline instead of firing a query that will
    // just error out. Local models (ollama) are always considered
    // connected since they don't route through the advisor health
    // system. This catches the "I selected gpt-4o but OpenAI is
    // rate-limited" failure mode before it wastes a round trip.
    if (mode === 'single' && selectedModel && providerHealth.length > 0) {
      const modelInfo = models.find(m => m.model_id === selectedModel);
      if (modelInfo && !modelInfo.is_local) {
        const providerStatus = providerHealth.find(p => p.name === modelInfo.provider);
        if (providerStatus && !providerStatus.healthy) {
          const firstHealthy = models.find(m => {
            if (m.is_local) return true;
            const h = providerHealth.find(p => p.name === m.provider);
            return h?.healthy;
          });
          const message = firstHealthy
            ? `${modelInfo.provider} is offline. Switch to ${firstHealthy.display_name}?`
            : `${modelInfo.provider} is offline and no healthy advisors are available. Check /v1/advisors.`;
          // Non-blocking: browser confirm() is synchronous but keeps
          // the fix contained to this one line. A nicer inline toast
          // could replace this later without changing the logic.
          if (typeof window !== 'undefined' && !window.confirm(
            `${message}\n\n` +
            `OK = switch and submit, Cancel = abort.`
          )) {
            return;
          }
          if (firstHealthy) {
            turnModel = firstHealthy.model_id;
            setPickedModel(firstHealthy.model_id);
          }
        }
      }
    }

    const userMsg: ChatMessageType = {
      id: makeId(),
      role: 'user',
      content: prompt,
      timestamp: Date.now(),
    };
    setMessages(prev => [...prev, userMsg]);
    setInputValue('');
    setStreaming(true);
    // The idle timeout counts silence from here, then from each token or
    // event (`alive`).
    streamActivityRef.current = Date.now();
    const alive = () => {
      streamActivityRef.current = Date.now();
    };

    // Ensure we have a conversation. Created server-side on the first
    // message; if the API is unreachable the thread stays in this tab.
    let convId = activeConvId;
    if (!convId) {
      const created = await createConversation(titleFromMessage(prompt), mode);
      if (created) {
        convId = created.id;
        setConversations(prev => [created, ...prev.filter(c => c.id !== created.id)]);
      } else {
        convId = makeId();
        ephemeralIdsRef.current.add(convId);
      }
      setActiveConvId(convId);
    }
    persistMessage(convId, userMsg);

    const finishAssistant = (assistantMsgId: string, finalMsg: ChatMessageType) => {
      setMessages(prev => prev.map(m => m.id === assistantMsgId ? finalMsg : m));
      persistMessage(convId!, finalMsg);
    };
    const failAssistant = (assistantMsgId: string, err: string) => {
      const errMsg: ChatMessageType = { id: assistantMsgId, role: 'error', content: err, timestamp: Date.now() };
      setMessages(prev => prev.map(m => m.id === assistantMsgId ? errMsg : m));
    };

    if (mode === 'single') {
      // Asking with the default model makes it the person's model: from here
      // the health poll no longer moves the picker to another one. Not while
      // health is still unknown — that default is only a placeholder.
      if (turnModel && providerHealth.length > 0) setPickedModel(turnModel);
      const assistantMsgId = makeId();
      const assistantMsg: ChatMessageType = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        streaming: true,
        mode: 'single',
        timestamp: Date.now(),
      };
      setMessages(prev => [...prev, assistantMsg]);

      if (hasImageAttachments) {
        // Vision requests go through the non-streaming endpoint: one
        // request, so the idle timeout has nothing to watch.
        streamActivityRef.current = null;
        try {
          const resp = await query(prompt, {
            ...modelRequest(models, turnModel),
            attachments: imageAttachments,
          });
          setStreaming(false);
          stopStreamRef.current = null;
          finishAssistant(assistantMsgId, {
            id: assistantMsgId,
            role: 'assistant',
            content: resp.content,
            streaming: false,
            mode: 'single',
            provider: resp.provider,
            model: resp.model,
            tokens: resp.usage?.total_tokens,
            cost_usd: resp.cost_usd ?? null,
            cost_known: resp.cost_known,
            latency_ms: resp.latency_ms,
            timestamp: Date.now(),
          });
        } catch (error) {
          setStreaming(false);
          stopStreamRef.current = null;
          failAssistant(assistantMsgId, error instanceof Error ? error.message : String(error));
        }
        return;
      }

      const stop = queryStream(
        // A local model is asked of Ollama by name (`modelRequest`); a cloud
        // model goes out by id alone, as before.
        { prompt, stream: true, ...modelRequest(models, turnModel) },
        (chunk) => {
          alive();
          setMessages(prev =>
            prev.map(m => m.id === assistantMsgId ? { ...m, content: chunk.accumulated } : m)
          );
        },
        (done) => {
          setStreaming(false);
          stopStreamRef.current = null;
          finishAssistant(assistantMsgId, {
            id: assistantMsgId,
            role: 'assistant',
            content: done.content,
            streaming: false,
            mode: 'single',
            provider: done.provider,
            model: done.model,
            tokens: done.usage?.total_tokens,
            cost_usd: done.cost_usd ?? null,
            cost_known: done.cost_known,
            timestamp: Date.now(),
          });
        },
        (err) => {
          setStreaming(false);
          stopStreamRef.current = null;
          failAssistant(assistantMsgId, err);
        }
      );
      stopStreamRef.current = stop;

    } else if (mode === 'council') {
      // Use WebSocket streaming for council
      setRightPanelOpen(true);
      resetCouncilState();
      setCouncilPhase('connecting');

      const assistantMsgId = makeId();
      const placeholderMsg: ChatMessageType = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        streaming: true,
        mode: 'council',
        timestamp: Date.now(),
      };
      setMessages(prev => [...prev, placeholderMsg]);
      completedCostRef.current = 0;
      synthesisContentRef.current = '';

      const ws = streamCouncil(
        { prompt, ...councilRequestOptions(councilOptions) },
        {
          onStart: (data: WsCouncilStart) => {
            alive();
            const order = data.members.map(m =>
              m.persona ? `${m.provider}:${m.persona}` : m.provider
            );
            const states: Record<string, MemberStreamState> = {};
            const modelMap: Record<string, string> = {};
            data.members.forEach(m => {
              const label = m.persona ? `${m.provider}:${m.persona}` : m.provider;
              modelMap[label] = m.model;
              states[label] = {
                label,
                provider: m.provider,
                persona: m.persona ?? '',
                status: 'waiting',
                accumulated: '',
                tokens: 0,
                cost: '0',
                latency_ms: 0,
                elapsedMs: 0,
              };
            });
            setMemberOrder(order);
            memberModelByLabelRef.current = modelMap;
            updateMemberStates(states);
            setCouncilPhase('streaming');
          },
          onMemberStart: (member) => {
            alive();
            updateMemberStates(prev => ({
              ...prev,
              [member]: {
                ...(prev[member] ?? {
                  label: member,
                  provider: member.split(':')[0],
                  persona: member.includes(':') ? member.split(':').slice(1).join(':') : '',
                  tokens: 0, cost: '0', latency_ms: 0, elapsedMs: 0, accumulated: '',
                }),
                status: 'streaming',
              },
            }));
          },
          onMemberChunk: (member, _delta, accumulated) => {
            alive();
            updateMemberStates(prev => ({
              ...prev,
              [member]: { ...(prev[member] ?? { label: member, provider: member.split(':')[0], persona: '', tokens: 0, cost: '0', latency_ms: 0, elapsedMs: 0 }), accumulated, status: 'streaming' },
            }));
          },
          onMemberComplete: (member, content, tokens, cost, latency, costKnown) => {
            alive();
            updateMemberStates(prev => ({
              ...prev,
              [member]: { ...(prev[member] ?? { label: member, provider: member.split(':')[0], persona: '', accumulated: '', elapsedMs: 0 }), status: 'complete', accumulated: content, tokens, cost, cost_known: costKnown, latency_ms: latency },
            }));
            completedCostRef.current += parseFloat(cost) || 0;
          },
          onMemberFailed: (member, err) => {
            alive();
            updateMemberStates(prev => ({
              ...prev,
              [member]: { ...(prev[member] ?? { label: member, provider: member.split(':')[0], persona: '', accumulated: '', tokens: 0, cost: '0', latency_ms: 0, elapsedMs: 0 }), status: 'failed', error: err },
            }));
          },
          onSynthesisStart: () => {
            alive();
            setCouncilPhase('synthesis');
            setSynthesisStatus('streaming');
            synthesisContentRef.current = '';
          },
          onSynthesisChunk: (_delta, accumulated) => {
            alive();
            synthesisContentRef.current = accumulated;
            setSynthesisContent(accumulated);
            // Update the main message with synthesis content as it streams
            setMessages(prev =>
              prev.map(m => m.id === assistantMsgId ? { ...m, content: accumulated } : m)
            );
          },
          onSynthesisComplete: (content, _tokens, cost) => {
            alive();
            synthesisContentRef.current = content;
            setSynthesisContent(content);
            setSynthesisStatus('complete');
            completedCostRef.current += parseFloat(cost) || 0;
            // Lock the final content into the assistant message now —
            // before onComplete races in with its stale closure.
            setMessages(prev =>
              prev.map(m => m.id === assistantMsgId ? { ...m, content } : m)
            );
          },
          onComplete: (totalCost, _totalLatency, _quorumMet, costKnown) => {
            setCouncilPhase('done');
            setStreaming(false);
            wsRef.current = null;

            const memberStatesSnapshot = Object.fromEntries(
              Object.entries(memberStatesRef.current).map(([label, state]) => [
                label,
                {
                  content: state.accumulated,
                  provider: state.provider,
                  model: memberModelByLabelRef.current[label] ?? state.provider,
                  tokens: state.tokens,
                  cost: state.cost,
                  cost_known: state.cost_known,
                  latency_ms: state.latency_ms,
                },
              ])
            ) as Record<string, { content: string; provider: string; model: string; tokens: number; cost: string; cost_known?: boolean; latency_ms?: number }>;
            // Read from the ref so we get the live synthesis, not the
            // closure value captured when handleSubmit was built.
            const finalContent = synthesisContentRef.current;
            finishAssistant(assistantMsgId, {
              id: assistantMsgId,
              role: 'assistant',
              content: finalContent,
              streaming: false,
              mode: 'council',
              cost_usd: totalCost,
              cost_known: costKnown,
              timestamp: Date.now(),
              council_data: {
                member_responses: memberStatesSnapshot,
                synthesis: finalContent,
                total_cost: totalCost,
                cost_known: costKnown,
                member_order: Object.keys(memberStatesSnapshot),
              },
            });
          },
          onError: (err) => {
            setCouncilPhase('error');
            setStreaming(false);
            wsRef.current = null;
            failAssistant(assistantMsgId, err);
          },
        }
      );
      wsRef.current = ws;

    } else if (mode === 'compare') {
      // Non-streaming compare
      const assistantMsgId = makeId();
      const placeholderMsg: ChatMessageType = {
        id: assistantMsgId,
        role: 'assistant',
        content: 'Polling advisors...',
        streaming: true,
        mode: 'compare',
        timestamp: Date.now(),
      };
      setMessages(prev => [...prev, placeholderMsg]);
      // One request, nothing streams: the idle timeout has nothing to watch.
      streamActivityRef.current = null;

      try {
        const result = await compare(prompt);
        const compareData: NonNullable<ChatMessageType['compare_data']> = {};
        for (const [provider, resp] of Object.entries(result)) {
          compareData[provider] = {
            content: resp.content,
            model: resp.model,
            tokens: resp.usage?.total_tokens,
            cost_usd: resp.cost_usd,
            cost_known: resp.cost_known,
            latency_ms: resp.latency_ms,
            cache_hit: resp.cache_hit,
          };
        }
        finishAssistant(assistantMsgId, {
          id: assistantMsgId,
          role: 'assistant',
          content: '',
          streaming: false,
          mode: 'compare',
          compare_data: compareData,
          timestamp: Date.now(),
        });
      } catch (err) {
        failAssistant(assistantMsgId, err instanceof Error ? err.message : 'Compare failed');
      } finally {
        setStreaming(false);
      }
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inputValue, streaming, activeConvId, mode, selectedModel, models, councilOptions, persistMessage]);

  // ─── Share / export conversation ─────────────────────────────────────────────

  const handleShare = useCallback(() => {
    if (messages.length === 0) return;
    const flat = messages.map(m => ({ ...m, content: messageText(m) }));
    const md = exportConversationMarkdown(flat, advisorLabel(flat), new Date().toISOString().slice(0, 10));
    navigator.clipboard.writeText(md).then(() => {
      setShareToast(true);
      setTimeout(() => setShareToast(false), 2500);
    }).catch(() => {});
  }, [messages]);

  // ─── Global keyboard shortcut subscriptions ──────────────────────────────────
  const { onShortcut } = useUIShell();

  useEffect(() => {
    const unsubs = [
      onShortcut('new-chat',       () => handleNewChat()),
      onShortcut('mode-ask',       () => handleModeChange('single')),
      onShortcut('mode-convene',   () => handleModeChange('council')),
      onShortcut('mode-poll',      () => handleModeChange('compare')),
      onShortcut('stop-generation', () => handleStop()),
      onShortcut('copy-last-response', () => {
        const last = messages.slice().reverse().find(m => m.role === 'assistant');
        if (last?.content) {
          navigator.clipboard.writeText(last.content).catch(() => {});
        }
      }),
    ];
    return () => unsubs.forEach(fn => fn());
  }, [onShortcut, handleNewChat, handleModeChange, handleStop, messages]);

  // Listen for model switch events dispatched by GlobalModals
  useEffect(() => {
    const handler = (e: Event) => {
      const { modelId } = (e as CustomEvent<{ modelId: string }>).detail;
      if (modelId) setPickedModel(modelId);
    };
    window.addEventListener('hive:switch-model', handler);
    return () => window.removeEventListener('hive:switch-model', handler);
  }, []);

  const showRightPanel = rightPanelOpen && mode === 'council';
  const hasCouncilActivity = memberOrder.length > 0 || councilPhase !== 'idle';
  const activeTitle = activeConvId
    ? conversations.find(c => c.id === activeConvId)?.title
      ?? (messages.find(m => m.role === 'user')?.content ? titleFromMessage(messages.find(m => m.role === 'user')!.content) : 'Chat')
    : null;

  return (
    // pt-6 clears the SystemConsole's collapsed strip (24px, fixed at the top on
    // every page); without it the chat home's own bar — mode switch, pills — sat
    // under that strip.
    <div className="flex h-screen overflow-hidden pt-6 bg-[#ffffff] dark:bg-[#0a0a0a]">
      {/* Mobile sidebar overlay */}
      {mobileSidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 md:hidden"
          onClick={() => setMobileSidebarOpen(false)}
        />
      )}

      {/* Sidebar — server conversation list */}
      <div className={`
        md:relative md:translate-x-0 md:flex
        fixed inset-y-0 left-0 z-50 transition-transform duration-200
        ${mobileSidebarOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}
      `}>
        <Sidebar
          topOffset={false}
          conversations={conversations}
          activeConversationId={activeConvId}
          onNewChat={() => { handleNewChat(); setMobileSidebarOpen(false); }}
          onSelectConversation={(id) => { handleSelectConversation(id); setMobileSidebarOpen(false); }}
          onRenameConversation={handleRenameConversation}
          onDeleteConversation={handleDeleteConversation}
          onPinConversation={handlePinConversation}
          onExportConversation={handleExportConversation}
        />
      </div>

      {/* Main area */}
      <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
        {/* Top bar */}
        <div className="flex items-center px-3 h-11 border-b border-[#e5e5e5] bg-white flex-shrink-0 gap-2 dark:bg-[#0a0a0a] dark:border-[#262626]">
          {/* Hamburger — mobile only */}
          <button
            className="md:hidden flex-shrink-0 w-8 h-8 flex items-center justify-center text-[#a3a3a3] hover:text-[#76B900] transition-colors dark:text-[#737373]"
            onClick={() => setMobileSidebarOpen(true)}
            title="Open sidebar"
          >
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M4 6h16M4 12h16M4 18h16" />
            </svg>
          </button>

          <div className="flex items-center gap-2 flex-1 min-w-0">
            <span className="hidden sm:inline text-[10px] font-mono font-bold uppercase tracking-[0.22em] text-[#76B900]">
              NVHIVE
            </span>
            <span className="hidden sm:inline text-[#333333] dark:text-[#525252]">/</span>
            <span className="text-xs font-mono text-[#a3a3a3] truncate dark:text-[#737373]">
              {activeTitle ?? 'NVIDIA AI Workspace'}
            </span>
          </div>
          <select
            value={mode}
            onChange={e => handleModeChange(e.target.value as ChatMode)}
            aria-label="Chat mode"
            className="sm:hidden rounded-md border border-[#e5e5e5] bg-[#fafafa] px-1.5 py-0.5 text-[10px] font-mono text-[#0a0a0a] dark:border-[#262626] dark:bg-[#141414] dark:text-[#fafafa]"
          >
            {MODE_TABS.map(tab => (
              <option key={tab.mode} value={tab.mode}>
                {tab.label}
              </option>
            ))}
          </select>
          {/* Mode switch (0.47 S2): Wizard is the default; Ask, Convene and
              Poll are the other modes of this one home. */}
          <div
            className="hidden sm:flex items-center rounded-md border border-[#e5e5e5] bg-[#fafafa] p-0.5 text-[10px] font-mono dark:border-[#262626] dark:bg-[#141414]"
            role="tablist"
            aria-label="Chat mode"
          >
            {MODE_TABS.map(tab => (
              <button
                key={tab.mode}
                role="tab"
                aria-selected={mode === tab.mode}
                onClick={() => handleModeChange(tab.mode)}
                title={tab.title}
                className={`px-2 py-0.5 rounded transition-colors ${
                  mode === tab.mode
                    ? 'bg-white text-[#0a0a0a] shadow-sm dark:bg-[#0a0a0a] dark:text-[#fafafa]'
                    : 'text-[#737373] hover:text-[#0a0a0a] dark:text-[#a3a3a3] dark:hover:text-[#fafafa]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2">
            <HardwareWidgetCompact />
            <SessionCostPill className="rounded-md border border-[#e5e5e5] bg-[#ffffff] px-2 py-0.5 dark:border-[#262626] dark:bg-[#0a0a0a]" />
            {/* Share button */}
            {messages.length > 0 && (
              <button
                onClick={handleShare}
                className="text-[10px] font-mono px-2 py-0.5 border border-[#d4d4d4] text-[#a3a3a3] hover:border-[#76B900]/30 hover:text-[#76B900] transition-colors flex items-center gap-1 dark:border-[#404040] dark:text-[#737373]"
                title="Export conversation as Markdown (copied to clipboard)"
              >
                <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
                  <path strokeLinecap="round" strokeLinejoin="round" d="M7.217 10.907a2.25 2.25 0 100 2.186m0-2.186c.18.324.283.696.283 1.093s-.103.77-.283 1.093m0-2.186l9.566-5.314m-9.566 7.5l9.566 5.314m0 0a2.25 2.25 0 103.935 2.186 2.25 2.25 0 00-3.935-2.186zm0-12.814a2.25 2.25 0 103.933-2.185 2.25 2.25 0 00-3.933 2.185z" />
                </svg>
                <span className="hidden sm:inline">Share</span>
              </button>
            )}
            {mode === 'council' && (
              <button
                onClick={() => setRightPanelOpen(prev => !prev)}
                className={`text-[10px] font-mono px-2 py-0.5 border transition-colors ${
                  rightPanelOpen
                    ? 'border-[#76B900]/40 bg-[#76B900]/10 text-[#76B900]'
                    : 'border-[#d4d4d4] text-[#a3a3a3] hover:border-[#76B900]/30 hover:text-[#76B900]'
                }`}
                title="Toggle hive panel"
              >
                Panel
              </button>
            )}
          </div>
        </div>

        {/* Share toast */}
        {shareToast && (
          <div className="fixed bottom-24 left-1/2 -translate-x-1/2 z-50 px-4 py-2 bg-[#76B900] text-black text-xs font-mono font-bold uppercase tracking-wider shadow-lg animate-fade-in pointer-events-none">
            Copied to clipboard!
          </div>
        )}
        {persistWarning && (
          <div className="fixed bottom-24 left-1/2 -translate-x-1/2 z-50 px-4 py-2 bg-[#d97706] text-black text-xs font-mono font-bold uppercase tracking-wider shadow-lg animate-fade-in pointer-events-none">
            History not saved — this turn lives only in this tab
          </div>
        )}

        {/* Chat + right panel */}
        <div className="flex flex-1 overflow-hidden">
          {/* Chat area */}
          <div className="flex flex-col flex-1 min-w-0 overflow-hidden">
            {mode === 'wizard' ? (
              /* One chat home (0.47 S2): the Wizard owns its thread, composer
                 and cards; `?c=<id>` resumes a thread. The key is NOT the active
                 conversation id: the thread creates its conversation on the
                 first message, and a key that followed it would remount the
                 thread while the first answer streams. */
              <Suspense fallback={null}>
                <WizardThread key={wizardThread.key} conversationParam="c" />
              </Suspense>
            ) : (
            <>
            {/* Messages */}
            <div className="flex-1 overflow-y-auto py-4">
              {messages.length === 0 ? (
                <EmptyState
                  models={models}
                  providerHealth={providerHealth}
                  selectedModel={selectedModel}
                  onPrompt={p => {
                    setInputValue(p);
                    // Small delay to let state update, then focus
                    setTimeout(() => {
                      const ta = document.querySelector('textarea');
                      ta?.focus();
                    }, 50);
                  }}
                />
              ) : (
                <>
                  {messages.map(msg => (
                    <ChatMessage key={msg.id} message={msg} />
                  ))}
                  {/* Convene: also show expert panel inline when right panel closed */}
                  {mode === 'council' && !showRightPanel && hasCouncilActivity && (
                    <div className="mx-4 mt-2 border border-[#76B900]/20 bg-white dark:bg-[#0a0a0a]">
                      <LiveCouncilPanel
                        memberOrder={memberOrder}
                        memberStates={memberStates}
                        synthesisContent={synthesisContent}
                        synthesisStatus={synthesisStatus}
                        phase={councilPhase}
                      />
                    </div>
                  )}
                  <div ref={messagesEndRef} />
                </>
              )}
            </div>

            {/* Input bar */}
            <ChatInput
              value={inputValue}
              onChange={setInputValue}
              onSubmit={handleSubmit}
              onStop={handleStop}
              mode={mode}
              onModeChange={handleModeChange}
              selectedModel={selectedModel}
              onModelChange={setPickedModel}
              models={models}
              providerHealth={providerHealth}
              streaming={streaming}
            />
            </>
            )}
          </div>

          {/* Right panel — council settings + live experts */}
          {showRightPanel && (
            <div className="w-80 flex-shrink-0 border-l border-[#e5e5e5] bg-white overflow-y-auto animate-slide-in-right dark:bg-[#0a0a0a] dark:border-[#262626]">
              <CouncilAdvancedDrawer
                options={councilOptions}
                onChange={setCouncilOptions}
                providerHealth={providerHealth}
                disabled={streaming}
              />
              {hasCouncilActivity ? (
                <LiveCouncilPanel
                  memberOrder={memberOrder}
                  memberStates={memberStates}
                  synthesisContent={synthesisContent}
                  synthesisStatus={synthesisStatus}
                  phase={councilPhase}
                />
              ) : (
                <div className="p-6 flex flex-col items-center justify-center text-center max-w-xs mx-auto">
                  <div className="mb-3 h-8 w-8 border border-[#d4d4d4] bg-[#ffffff] rounded dark:bg-[#0a0a0a] dark:border-[#404040]" />
                  <div className="text-xs font-mono text-[#a3a3a3] uppercase tracking-wider mb-1 dark:text-[#737373]">
                    Convene Mode
                  </div>
                  <div className="text-sm font-semibold text-[#0a0a0a] mb-2 leading-snug dark:text-[#fafafa]">
                    Ask 3+ models in parallel, get a synthesized answer
                  </div>
                  <div className="text-[11px] text-[#525252] leading-relaxed mb-3 dark:text-[#a3a3a3]">
                    Best for decisions that need a second opinion: code review,
                    architecture choices, debugging hard bugs, or anything where
                    &ldquo;what would another expert say?&rdquo; matters.
                  </div>
                  <div className="text-[10px] font-mono text-[#737373] leading-relaxed dark:text-[#a3a3a3]">
                    Type your question below and your selected providers will
                    deliberate in this panel. Open Advanced above to pick a
                    preset, strategy, or per-provider weights.
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
