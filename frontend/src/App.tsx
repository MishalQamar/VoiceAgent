import { useEffect, useRef, useState } from 'react';

import './App.css';

const VOICE_WEBSOCKET_URL =
  import.meta.env.VITE_VOICE_WEBSOCKET_URL ??
  'ws://localhost:8000/ws/voice';

const OUTPUT_SAMPLE_RATE = 24_000;
const CHUNK_DURATION_MS = 20;
const BARGE_IN_MIN_THRESHOLD = 0.09;
const BARGE_IN_REQUIRED_FRAMES = 11;
const BARGE_IN_GRACE_MS = 350;

type ConnectionStatus =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'error';

type VoiceActivity = 'idle' | 'speaking' | 'processing';

type AgentStatus = 'idle' | 'thinking' | 'responding' | 'error';

type TTSPlaybackStatus =
  | 'idle'
  | 'decoding'
  | 'speaking'
  | 'error';

type MicrophoneSettings = {
  inputSampleRate: number;
  outputSampleRate: number;
  channels: number;
  echoCancellation: boolean;
  noiseSuppression: boolean;
  autoGainControl: boolean;
};

type TranscriptMessage = {
  itemId: string | null;
  text: string;
};

type AgentMessage = {
  turnId: string | null;
  text: string;
};

type ToolUsage = {
  turnId: string | null;
  toolName: string;
};

type ASRInformation = {
  provider: string;
  model: string;
  sampleRate: number;
  connectionTimeMs: number;
};

type AudioWorkletChunkMessage = {
  type: 'audio-chunk';
  audioBuffer: ArrayBuffer;
  inputSampleRate: number;
  outputSampleRate: number;
  sampleCount: number;
};

type TurnMetrics = {
  turnId: string;
  createdAt: string;
  status: 'running' | 'completed' | 'cancelled';

  asrFinalizationMs: number | null;

  llmTtftMs: number | null;
  llmToFirstSentenceMs: number | null;
  sentenceBufferMs: number | null;
  llmTotalMs: number | null;

  toolTotalMs: number;

  ttsFirstChunkMs: number | null;
  ttsTotalMs: number;

  transcriptToAudioSentMs: number | null;
  speechStoppedToAudioSentMs: number | null;

  clientDecodeMs: number | null;
  clientQueueWaitMs: number | null;
  clientAudioPipelineMs: number | null;
  browserTtfaMs: number | null;
  estimatedOutputLatencyMs: number | null;
};

type TTSAudioMetadata = {
  type: 'tts.audio';
  turnId: string | null;
  sequence: number;
  mediaType: string;
  voice: string;
  synthesisMs: number;
  byteLength: number;
  sessionElapsedMs: number;
};

type TTSAudioQueueItem = {
  metadata: TTSAudioMetadata;
  audioBuffer: ArrayBuffer;
  binaryReceivedAtMs: number;
};

type ServerMessage =
  | {
      type: 'session.ready';
      conversationId: string;
      asr: ASRInformation;
    }
  | {
      type: 'audio.started';
      sessionElapsedMs?: number;
    }
  | {
      type: 'audio.stopped';
      sessionElapsedMs?: number;
    }
  | {
      type: 'vad.speech_started';
      itemId: string | null;
      audioStartMs: number;
      interrupted: boolean;
      sessionElapsedMs: number;
    }
  | {
      type: 'vad.speech_stopped';
      itemId: string | null;
      audioEndMs: number;
      sessionElapsedMs: number;
    }
  | {
      type: 'transcript.delta';
      itemId: string | null;
      delta: string;
      isFirstDelta: boolean;
      sessionElapsedMs: number;
    }
  | {
      type: 'transcript.completed';
      itemId: string | null;
      transcript: string;
      asrFinalizationMs: number | null;
      sessionElapsedMs: number;
    }
  | {
      type: 'asr.error';
      message: string;
    }
  | {
      type: 'llm.started';
      turnId: string | null;
      conversationId: string;
      sessionElapsedMs: number;
    }
  | {
      type: 'llm.delta';
      turnId: string | null;
      text: string;
      sessionElapsedMs: number;
    }
  | {
      type: 'llm.completed';
      turnId: string | null;
      text: string;
      sessionElapsedMs: number;
    }
  | {
      type: 'llm.error';
      turnId: string | null;
      message: string;
      sessionElapsedMs: number;
    }
  | {
      type: 'tool.used';
      turnId: string | null;
      toolName: string;
      sessionElapsedMs: number;
    }
  | TTSAudioMetadata
  | {
      type: 'tts.error';
      turnId: string | null;
      sequence: number;
      message: string;
      sessionElapsedMs: number;
    }
  | {
      type: 'session.error';
      message: string;
    }
  | {
      type: 'turn.metrics.backend' | 'turn.metrics';
      metrics: TurnMetrics;
    };

function formatBytes(bytes: number): string {
  if (bytes < 1_024) {
    return `${bytes} bytes`;
  }

  if (bytes < 1_024 * 1_024) {
    return `${(bytes / 1_024).toFixed(2)} KB`;
  }

  return `${(bytes / (1_024 * 1_024)).toFixed(2)} MB`;
}

function calculateRms(
  analyser: AnalyserNode,
  samples: Float32Array<ArrayBuffer>,
): number {
  analyser.getFloatTimeDomainData(samples);

  let sumOfSquares = 0;

  for (const sample of samples) {
    sumOfSquares += sample * sample;
  }

  return Math.sqrt(sumOfSquares / samples.length);
}

function App() {
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>('disconnected');

  const [isCapturing, setIsCapturing] = useState(false);

  const [microphoneSettings, setMicrophoneSettings] =
    useState<MicrophoneSettings | null>(null);

  const [audioChunksCreated, setAudioChunksCreated] = useState(0);

  const [audioChunksSent, setAudioChunksSent] = useState(0);

  const [audioBytesSent, setAudioBytesSent] = useState(0);

  const [lastChunkSamples, setLastChunkSamples] = useState(0);

  const [voiceActivity, setVoiceActivity] =
    useState<VoiceActivity>('idle');

  const [partialTranscript, setPartialTranscript] = useState('');

  const [transcripts, setTranscripts] = useState<TranscriptMessage[]>(
    [],
  );

  const [agentStatus, setAgentStatus] = useState<AgentStatus>('idle');

  const [agentPartial, setAgentPartial] = useState('');

  const [agentMessages, setAgentMessages] = useState<AgentMessage[]>(
    [],
  );

  const [agentError, setAgentError] = useState('');

  const [toolUsage, setToolUsage] = useState<ToolUsage | null>(null);

  const [wasInterrupted, setWasInterrupted] = useState(false);

  const [queuedTTSAudioCount, setQueuedTTSAudioCount] = useState(0);

  const [ttsPlaybackStatus, setTTSPlaybackStatus] =
    useState<TTSPlaybackStatus>('idle');

  const [applicationError, setApplicationError] = useState('');

  const [asrInformation, setAsrInformation] =
    useState<ASRInformation | null>(null);

  const [noiseFloor, setNoiseFloor] = useState(0);

  const [isCalibratingNoise, setIsCalibratingNoise] = useState(false);

  const [latestMetrics, setLatestMetrics] =
    useState<TurnMetrics | null>(null);

  const socketRef = useRef<WebSocket | null>(null);

  const pendingTTSMetadataRef = useRef<TTSAudioMetadata | null>(null);

  const ttsAudioQueueRef = useRef<TTSAudioQueueItem[]>([]);

  const isPlayingTTSRef = useRef(false);

  const currentTTSSourceRef = useRef<AudioBufferSourceNode | null>(
    null,
  );

  const ttsPlaybackGenerationRef = useRef(0);

  const currentTTSTurnIdRef = useRef<string | null>(null);

  const cancelledTTSTurnIdsRef = useRef<Set<string>>(new Set());

  const speechStoppedAtRef = useRef<Map<string, number>>(new Map());

  const mediaStreamRef = useRef<MediaStream | null>(null);

  const audioContextRef = useRef<AudioContext | null>(null);

  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(
    null,
  );

  const micAnalyserRef = useRef<AnalyserNode | null>(null);

  const micSamplesRef = useRef<Float32Array<ArrayBuffer> | null>(null);

  const noiseFloorRef = useRef(0);

  const bargeInFrameCountRef = useRef(0);

  const bargeInAnimationFrameRef = useRef<number | null>(null);

  const ttsPlaybackStartedAtRef = useRef(0);

  const bargeInPlaybackTurnIdRef = useRef<string | null>(null);

  const workletNodeRef = useRef<AudioWorkletNode | null>(null);

  const silentGainNodeRef = useRef<GainNode | null>(null);

  async function calibrateBackgroundNoise(
    analyser: AnalyserNode,
    samples: Float32Array<ArrayBuffer>,
  ): Promise<void> {
    setIsCalibratingNoise(true);

    const measuredLevels: number[] = [];
    const calibrationStartedAt = performance.now();

    while (performance.now() - calibrationStartedAt < 500) {
      const level = calculateRms(analyser, samples);

      measuredLevels.push(level);

      await new Promise<void>((resolve) => {
        window.setTimeout(resolve, 30);
      });
    }

    const totalLevel = measuredLevels.reduce(
      (total, level) => total + level,
      0,
    );

    const measuredNoiseFloor =
      measuredLevels.length > 0
        ? totalLevel / measuredLevels.length
        : 0;

    noiseFloorRef.current = measuredNoiseFloor;
    setNoiseFloor(measuredNoiseFloor);
    setIsCalibratingNoise(false);
  }

  function handleConfirmedBargeIn(): void {
    const turnId = currentTTSTurnIdRef.current;

    if (!turnId) {
      return;
    }

    console.log('Confirmed local barge-in', {
      turnId,
    });

    cancelledTTSTurnIdsRef.current.add(turnId);
    ttsPlaybackGenerationRef.current += 1;
    ttsAudioQueueRef.current = [];
    setQueuedTTSAudioCount(0);

    pendingTTSMetadataRef.current = null;

    const currentSource = currentTTSSourceRef.current;

    currentTTSSourceRef.current = null;

    if (currentSource) {
      try {
        currentSource.stop();
      } catch {
        // It may already have finished.
      }
    }

    isPlayingTTSRef.current = false;
    bargeInFrameCountRef.current = 0;
    bargeInPlaybackTurnIdRef.current = null;

    const socket = socketRef.current;

    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(
        JSON.stringify({
          type: 'assistant.cancel',
          turnId,
        }),
      );
    }

    currentTTSTurnIdRef.current = null;
    setTTSPlaybackStatus('idle');
    setWasInterrupted(true);
  }

  function monitorBargeIn(): void {
    const analyser = micAnalyserRef.current;
    const samples = micSamplesRef.current;

    const assistantIsSpeaking = currentTTSSourceRef.current !== null;

    if (!analyser || !samples || !assistantIsSpeaking) {
      bargeInFrameCountRef.current = 0;
      bargeInAnimationFrameRef.current =
        requestAnimationFrame(monitorBargeIn);
      return;
    }

    const timeSincePlaybackStarted =
      performance.now() - ttsPlaybackStartedAtRef.current;

    if (timeSincePlaybackStarted < BARGE_IN_GRACE_MS) {
      bargeInFrameCountRef.current = 0;
      bargeInAnimationFrameRef.current =
        requestAnimationFrame(monitorBargeIn);
      return;
    }

    const micLevel = calculateRms(analyser, samples);

    const calibratedThreshold = noiseFloorRef.current * 2 + 0.01;

    const effectiveThreshold = Math.max(
      BARGE_IN_MIN_THRESHOLD,
      calibratedThreshold,
    );

    if (micLevel > effectiveThreshold) {
      bargeInFrameCountRef.current += 1;
    } else {
      bargeInFrameCountRef.current = Math.max(
        0,
        bargeInFrameCountRef.current - 1,
      );
    }

    if (bargeInFrameCountRef.current >= BARGE_IN_REQUIRED_FRAMES) {
      handleConfirmedBargeIn();
    }

    bargeInAnimationFrameRef.current =
      requestAnimationFrame(monitorBargeIn);
  }

  function releaseAudioResources(): void {
    if (bargeInAnimationFrameRef.current !== null) {
      cancelAnimationFrame(bargeInAnimationFrameRef.current);
      bargeInAnimationFrameRef.current = null;
    }

    bargeInFrameCountRef.current = 0;
    bargeInPlaybackTurnIdRef.current = null;

    if (workletNodeRef.current) {
      workletNodeRef.current.port.onmessage = null;
      workletNodeRef.current.disconnect();
      workletNodeRef.current = null;
    }

    if (sourceNodeRef.current) {
      sourceNodeRef.current.disconnect();
      sourceNodeRef.current = null;
    }

    if (micAnalyserRef.current) {
      micAnalyserRef.current.disconnect();
      micAnalyserRef.current = null;
    }

    micSamplesRef.current = null;

    if (silentGainNodeRef.current) {
      silentGainNodeRef.current.disconnect();
      silentGainNodeRef.current = null;
    }

    if (mediaStreamRef.current) {
      for (const track of mediaStreamRef.current.getTracks()) {
        track.stop();
      }

      mediaStreamRef.current = null;
    }

    const audioContext = audioContextRef.current;

    if (audioContext && audioContext.state !== 'closed') {
      void audioContext.close();
    }

    audioContextRef.current = null;

    setIsCapturing(false);
    setIsCalibratingNoise(false);
    setVoiceActivity('idle');
  }

  function interruptTTSPlayback(): boolean {
    const hasActiveAudio =
      isPlayingTTSRef.current ||
      ttsAudioQueueRef.current.length > 0 ||
      pendingTTSMetadataRef.current !== null;

    if (!hasActiveAudio) {
      return false;
    }

    const interruptedTurnId =
      currentTTSTurnIdRef.current ??
      pendingTTSMetadataRef.current?.turnId ??
      ttsAudioQueueRef.current[0]?.metadata.turnId ??
      null;

    if (interruptedTurnId) {
      cancelledTTSTurnIdsRef.current.add(interruptedTurnId);
    }

    ttsPlaybackGenerationRef.current += 1;
    ttsAudioQueueRef.current = [];
    setQueuedTTSAudioCount(0);

    const currentSource = currentTTSSourceRef.current;

    if (currentSource) {
      try {
        currentSource.stop();
      } catch {
        // The source may already have stopped.
      }
    }

    currentTTSTurnIdRef.current = null;
    setTTSPlaybackStatus('idle');

    return true;
  }

  function handleServerMessage(message: ServerMessage): void {
    switch (message.type) {
      case 'session.ready':
        setAsrInformation(message.asr);
        setApplicationError('');
        break;

      case 'audio.started':
        setIsCapturing(true);
        break;

      case 'audio.stopped':
        setIsCapturing(false);
        setVoiceActivity('idle');
        break;

      case 'vad.speech_started': {
        setVoiceActivity('speaking');
        setPartialTranscript('');
        break;
      }

      case 'vad.speech_stopped': {
        if (message.itemId) {
          speechStoppedAtRef.current.set(
            message.itemId,
            performance.now(),
          );
        }

        setVoiceActivity('processing');
        break;
      }

      case 'transcript.delta':
        setPartialTranscript(
          (currentText) => currentText + message.delta,
        );
        break;

      case 'transcript.completed': {
        const completedTranscript = message.transcript.trim();

        setPartialTranscript('');
        setVoiceActivity('idle');

        if (completedTranscript) {
          setTranscripts((currentTranscripts) => [
            ...currentTranscripts,
            {
              itemId: message.itemId,
              text: completedTranscript,
            },
          ]);
        }

        break;
      }

      case 'asr.error':
        setApplicationError(message.message);
        setVoiceActivity('idle');
        break;

      case 'llm.started':
        setAgentStatus('thinking');
        setAgentPartial('');
        setAgentError('');
        setToolUsage(null);
        break;

      case 'llm.delta':
        setAgentStatus('responding');

        setAgentPartial((currentText) => currentText + message.text);

        break;

      case 'llm.completed':
        setAgentStatus('idle');
        setAgentPartial('');

        setAgentMessages((currentMessages) => [
          ...currentMessages,
          {
            turnId: message.turnId,
            text: message.text,
          },
        ]);

        break;

      case 'llm.error':
        setAgentStatus('error');
        setAgentPartial('');
        setAgentError(message.message);
        break;

      case 'tool.used':
        setToolUsage({
          turnId: message.turnId,
          toolName: message.toolName,
        });
        break;

      case 'tts.audio': {
        pendingTTSMetadataRef.current = message;

        const wasCancelled =
          message.turnId !== null &&
          cancelledTTSTurnIdsRef.current.has(message.turnId);

        if (!wasCancelled) {
          currentTTSTurnIdRef.current = message.turnId;
        }

        break;
      }

      case 'tts.error':
        setTTSPlaybackStatus('error');
        setAgentError(message.message);
        break;

      case 'session.error':
        setApplicationError(message.message);
        break;

      case 'turn.metrics.backend':
      case 'turn.metrics':
        setLatestMetrics(message.metrics);
        break;
    }
  }

  async function playNextTTSAudio(): Promise<void> {
    if (isPlayingTTSRef.current) {
      return;
    }

    const queueItem = ttsAudioQueueRef.current.shift();

    if (!queueItem) {
      setQueuedTTSAudioCount(0);
      setTTSPlaybackStatus('idle');
      return;
    }

    if (
      queueItem.metadata.turnId !== null &&
      cancelledTTSTurnIdsRef.current.has(
        queueItem.metadata.turnId,
      )
    ) {
      setQueuedTTSAudioCount(ttsAudioQueueRef.current.length);
      void playNextTTSAudio();
      return;
    }

    const playbackGeneration = ttsPlaybackGenerationRef.current;

    const audioContext = audioContextRef.current;

    if (!audioContext || audioContext.state === 'closed') {
      setTTSPlaybackStatus('error');
      setApplicationError('The browser audio context is not available.');
      return;
    }

    isPlayingTTSRef.current = true;
    setQueuedTTSAudioCount(ttsAudioQueueRef.current.length);
    setTTSPlaybackStatus('decoding');

    let source: AudioBufferSourceNode | null = null;

    try {
      if (audioContext.state === 'suspended') {
        await audioContext.resume();
      }

      const decodeStartedAtMs = performance.now();

      const decodedAudio = await audioContext.decodeAudioData(
        queueItem.audioBuffer.slice(0),
      );

      const decodeCompletedAtMs = performance.now();
      const decodeMs = decodeCompletedAtMs - decodeStartedAtMs;

      if (
        playbackGeneration !== ttsPlaybackGenerationRef.current ||
        (queueItem.metadata.turnId !== null &&
          cancelledTTSTurnIdsRef.current.has(
            queueItem.metadata.turnId,
          ))
      ) {
        return;
      }

      source = audioContext.createBufferSource();
      source.buffer = decodedAudio;
      source.connect(audioContext.destination);

      currentTTSSourceRef.current = source;
      setTTSPlaybackStatus('speaking');

      await new Promise<void>((resolve, reject) => {
        if (!source) {
          reject(new Error('Could not create the TTS audio source.'));
          return;
        }

        source.onended = () => {
          resolve();
        };

        try {
          const nextTurnId = queueItem.metadata.turnId;

          if (
            bargeInPlaybackTurnIdRef.current !== nextTurnId
          ) {
            bargeInPlaybackTurnIdRef.current = nextTurnId;
            ttsPlaybackStartedAtRef.current = performance.now();
            bargeInFrameCountRef.current = 0;
          }

          const playbackStartedAtMs = performance.now();
          const queueWaitMs =
            playbackStartedAtMs - decodeCompletedAtMs;
          const audioPipelineMs =
            playbackStartedAtMs - queueItem.binaryReceivedAtMs;

          source.start();

          if (
            queueItem.metadata.sequence === 0 &&
            queueItem.metadata.turnId !== null
          ) {
            const turnId = queueItem.metadata.turnId;
            const speechStoppedAtMs =
              speechStoppedAtRef.current.get(turnId);

            const browserTtfaMs =
              speechStoppedAtMs === undefined
                ? null
                : playbackStartedAtMs - speechStoppedAtMs;

            const estimatedOutputLatencyMs =
              (audioContext.outputLatency ??
                audioContext.baseLatency ??
                0) * 1000;

            const socket = socketRef.current;

            if (socket?.readyState === WebSocket.OPEN) {
              socket.send(
                JSON.stringify({
                  type: 'metrics.client_audio_started',
                  turnId,
                  decodeMs,
                  queueWaitMs,
                  audioPipelineMs,
                  browserTtfaMs,
                  estimatedOutputLatencyMs,
                }),
              );
            }

            speechStoppedAtRef.current.delete(turnId);
          }
        } catch (error) {
          reject(error);
        }
      });
    } catch (error) {
      setTTSPlaybackStatus('error');

      const message =
        error instanceof Error
          ? error.message
          : 'Could not play TTS audio.';

      setApplicationError(message);
    } finally {
      if (source) {
        source.onended = null;
        source.disconnect();
      }

      currentTTSSourceRef.current = null;
      isPlayingTTSRef.current = false;

      if (ttsAudioQueueRef.current.length > 0) {
        void playNextTTSAudio();
      } else {
        setTTSPlaybackStatus('idle');
      }
    }
  }

  function handleTTSBinaryMessage(audioBuffer: ArrayBuffer): void {
    const metadata = pendingTTSMetadataRef.current;

    if (!metadata) {
      setAgentError('Received TTS audio without metadata.');
      return;
    }

    pendingTTSMetadataRef.current = null;

    const wasCancelled =
      metadata.turnId !== null &&
      cancelledTTSTurnIdsRef.current.has(metadata.turnId);

    if (wasCancelled) {
      return;
    }

    if (audioBuffer.byteLength !== metadata.byteLength) {
      setAgentError(
        `TTS byte mismatch: expected ${metadata.byteLength}, received ${audioBuffer.byteLength}.`,
      );
      return;
    }

    const queueItem: TTSAudioQueueItem = {
      metadata,
      audioBuffer,
      binaryReceivedAtMs: performance.now(),
    };

    ttsAudioQueueRef.current.push(queueItem);
    setQueuedTTSAudioCount(ttsAudioQueueRef.current.length);
    void playNextTTSAudio();
  }

  function connectWebSocket(): Promise<WebSocket> {
    const existingSocket = socketRef.current;

    if (existingSocket?.readyState === WebSocket.OPEN) {
      return Promise.resolve(existingSocket);
    }

    if (existingSocket?.readyState === WebSocket.CONNECTING) {
      return Promise.reject(
        new Error('The voice WebSocket is already connecting.'),
      );
    }

    setConnectionStatus('connecting');

    return new Promise(
      (
        resolve: (socket: WebSocket) => void,
        reject: (error: Error) => void,
      ) => {
        const socket = new WebSocket(VOICE_WEBSOCKET_URL);

        socket.binaryType = 'arraybuffer';
        socketRef.current = socket;

        socket.onopen = () => {
          setConnectionStatus('connected');
          setApplicationError('');
          resolve(socket);
        };

        socket.onmessage = (event: MessageEvent) => {
          if (event.data instanceof ArrayBuffer) {
            handleTTSBinaryMessage(event.data);

            return;
          }

          if (typeof event.data !== 'string') {
            return;
          }

          try {
            const message = JSON.parse(event.data) as ServerMessage;

            handleServerMessage(message);
          } catch (error) {
            console.error('Could not parse server message:', error);
          }
        };

        socket.onerror = () => {
          const error = new Error(
            'Could not connect to the voice server.',
          );

          setConnectionStatus('error');
          setApplicationError(error.message);
          reject(error);
        };

        socket.onclose = () => {
          if (socketRef.current === socket) {
            socketRef.current = null;
          }

          setConnectionStatus('disconnected');
          releaseAudioResources();
        };
      },
    );
  }

  async function startMicrophone(): Promise<void> {
    if (isCapturing) {
      return;
    }

    try {
      setApplicationError('');
      setAgentError('');
      setToolUsage(null);
      setWasInterrupted(false);
      setLatestMetrics(null);
      speechStoppedAtRef.current.clear();

      setAudioChunksCreated(0);
      setAudioChunksSent(0);
      setAudioBytesSent(0);
      setLastChunkSamples(0);
      noiseFloorRef.current = 0;
      setNoiseFloor(0);
      pendingTTSMetadataRef.current = null;
      ttsAudioQueueRef.current = [];
      setQueuedTTSAudioCount(0);

      const socket = await connectWebSocket();

      const mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      mediaStreamRef.current = mediaStream;

      const audioContext = new AudioContext({
        latencyHint: 'interactive',
      });

      audioContextRef.current = audioContext;

      if (audioContext.state === 'suspended') {
        await audioContext.resume();
      }

      await audioContext.audioWorklet.addModule(
        '/audio-capture-worklet.js',
      );

      const audioTrack = mediaStream.getAudioTracks()[0];

      const trackSettings = audioTrack.getSettings();

      setMicrophoneSettings({
        inputSampleRate: audioContext.sampleRate,
        outputSampleRate: OUTPUT_SAMPLE_RATE,
        channels: trackSettings.channelCount ?? 1,
        echoCancellation:
          typeof trackSettings.echoCancellation === 'boolean'
            ? trackSettings.echoCancellation
            : true,
        noiseSuppression:
          typeof trackSettings.noiseSuppression === 'boolean'
            ? trackSettings.noiseSuppression
            : true,
        autoGainControl:
          typeof trackSettings.autoGainControl === 'boolean'
            ? trackSettings.autoGainControl
            : true,
      });

      const sourceNode =
        audioContext.createMediaStreamSource(mediaStream);

      sourceNodeRef.current = sourceNode;

      const micAnalyser = audioContext.createAnalyser();

      micAnalyser.fftSize = 1_024;

      const micSamples = new Float32Array(micAnalyser.fftSize);

      micAnalyserRef.current = micAnalyser;
      micSamplesRef.current = micSamples;

      sourceNode.connect(micAnalyser);

      await calibrateBackgroundNoise(
        micAnalyser,
        micSamples,
      );

      const workletNode = new AudioWorkletNode(
        audioContext,
        'audio-capture-processor',
      );

      workletNodeRef.current = workletNode;

      workletNode.port.onmessage = (
        event: MessageEvent<AudioWorkletChunkMessage>,
      ) => {
        const workletMessage = event.data;

        if (workletMessage.type !== 'audio-chunk') {
          return;
        }

        setAudioChunksCreated((currentCount) => currentCount + 1);

        setLastChunkSamples(workletMessage.sampleCount);

        const activeSocket = socketRef.current;

        if (activeSocket?.readyState !== WebSocket.OPEN) {
          return;
        }

        const audioBuffer = workletMessage.audioBuffer;

        const byteLength = audioBuffer.byteLength;

        activeSocket.send(audioBuffer);

        setAudioChunksSent((currentCount) => currentCount + 1);

        setAudioBytesSent(
          (currentBytes) => currentBytes + byteLength,
        );
      };

      const silentGainNode = audioContext.createGain();

      silentGainNode.gain.value = 0;
      silentGainNodeRef.current = silentGainNode;

      socket.send(
        JSON.stringify({
          type: 'audio.start',
          audioFormat: {
            encoding: 'pcm_s16le',
            sampleRate: OUTPUT_SAMPLE_RATE,
            channels: 1,
            chunkDurationMilliseconds: CHUNK_DURATION_MS,
          },
        }),
      );

      sourceNode.connect(workletNode);
      workletNode.connect(silentGainNode);
      silentGainNode.connect(audioContext.destination);

      if (bargeInAnimationFrameRef.current === null) {
        bargeInAnimationFrameRef.current =
          requestAnimationFrame(monitorBargeIn);
      }

      setIsCapturing(true);
    } catch (error) {
      releaseAudioResources();

      const message =
        error instanceof Error
          ? error.message
          : 'Could not start the microphone.';

      setApplicationError(message);
    }
  }

  function stopMicrophone(): void {
    const socket = socketRef.current;

    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(
        JSON.stringify({
          type: 'audio.stop',
        }),
      );
    }

    releaseAudioResources();
  }

  function endSession(): void {
    interruptTTSPlayback();
    stopMicrophone();

    const socket = socketRef.current;

    if (
      socket &&
      (socket.readyState === WebSocket.OPEN ||
        socket.readyState === WebSocket.CONNECTING)
    ) {
      socket.close(1000, 'Voice session ended');
    }

    socketRef.current = null;
    ttsPlaybackGenerationRef.current += 1;
    cancelledTTSTurnIdsRef.current.clear();
    speechStoppedAtRef.current.clear();
    currentTTSTurnIdRef.current = null;
    pendingTTSMetadataRef.current = null;
    ttsAudioQueueRef.current = [];
    setConnectionStatus('disconnected');
  }

  useEffect(() => {
    const cancelledTTSTurnIds = cancelledTTSTurnIdsRef.current;
    const speechStoppedAt = speechStoppedAtRef.current;

    return () => {
      if (bargeInAnimationFrameRef.current !== null) {
        cancelAnimationFrame(bargeInAnimationFrameRef.current);
        bargeInAnimationFrameRef.current = null;
      }

      bargeInFrameCountRef.current = 0;
      bargeInPlaybackTurnIdRef.current = null;

      if (workletNodeRef.current) {
        workletNodeRef.current.port.onmessage = null;

        workletNodeRef.current.disconnect();
      }

      sourceNodeRef.current?.disconnect();
      micAnalyserRef.current?.disconnect();
      micAnalyserRef.current = null;
      micSamplesRef.current = null;
      silentGainNodeRef.current?.disconnect();

      for (const track of mediaStreamRef.current?.getTracks() ?? []) {
        track.stop();
      }

      if (currentTTSSourceRef.current) {
        try {
          currentTTSSourceRef.current.stop();
        } catch {
          // The audio may already have stopped.
        }

        currentTTSSourceRef.current = null;
      }

      ttsAudioQueueRef.current = [];
      pendingTTSMetadataRef.current = null;
      isPlayingTTSRef.current = false;
      ttsPlaybackGenerationRef.current += 1;
      cancelledTTSTurnIds.clear();
      speechStoppedAt.clear();
      currentTTSTurnIdRef.current = null;

      const audioContext = audioContextRef.current;

      if (audioContext && audioContext.state !== 'closed') {
        void audioContext.close();
      }

      socketRef.current?.close();
    };
  }, []);

  const currentState =
    voiceActivity === 'speaking'
      ? 'Listening'
      : voiceActivity === 'processing'
        ? 'Transcribing'
        : ttsPlaybackStatus === 'speaking' ||
            ttsPlaybackStatus === 'decoding'
          ? 'Speaking'
          : agentStatus === 'thinking' || agentStatus === 'responding'
            ? 'Thinking'
            : isCapturing
              ? 'Listening'
              : 'Ready';

  const sessionIsOpen =
    isCapturing || connectionStatus === 'connected';

  const conversationTurnCount = Math.max(
    transcripts.length,
    agentMessages.length,
  );

  const hasConversation =
    conversationTurnCount > 0 || partialTranscript || agentPartial;

  const pipelineStages = [
    {
      name: 'ASR',
      detail:
        voiceActivity === 'speaking'
          ? 'Listening'
          : voiceActivity === 'processing'
          ? 'Transcribing'
          : isCapturing
            ? 'Ready'
            : 'Waiting',
      status:
        voiceActivity === 'processing' || voiceActivity === 'speaking'
          ? 'active'
          : isCapturing
            ? 'ready'
            : '',
    },
    {
      name: 'Agent',
      detail:
        agentStatus === 'thinking' || agentStatus === 'responding'
          ? 'Working'
          : 'Ready',
      status:
        agentStatus === 'error'
          ? 'error'
          : agentStatus === 'thinking' || agentStatus === 'responding'
            ? 'active'
            : connectionStatus === 'connected'
              ? 'ready'
              : '',
    },
    {
      name: 'TTS',
      detail: queuedTTSAudioCount > 0 ? 'Synthesizing' : 'Ready',
      status:
        ttsPlaybackStatus === 'error'
          ? 'error'
          : queuedTTSAudioCount > 0
            ? 'active'
            : connectionStatus === 'connected'
              ? 'ready'
              : '',
    },
    {
      name: 'Playback',
      detail:
        ttsPlaybackStatus === 'speaking'
          ? 'Playing'
          : ttsPlaybackStatus === 'decoding'
            ? 'Decoding'
            : 'Ready',
      status:
        ttsPlaybackStatus === 'error'
          ? 'error'
          : ttsPlaybackStatus === 'speaking' ||
              ttsPlaybackStatus === 'decoding'
            ? 'active'
            : connectionStatus === 'connected'
              ? 'ready'
              : '',
    },
  ];

  return (
    <main className="app">
      <header className="topbar">
        <div className="brand-mark" aria-hidden="true">
          V
        </div>
        <div>
          <p className="eyebrow">Realtime AI</p>
          <h1>VoiceAgent</h1>
        </div>
        <span className={`connection-dot ${connectionStatus}`}>
          {connectionStatus === 'connected' ? 'Online' : connectionStatus}
        </span>
      </header>

      <section className={`hero-card state-${currentState.toLowerCase()}`}>
        <div className="state-orb" aria-hidden="true">
          <span />
          <span />
          <span />
        </div>

        <p className="state-kicker">Current state</p>
        <h2 aria-live="polite">{currentState}</h2>
        <p className="state-description">
          {currentState === 'Ready'
            ? 'Start a natural voice conversation.'
            : currentState === 'Listening'
              ? 'Go ahead — I am listening.'
              : currentState === 'Transcribing'
                ? 'Turning your speech into text.'
                : currentState === 'Thinking'
                  ? 'Working on a helpful response.'
                  : 'Responding out loud.'}
        </p>

        <button
          type="button"
          className={`microphone-button ${sessionIsOpen ? 'active' : ''}`}
          onClick={() => {
            if (sessionIsOpen) {
              endSession();
            } else {
              void startMicrophone();
            }
          }}
          disabled={connectionStatus === 'connecting'}
          aria-pressed={sessionIsOpen}
        >
          <span className="microphone-icon" aria-hidden="true" />
          <span>
            {connectionStatus === 'connecting'
              ? 'Connecting…'
              : sessionIsOpen
                ? 'End conversation'
                : 'Start conversation'}
          </span>
        </button>
      </section>

      {(applicationError || agentError) && (
        <div className="error-banner" role="alert">
          <strong>Something needs attention</strong>
          <span>{applicationError || agentError}</span>
        </div>
      )}

      <section className="pipeline-card" aria-label="Voice pipeline status">
        <div className="pipeline">
          {pipelineStages.map((stage, index) => (
            <div className="pipeline-stage-wrap" key={stage.name}>
              <div className={`pipeline-stage ${stage.status}`}>
                <span className="stage-dot" aria-hidden="true" />
                <span>
                  <strong>{stage.name}</strong>
                  <small>{stage.detail}</small>
                </span>
              </div>
              {index < pipelineStages.length - 1 && (
                <span className="pipeline-arrow" aria-hidden="true">
                  →
                </span>
              )}
            </div>
          ))}
        </div>

        <div className="activity-badges">
          <span className={`activity-badge ${toolUsage ? 'visible' : ''}`}>
            <span aria-hidden="true">✦</span>
            Tool used:{' '}
            <strong>
              {toolUsage
                ? toolUsage.toolName.replaceAll('_', ' ')
                : 'none'}
            </strong>
          </span>
          <span
            className={`activity-badge interrupted ${
              wasInterrupted ? 'visible' : ''
            }`}
          >
            <span aria-hidden="true">↯</span>
            Interrupted: <strong>{wasInterrupted ? 'yes' : 'no'}</strong>
          </span>
        </div>
      </section>

      <section className="conversation-card">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Live conversation</p>
            <h2>You and VoiceAgent</h2>
          </div>
          {hasConversation && <span className="live-label">Live</span>}
        </div>

        <div className="conversation" aria-live="polite">
          {!hasConversation && (
            <div className="empty-conversation">
              <span className="empty-icon" aria-hidden="true">◎</span>
              <p>Your conversation will appear here.</p>
              <small>Tap start, then ask anything.</small>
            </div>
          )}

          {Array.from({ length: conversationTurnCount }, (_, index) => (
            <div className="conversation-turn" key={`turn-${index}`}>
              {transcripts[index] && (
                <div className="message-row user-message">
                  <span className="speaker-label">You</span>
                  <p>{transcripts[index].text}</p>
                </div>
              )}
              {agentMessages[index] && (
                <div className="message-row agent-message">
                  <span className="speaker-label">VoiceAgent</span>
                  <p>{agentMessages[index].text}</p>
                </div>
              )}
            </div>
          ))}

          {partialTranscript && (
            <div className="message-row user-message live-message">
              <span className="speaker-label">You · live</span>
              <p>{partialTranscript}<span className="cursor">|</span></p>
            </div>
          )}

          {agentStatus === 'thinking' && !agentPartial && (
            <div className="message-row agent-message live-message">
              <span className="speaker-label">VoiceAgent</span>
              <p className="thinking-dots" aria-label="VoiceAgent is thinking">
                <span />
                <span />
                <span />
              </p>
            </div>
          )}

          {agentPartial && (
            <div className="message-row agent-message live-message">
              <span className="speaker-label">VoiceAgent · live</span>
              <p>{agentPartial}<span className="cursor">|</span></p>
            </div>
          )}
        </div>
      </section>

      <details className="debug-panel">
        <summary>
          <span>Debug</span>
          <small>Connection, PCM capture and model details</small>
        </summary>

        <div className="debug-grid">
          <div className="debug-group">
            <h3>Session</h3>
            <p><span>WebSocket</span><strong>{connectionStatus}</strong></p>
            <p><span>Microphone</span><strong>{isCapturing ? 'capturing' : 'stopped'}</strong></p>
            <p><span>Voice activity</span><strong>{voiceActivity}</strong></p>
            <p><span>Agent</span><strong>{agentStatus}</strong></p>
            <p><span>Playback</span><strong>{ttsPlaybackStatus}</strong></p>
            <p><span>Queued audio</span><strong>{queuedTTSAudioCount}</strong></p>
          </div>

          <div className="debug-group">
            <h3>PCM transport</h3>
            <p><span>Chunks created</span><strong>{audioChunksCreated}</strong></p>
            <p><span>Chunks sent</span><strong>{audioChunksSent}</strong></p>
            <p><span>Bytes sent</span><strong>{formatBytes(audioBytesSent)}</strong></p>
            <p><span>Latest chunk</span><strong>{lastChunkSamples || 0} samples</strong></p>
            <p><span>Chunk duration</span><strong>{CHUNK_DURATION_MS} ms</strong></p>
          </div>

          <div className="debug-group">
            <h3>Microphone</h3>
            {microphoneSettings ? (
              <>
                <p><span>Input rate</span><strong>{microphoneSettings.inputSampleRate} Hz</strong></p>
                <p><span>Output rate</span><strong>{microphoneSettings.outputSampleRate} Hz</strong></p>
                <p><span>Channels</span><strong>{microphoneSettings.channels}</strong></p>
                <p>
                  <span>Background noise</span>
                  <strong>
                    {isCalibratingNoise
                      ? 'Measuring...'
                      : noiseFloor.toFixed(4)}
                  </strong>
                </p>
                <p><span>Echo cancellation</span><strong>{String(microphoneSettings.echoCancellation)}</strong></p>
                <p><span>Noise suppression</span><strong>{String(microphoneSettings.noiseSuppression)}</strong></p>
                <p><span>Auto gain</span><strong>{String(microphoneSettings.autoGainControl)}</strong></p>
              </>
            ) : (
              <p className="debug-empty">No microphone data yet.</p>
            )}
          </div>

          <div className="debug-group">
            <h3>ASR connection</h3>
            {asrInformation ? (
              <>
                <p><span>Provider</span><strong>{asrInformation.provider}</strong></p>
                <p><span>Model</span><strong>{asrInformation.model}</strong></p>
                <p><span>Sample rate</span><strong>{asrInformation.sampleRate} Hz</strong></p>
                <p><span>Connected in</span><strong>{asrInformation.connectionTimeMs} ms</strong></p>
              </>
            ) : (
              <p className="debug-empty">No ASR connection yet.</p>
            )}
          </div>

          <div className="debug-group">
            <h3>Latest turn metrics</h3>
            {latestMetrics ? (
              <pre>{JSON.stringify(latestMetrics, null, 2)}</pre>
            ) : (
              <p className="debug-empty">No turn metrics yet.</p>
            )}
          </div>
        </div>
      </details>
    </main>
  );
}

export default App;
