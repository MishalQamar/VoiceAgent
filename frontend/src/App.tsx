import { useEffect, useRef, useState } from 'react';

import './App.css';

const VOICE_WEBSOCKET_URL =
  import.meta.env.VITE_VOICE_WEBSOCKET_URL ??
  'ws://localhost:8000/ws/voice';

const OUTPUT_SAMPLE_RATE = 24_000;
const CHUNK_DURATION_MS = 20;

type ConnectionStatus =
  | 'disconnected'
  | 'connecting'
  | 'connected'
  | 'error';

type VoiceActivity = 'idle' | 'speaking' | 'processing';

type AgentStatus = 'idle' | 'thinking' | 'responding' | 'error';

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

type ServerMessage =
  | {
      type: 'session.ready';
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
      sessionElapsedMs: number;
    }
  | {
      type: 'asr.error';
      message: string;
    }
  | {
      type: 'llm.started';
      turnId: string | null;
      sessionElapsedMs: number;
    }
  | {
      type: 'llm.delta';
      turnId: string | null;
      delta: string;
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
      type: 'session.error';
      message: string;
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

  const [applicationError, setApplicationError] = useState('');

  const [asrInformation, setAsrInformation] =
    useState<ASRInformation | null>(null);

  const socketRef = useRef<WebSocket | null>(null);

  const mediaStreamRef = useRef<MediaStream | null>(null);

  const audioContextRef = useRef<AudioContext | null>(null);

  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(
    null,
  );

  const workletNodeRef = useRef<AudioWorkletNode | null>(null);

  const silentGainNodeRef = useRef<GainNode | null>(null);

  function releaseAudioResources(): void {
    if (workletNodeRef.current) {
      workletNodeRef.current.port.onmessage = null;
      workletNodeRef.current.disconnect();
      workletNodeRef.current = null;
    }

    if (sourceNodeRef.current) {
      sourceNodeRef.current.disconnect();
      sourceNodeRef.current = null;
    }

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
    setVoiceActivity('idle');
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

      case 'vad.speech_started':
        setVoiceActivity('speaking');
        setPartialTranscript('');
        break;

      case 'vad.speech_stopped':
        setVoiceActivity('processing');
        break;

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
        break;

      case 'llm.delta':
        setAgentStatus('responding');

        setAgentPartial((currentText) => currentText + message.delta);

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

      case 'session.error':
        setApplicationError(message.message);
        break;
    }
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

      setAudioChunksCreated(0);
      setAudioChunksSent(0);
      setAudioBytesSent(0);
      setLastChunkSamples(0);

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
    setConnectionStatus('disconnected');
  }

  useEffect(() => {
    return () => {
      if (workletNodeRef.current) {
        workletNodeRef.current.port.onmessage = null;

        workletNodeRef.current.disconnect();
      }

      sourceNodeRef.current?.disconnect();
      silentGainNodeRef.current?.disconnect();

      for (const track of mediaStreamRef.current?.getTracks() ?? []) {
        track.stop();
      }

      const audioContext = audioContextRef.current;

      if (audioContext && audioContext.state !== 'closed') {
        void audioContext.close();
      }

      socketRef.current?.close();
    };
  }, []);

  return (
    <main className="app">
      <h1>Voice Agent</h1>

      <section className="panel">
        <h2>Session</h2>

        <p>WebSocket: {connectionStatus}</p>

        <p>Microphone: {isCapturing ? 'capturing' : 'stopped'}</p>

        <p>User activity: {voiceActivity}</p>

        <p>Agent: {agentStatus}</p>

        <div className="button-row">
          <button
            type="button"
            onClick={startMicrophone}
            disabled={
              isCapturing || connectionStatus === 'connecting'
            }
          >
            Start microphone
          </button>

          <button
            type="button"
            onClick={stopMicrophone}
            disabled={!isCapturing}
          >
            Stop microphone
          </button>

          <button
            type="button"
            onClick={endSession}
            disabled={
              connectionStatus === 'disconnected' && !isCapturing
            }
          >
            End session
          </button>
        </div>
      </section>

      {applicationError && (
        <section className="panel error">
          <h2>Application error</h2>
          <p>{applicationError}</p>
        </section>
      )}

      <section className="panel">
        <h2>You</h2>

        {transcripts.length === 0 && !partialTranscript && (
          <p>No transcript yet.</p>
        )}

        {transcripts.map((transcript, index) => (
          <p key={transcript.itemId ?? `transcript-${index}`}>
            {transcript.text}
          </p>
        ))}

        {partialTranscript && (
          <p>
            <strong>Listening: </strong>
            {partialTranscript}
          </p>
        )}
      </section>

      <section className="panel">
        <h2>Agent</h2>

        {agentMessages.length === 0 &&
          !agentPartial &&
          agentStatus === 'idle' && <p>No agent response yet.</p>}

        {agentMessages.map((message, index) => (
          <p key={message.turnId ?? `agent-message-${index}`}>
            {message.text}
          </p>
        ))}

        {agentStatus === 'thinking' && <p>Agent is thinking...</p>}

        {agentPartial && (
          <p>
            {agentPartial}
            <span> ▍</span>
          </p>
        )}

        {agentError && <p className="error">{agentError}</p>}
      </section>

      <section className="panel">
        <h2>Audio sent to FastAPI</h2>

        <p>Chunks created: {audioChunksCreated}</p>

        <p>Chunks sent: {audioChunksSent}</p>

        <p>Bytes sent: {formatBytes(audioBytesSent)}</p>

        <p>Samples in latest chunk: {lastChunkSamples || 0}</p>

        <p>Chunk duration: {CHUNK_DURATION_MS} ms</p>
      </section>

      <section className="panel">
        <h2>Microphone settings</h2>

        {microphoneSettings ? (
          <>
            <p>
              Browser input sample rate:{' '}
              {microphoneSettings.inputSampleRate} Hz
            </p>

            <p>
              Sent to FastAPI: {microphoneSettings.outputSampleRate}{' '}
              Hz
            </p>

            <p>Channels: {microphoneSettings.channels}</p>

            <p>
              Echo cancellation:{' '}
              {String(microphoneSettings.echoCancellation)}
            </p>

            <p>
              Noise suppression:{' '}
              {String(microphoneSettings.noiseSuppression)}
            </p>

            <p>
              Auto gain control:{' '}
              {String(microphoneSettings.autoGainControl)}
            </p>
          </>
        ) : (
          <p>Start the microphone to see its settings.</p>
        )}
      </section>

      {asrInformation && (
        <section className="panel">
          <h2>ASR connection</h2>

          <p>Provider: {asrInformation.provider}</p>

          <p>Model: {asrInformation.model}</p>

          <p>Expected sample rate: {asrInformation.sampleRate} Hz</p>

          <p>Connection time: {asrInformation.connectionTimeMs} ms</p>
        </section>
      )}
    </main>
  );
}

export default App;
