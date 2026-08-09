import { useEffect, useRef, useState } from 'react';
import './App.css';

type BackendStatus = 'checking' | 'online' | 'offline';

type SocketStatus = 'disconnected' | 'connecting' | 'connected';

type MicrophoneStatus = 'off' | 'starting' | 'active';

type VoiceActivityState =
  | 'idle'
  | 'listening'
  | 'speaking'
  | 'transcribing';

type ServerMessage =
  | { type: 'session.ready' }
  | { type: 'client.hello.received' }
  | { type: 'audio.started' }
  | { type: 'audio.received' }
  | { type: 'audio.stopped' }
  | { type: 'protocol.error'; message?: string }
  | { type: 'protocol.warning'; message?: string }
  | { type: 'session.error'; message?: string }
  | {
      type: 'vad.speech_started';
      itemId?: string;
      audioStartMs?: number;
      sessionElapsedMs: number;
    }
  | {
      type: 'vad.speech_stopped';
      itemId?: string;
      audioEndMs?: number;
      sessionElapsedMs: number;
    }
  | {
      type: 'transcript.delta';
      itemId?: string;
      delta: string;
      isFirstDelta: boolean;
      sessionElapsedMs: number;
    }
  | {
      type: 'transcript.completed';
      itemId?: string;
      transcript: string;
      sessionElapsedMs: number;
    }
  | {
      type: 'asr.error';
      message?: string;
    };

type AudioChunkMessage = {
  type: 'audio-chunk';
  audioBuffer: ArrayBuffer;
  inputSampleRate: number;
  outputSampleRate: number;
  sampleCount: number;
};

const API_URL = (
  import.meta.env.VITE_API_URL ?? 'http://localhost:8000'
).replace(/\/$/, '');

const WEBSOCKET_URL = API_URL.replace(/^http/, 'ws');

/*
 * Approximately two seconds of 24 kHz PCM16 audio.
 *
 * 48,000 bytes per second × 2 seconds
 * = 96,000 bytes.
 */
const MAX_WEBSOCKET_BUFFER_BYTES = 96_000;

function displayBoolean(value: boolean | string | undefined) {
  if (value === undefined) {
    return 'unknown';
  }

  if (typeof value === 'boolean') {
    return value ? 'true' : 'false';
  }

  return value;
}

function App() {
  const [backendStatus, setBackendStatus] =
    useState<BackendStatus>('checking');

  const [socketStatus, setSocketStatus] =
    useState<SocketStatus>('disconnected');

  const [lastServerMessage, setLastServerMessage] = useState(
    'No message received yet',
  );

  const [error, setError] = useState<string | null>(null);

  const [microphoneStatus, setMicrophoneStatus] =
    useState<MicrophoneStatus>('off');

  const [microphoneError, setMicrophoneError] = useState<
    string | null
  >(null);

  const [microphoneSettings, setMicrophoneSettings] =
    useState<MediaTrackSettings | null>(null);

  const [microphoneLevel, setMicrophoneLevel] = useState(0);

  const [audioProcessingSampleRate, setAudioProcessingSampleRate] =
    useState<number | null>(null);

  const [asrSampleRate, setAsrSampleRate] = useState<number | null>(
    null,
  );

  const [samplesPerChunk, setSamplesPerChunk] = useState<
    number | null
  >(null);

  const [audioChunkCount, setAudioChunkCount] = useState(0);

  const [audioBytesCaptured, setAudioBytesCaptured] = useState(0);

  const [audioChunksSent, setAudioChunksSent] = useState(0);

  const [audioBytesSent, setAudioBytesSent] = useState(0);

  const [droppedAudioChunks, setDroppedAudioChunks] = useState(0);

  const [voiceActivity, setVoiceActivity] =
    useState<VoiceActivityState>('idle');

  const [partialTranscript, setPartialTranscript] = useState('');

  const [completedTranscripts, setCompletedTranscripts] = useState<
    string[]
  >([]);

  const socketRef = useRef<WebSocket | null>(null);

  const microphoneStreamRef = useRef<MediaStream | null>(null);

  const audioContextRef = useRef<AudioContext | null>(null);

  const microphoneSourceRef =
    useRef<MediaStreamAudioSourceNode | null>(null);

  const analyserRef = useRef<AnalyserNode | null>(null);

  const workletNodeRef = useRef<AudioWorkletNode | null>(null);

  const silentGainNodeRef = useRef<GainNode | null>(null);

  const animationFrameRef = useRef<number | null>(null);

  async function checkBackend() {
    setBackendStatus('checking');

    try {
      const response = await fetch(`${API_URL}/health`);

      if (!response.ok) {
        throw new Error('Backend health check failed');
      }

      setBackendStatus('online');
    } catch (error) {
      console.error('Backend error:', error);
      setBackendStatus('offline');
    }
  }

  function connectWebSocket() {
    if (
      socketRef.current?.readyState === WebSocket.OPEN ||
      socketRef.current?.readyState === WebSocket.CONNECTING
    ) {
      return;
    }

    setSocketStatus('connecting');
    setLastServerMessage('Waiting for the server...');
    setError(null);

    const socket = new WebSocket(`${WEBSOCKET_URL}/ws/voice`);

    socket.binaryType = 'arraybuffer';
    socketRef.current = socket;

    socket.onopen = () => {
      setSocketStatus('connected');

      setLastServerMessage(
        'WebSocket connected. You can start the microphone.',
      );
    };

    socket.onmessage = (event) => {
      if (typeof event.data !== 'string') {
        setLastServerMessage(
          'Received a binary message from FastAPI.',
        );

        return;
      }

      try {
        const parsedMessage = JSON.parse(event.data) as ServerMessage;

        setLastServerMessage(JSON.stringify(parsedMessage, null, 2));

        switch (parsedMessage.type) {
          case 'audio.started': {
            setVoiceActivity('listening');
            break;
          }

          case 'vad.speech_started': {
            setVoiceActivity('speaking');
            setPartialTranscript('');
            break;
          }

          case 'vad.speech_stopped': {
            setVoiceActivity('transcribing');
            break;
          }

          case 'transcript.delta': {
            setPartialTranscript((currentText) => {
              return currentText + parsedMessage.delta;
            });
            break;
          }

          case 'transcript.completed': {
            const finalText = parsedMessage.transcript.trim();

            if (finalText) {
              setCompletedTranscripts((currentTurns) => {
                return [...currentTurns, finalText];
              });
            }

            setPartialTranscript('');
            setVoiceActivity('listening');
            break;
          }

          case 'audio.stopped': {
            setVoiceActivity('idle');
            setPartialTranscript('');
            break;
          }

          case 'asr.error': {
            setVoiceActivity('idle');
            setError(parsedMessage.message ?? 'ASR failed');
            break;
          }

          case 'session.error':
          case 'protocol.error': {
            setError(
              parsedMessage.message ?? 'Voice session failed',
            );
            break;
          }

          case 'session.ready':
          case 'client.hello.received':
          case 'audio.received':
          case 'protocol.warning': {
            break;
          }
        }
      } catch {
        setLastServerMessage(event.data);
      }
    };

    socket.onerror = (event) => {
      console.error('WebSocket error:', event);

      setLastServerMessage('WebSocket connection error');
      setError('WebSocket connection error');
    };

    socket.onclose = () => {
      setSocketStatus('disconnected');
      socketRef.current = null;
      setVoiceActivity('idle');
      setPartialTranscript('');

      /*
       * A voice session cannot continue without
       * its backend connection.
       */
      if (microphoneStreamRef.current) {
        void stopMicrophone();
      }
    };
  }

  function disconnectWebSocket() {
    const socket = socketRef.current;

    if (!socket) {
      return;
    }

    socket.close();
  }

  function sendTestMessage() {
    const socket = socketRef.current;

    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setLastServerMessage('Connect the WebSocket first.');

      return;
    }

    socket.send(
      JSON.stringify({
        type: 'client.hello',
        message: 'Hello from the React frontend',
      }),
    );
  }

  function startVolumeMeter(analyser: AnalyserNode) {
    const samples = new Float32Array(analyser.fftSize);

    function measureVolume() {
      analyser.getFloatTimeDomainData(samples);

      let squaredTotal = 0;

      for (let index = 0; index < samples.length; index += 1) {
        const sample = samples[index];

        squaredTotal += sample * sample;
      }

      const meanSquare = squaredTotal / samples.length;

      const rms = Math.sqrt(meanSquare);

      const visualLevel = Math.min(100, Math.round(rms * 400));

      setMicrophoneLevel(visualLevel);

      animationFrameRef.current =
        requestAnimationFrame(measureVolume);
    }

    measureVolume();
  }

  async function startMicrophone() {
    if (microphoneStatus !== 'off') {
      return;
    }

    const socket = socketRef.current;

    /*
     * For our real voice pipeline, the backend
     * must be connected before audio capture starts.
     */
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setMicrophoneError('Connect the Voice WebSocket first.');

      return;
    }

    setMicrophoneStatus('starting');
    setMicrophoneError(null);

    setAudioChunkCount(0);
    setAudioBytesCaptured(0);
    setAudioChunksSent(0);
    setAudioBytesSent(0);
    setDroppedAudioChunks(0);
    setAsrSampleRate(null);
    setSamplesPerChunk(null);

    let stream: MediaStream | null = null;
    let audioContext: AudioContext | null = null;

    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const microphoneTrack = stream.getAudioTracks()[0];

      if (!microphoneTrack) {
        throw new Error(
          'The browser did not provide an audio track.',
        );
      }

      setMicrophoneSettings(microphoneTrack.getSettings());

      /*
       * The browser chooses its audio-processing
       * sample rate, commonly 44.1 or 48 kHz.
       */
      audioContext = new AudioContext();

      await audioContext.resume();

      setAudioProcessingSampleRate(audioContext.sampleRate);

      await audioContext.audioWorklet.addModule(
        '/audio-capture-worklet.js?v=2',
      );

      const microphoneSource =
        audioContext.createMediaStreamSource(stream);

      const analyser = audioContext.createAnalyser();

      analyser.fftSize = 2048;
      analyser.smoothingTimeConstant = 0.8;

      const workletNode = new AudioWorkletNode(
        audioContext,
        'audio-capture-processor',
      );

      /*
       * The worklet must remain connected to the
       * audio graph, but we don't want to hear our
       * microphone through the speakers.
       */
      const silentGainNode = audioContext.createGain();

      silentGainNode.gain.value = 0;

      workletNode.port.onmessage = (event) => {
        const message = event.data as AudioChunkMessage;

        if (message.type !== 'audio-chunk') {
          return;
        }

        setAudioChunkCount((current) => current + 1);

        setAudioBytesCaptured(
          (current) => current + message.audioBuffer.byteLength,
        );

        setAsrSampleRate(message.outputSampleRate);

        setSamplesPerChunk(message.sampleCount);

        const activeSocket = socketRef.current;

        /*
         * Audio can only be sent while the
         * WebSocket is still open.
         */
        if (
          !activeSocket ||
          activeSocket.readyState !== WebSocket.OPEN
        ) {
          return;
        }

        /*
         * Avoid building an endlessly delayed
         * audio queue during network trouble.
         */
        if (
          activeSocket.bufferedAmount > MAX_WEBSOCKET_BUFFER_BYTES
        ) {
          setDroppedAudioChunks((current) => current + 1);

          return;
        }

        try {
          /*
           * ArrayBuffer makes this a binary
           * WebSocket message.
           */
          activeSocket.send(message.audioBuffer);

          setAudioChunksSent((current) => current + 1);

          setAudioBytesSent(
            (current) => current + message.audioBuffer.byteLength,
          );
        } catch (error) {
          console.error('Could not send audio chunk:', error);

          setDroppedAudioChunks((current) => current + 1);
        }
      };

      microphoneStreamRef.current = stream;
      audioContextRef.current = audioContext;
      microphoneSourceRef.current = microphoneSource;
      analyserRef.current = analyser;
      workletNodeRef.current = workletNode;
      silentGainNodeRef.current = silentGainNode;

      /*
       * First tell FastAPI how to interpret the
       * binary messages that will follow.
       */
      socket.send(
        JSON.stringify({
          type: 'audio.start',
          audioFormat: {
            encoding: 'pcm_s16le',
            sampleRate: 24000,
            channels: 1,
            chunkDurationMilliseconds: 20,
          },
        }),
      );

      microphoneSource.connect(analyser);
      microphoneSource.connect(workletNode);

      workletNode.connect(silentGainNode);
      silentGainNode.connect(audioContext.destination);

      startVolumeMeter(analyser);

      setMicrophoneStatus('active');
    } catch (error) {
      console.error('Could not start microphone:', error);

      stream?.getTracks().forEach((track) => {
        track.stop();
      });

      if (audioContext && audioContext.state !== 'closed') {
        await audioContext.close();
      }

      /*
       * If audio.start was already sent but setup
       * later failed, tell FastAPI to end the stream.
       */
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(
          JSON.stringify({
            type: 'audio.stop',
          }),
        );
      }

      setMicrophoneStatus('off');

      setMicrophoneError(
        error instanceof Error
          ? error.message
          : 'Could not access the microphone.',
      );
    }
  }

  async function stopMicrophone() {
    const hadActiveMicrophone = microphoneStreamRef.current !== null;

    /*
     * Send this before destroying the microphone
     * and before closing the WebSocket.
     */
    if (hadActiveMicrophone) {
      const socket = socketRef.current;

      if (socket?.readyState === WebSocket.OPEN) {
        socket.send(
          JSON.stringify({
            type: 'audio.stop',
          }),
        );
      }
    }

    if (animationFrameRef.current !== null) {
      cancelAnimationFrame(animationFrameRef.current);

      animationFrameRef.current = null;
    }

    if (workletNodeRef.current) {
      workletNodeRef.current.port.onmessage = null;

      workletNodeRef.current.disconnect();
      workletNodeRef.current = null;
    }

    if (silentGainNodeRef.current) {
      silentGainNodeRef.current.disconnect();
      silentGainNodeRef.current = null;
    }

    if (analyserRef.current) {
      analyserRef.current.disconnect();
      analyserRef.current = null;
    }

    if (microphoneSourceRef.current) {
      microphoneSourceRef.current.disconnect();
      microphoneSourceRef.current = null;
    }

    if (microphoneStreamRef.current) {
      microphoneStreamRef.current.getTracks().forEach((track) => {
        track.stop();
      });

      microphoneStreamRef.current = null;
    }

    if (
      audioContextRef.current &&
      audioContextRef.current.state !== 'closed'
    ) {
      await audioContextRef.current.close();
    }

    audioContextRef.current = null;

    setMicrophoneStatus('off');
    setMicrophoneLevel(0);
  }

  useEffect(() => {
    const backendCheckTimeoutId = window.setTimeout(() => {
      void checkBackend();
    }, 0);

    return () => {
      window.clearTimeout(backendCheckTimeoutId);

      if (animationFrameRef.current !== null) {
        cancelAnimationFrame(animationFrameRef.current);
      }

      /*
       * Remove socket handlers before closing so
       * unmounting does not trigger state updates.
       */
      if (socketRef.current) {
        socketRef.current.onopen = null;
        socketRef.current.onmessage = null;
        socketRef.current.onerror = null;
        socketRef.current.onclose = null;
        socketRef.current.close();
      }

      workletNodeRef.current?.disconnect();
      silentGainNodeRef.current?.disconnect();
      analyserRef.current?.disconnect();
      microphoneSourceRef.current?.disconnect();

      microphoneStreamRef.current?.getTracks().forEach((track) => {
        track.stop();
      });

      if (
        audioContextRef.current &&
        audioContextRef.current.state !== 'closed'
      ) {
        void audioContextRef.current.close();
      }
    };
  }, []);

  const bytesPerChunk =
    samplesPerChunk !== null ? samplesPerChunk * 2 : null;

  return (
    <main className="app">
      <h1>Voice Agent</h1>

      <section className="card">
        <h2>Backend</h2>

        <p>
          API URL: <code>{API_URL}</code>
        </p>

        <p>
          Status: <strong>{backendStatus}</strong>
        </p>

        <button type="button" onClick={() => void checkBackend()}>
          Check backend
        </button>
      </section>

      <section className="card">
        <h2>Voice WebSocket</h2>

        <p>
          Status: <strong>{socketStatus}</strong>
        </p>

        <div className="button-row">
          <button
            type="button"
            onClick={connectWebSocket}
            disabled={
              socketStatus === 'connected' ||
              socketStatus === 'connecting'
            }
          >
            Connect
          </button>

          <button
            type="button"
            onClick={disconnectWebSocket}
            disabled={socketStatus === 'disconnected'}
          >
            Disconnect
          </button>

          <button
            type="button"
            onClick={sendTestMessage}
            disabled={socketStatus !== 'connected'}
          >
            Send test message
          </button>
        </div>

        <h3>Last server message</h3>

        <pre>{lastServerMessage}</pre>

        {error && <p className="error">Voice error: {error}</p>}
      </section>

      <section className="card">
        <h2>Live transcription</h2>

        <p>
          Voice status: <strong>{voiceActivity}</strong>
        </p>

        {partialTranscript && (
          <div>
            <h3>Current partial transcript</h3>
            <p>{partialTranscript}</p>
          </div>
        )}

        <div>
          <h3>Completed turns</h3>

          {completedTranscripts.length === 0 ? (
            <p>No completed speech turns yet.</p>
          ) : (
            <ol>
              {completedTranscripts.map((transcript, index) => (
                <li key={`${index}-${transcript}`}>{transcript}</li>
              ))}
            </ol>
          )}
        </div>
      </section>

      <section className="card">
        <h2>Microphone</h2>

        <p>
          Status: <strong>{microphoneStatus}</strong>
        </p>

        <p>Connect the WebSocket before starting the microphone.</p>

        <div className="button-row">
          <button
            type="button"
            onClick={() => void startMicrophone()}
            disabled={
              microphoneStatus !== 'off' ||
              socketStatus !== 'connected'
            }
          >
            Start microphone
          </button>

          <button
            type="button"
            onClick={() => void stopMicrophone()}
            disabled={microphoneStatus === 'off'}
          >
            Stop microphone
          </button>
        </div>

        {microphoneError && (
          <p className="error">Microphone error: {microphoneError}</p>
        )}

        <h3>Microphone level</h3>

        <progress value={microphoneLevel} max={100} />

        <p>{microphoneLevel}%</p>
      </section>

      <section className="card">
        <h2>Microphone settings</h2>

        <pre>
          {`Audio processing sample rate: ${
            audioProcessingSampleRate
              ? `${audioProcessingSampleRate} Hz`
              : 'unknown'
          }
Channels: ${microphoneSettings?.channelCount ?? 'unknown'}
Echo cancellation: ${displayBoolean(
            microphoneSettings?.echoCancellation,
          )}
Noise suppression: ${displayBoolean(
            microphoneSettings?.noiseSuppression,
          )}
Auto gain control: ${displayBoolean(
            microphoneSettings?.autoGainControl,
          )}`}
        </pre>
      </section>

      <section className="card">
        <h2>PCM audio capture</h2>

        <p>
          Audio chunks created: <strong>{audioChunkCount}</strong>
        </p>

        <p>
          Audio bytes captured: <strong>{audioBytesCaptured}</strong>
        </p>

        <p>
          Audio chunks sent to FastAPI:{' '}
          <strong>{audioChunksSent}</strong>
        </p>

        <p>
          Audio bytes sent to FastAPI:{' '}
          <strong>{audioBytesSent}</strong>
        </p>

        <p>
          Audio chunks dropped: <strong>{droppedAudioChunks}</strong>
        </p>

        <p>
          ASR output sample rate:{' '}
          <strong>
            {asrSampleRate
              ? `${asrSampleRate} Hz`
              : 'Waiting for audio'}
          </strong>
        </p>

        <p>
          Samples per 20 ms chunk:{' '}
          <strong>{samplesPerChunk ?? 'Waiting for audio'}</strong>
        </p>

        <p>
          Bytes per chunk:{' '}
          <strong>{bytesPerChunk ?? 'Waiting for audio'}</strong>
        </p>
      </section>
    </main>
  );
}

export default App;
