class AudioCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    // The browser's AudioContext sample rate.
    this.inputSampleRate = sampleRate;

    // The sample rate required by our ASR pipeline.
    this.targetSampleRate = 24000;

    // How far we move through the input for every output sample.
    this.inputSamplesPerOutputSample =
      this.inputSampleRate / this.targetSampleRate;

    // Samples waiting to be resampled.
    this.inputBuffer = [];

    // Our current position inside the input buffer.
    this.readPosition = 0;

    // We want one chunk every 20 milliseconds.
    this.chunkDurationSeconds = 0.02;

    // 24,000 × 0.02 = 480 samples.
    this.outputSamplesPerChunk = Math.round(
      this.targetSampleRate * this.chunkDurationSeconds,
    );

    this.outputChunk = new Int16Array(this.outputSamplesPerChunk);
    this.outputChunkOffset = 0;
  }

  process(inputs, outputs) {
    const input = inputs[0]?.[0];
    const output = outputs[0]?.[0];

    if (!input) {
      return true;
    }

    // The worklet must remain connected to the audio graph,
    // but we do not want microphone sound coming through speakers.
    if (output) {
      output.fill(0);
    }

    // Add the newest microphone samples to our waiting buffer.
    for (let index = 0; index < input.length; index += 1) {
      this.inputBuffer.push(input[index]);
    }

    this.resampleAvailableAudio();

    return true;
  }

  resampleAvailableAudio() {
    /*
     * For every 24 kHz output sample, find its position
     * between two 44.1 kHz input samples.
     */
    while (this.readPosition + 1 < this.inputBuffer.length) {
      const leftIndex = Math.floor(this.readPosition);
      const rightIndex = leftIndex + 1;

      const distanceFromLeft = this.readPosition - leftIndex;

      const leftSample = this.inputBuffer[leftIndex];
      const rightSample = this.inputBuffer[rightIndex];

      // Estimate a sample between the two neighbouring samples.
      const resampledSample =
        leftSample + (rightSample - leftSample) * distanceFromLeft;

      this.addSampleToOutputChunk(resampledSample);

      this.readPosition += this.inputSamplesPerOutputSample;
    }

    /*
     * Remove samples that we have finished using.
     *
     * We keep the fractional position so that resampling remains
     * continuous between AudioWorklet process calls.
     */
    const consumedSamples = Math.floor(this.readPosition);

    if (consumedSamples > 0) {
      this.inputBuffer.splice(0, consumedSamples);
      this.readPosition -= consumedSamples;
    }
  }

  addSampleToOutputChunk(floatSample) {
    // Protect against values outside the normal audio range.
    const safeSample = Math.max(-1, Math.min(1, floatSample));

    // Convert Float32 audio (-1 to 1) into signed PCM16.
    const pcm16Sample =
      safeSample < 0 ? safeSample * 32768 : safeSample * 32767;

    this.outputChunk[this.outputChunkOffset] = pcm16Sample;
    this.outputChunkOffset += 1;

    if (this.outputChunkOffset === this.outputSamplesPerChunk) {
      this.sendOutputChunk();
    }
  }

  sendOutputChunk() {
    const audioBuffer = this.outputChunk.buffer;

    this.port.postMessage(
      {
        type: 'audio-chunk',
        audioBuffer,
        inputSampleRate: this.inputSampleRate,
        outputSampleRate: this.targetSampleRate,
        sampleCount: this.outputSamplesPerChunk,
      },
      [audioBuffer],
    );

    // The previous buffer was transferred, so create a new one.
    this.outputChunk = new Int16Array(this.outputSamplesPerChunk);
    this.outputChunkOffset = 0;
  }
}

registerProcessor('audio-capture-processor', AudioCaptureProcessor);
