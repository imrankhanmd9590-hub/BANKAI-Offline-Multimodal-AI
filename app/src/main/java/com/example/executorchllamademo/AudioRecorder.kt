package com.example.executorchllamademo

import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.util.concurrent.atomic.AtomicBoolean

class AudioRecorder(context: Context) {
    private val outputFile = File(context.filesDir, "microphone_recording.wav")
    private var recorder: AudioRecord? = null
    private var recordingThread: Thread? = null
    private val isRecording = AtomicBoolean(false)

    fun start(): File {
        check(!isRecording.get()) { "Recording is already in progress" }

        val sampleRate = 16000
        val channelConfig = AudioFormat.CHANNEL_IN_MONO
        val audioFormat = AudioFormat.ENCODING_PCM_16BIT
        val minBufferSize = AudioRecord.getMinBufferSize(
            sampleRate, channelConfig, audioFormat
        )
        require(minBufferSize > 0) { "Microphone recording is not supported on this device" }

        val audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            sampleRate,
            channelConfig,
            audioFormat,
            maxOf(minBufferSize, sampleRate)
        )
        check(audioRecord.state == AudioRecord.STATE_INITIALIZED) {
            audioRecord.release()
            "Could not initialise microphone"
        }

        outputFile.parentFile?.mkdirs()
        FileOutputStream(outputFile).use { it.write(ByteArray(44)) }

        recorder = audioRecord
        audioRecord.startRecording()
        isRecording.set(true)

        recordingThread = Thread {
            FileOutputStream(outputFile, true).use { stream ->
                val buffer = ByteArray(maxOf(minBufferSize, 4096))
                while (isRecording.get()) {
                    val count = audioRecord.read(buffer, 0, buffer.size)
                    if (count > 0) stream.write(buffer, 0, count)
                }
            }
        }.apply { start() }

        return outputFile
    }

    fun stop(): File? {
        val audioRecord = recorder ?: return null
        isRecording.set(false)
        try {
            audioRecord.stop()
        } catch (_: IllegalStateException) {
        }
        recordingThread?.join(1000)
        audioRecord.release()
        recorder = null
        recordingThread = null

        if (!outputFile.exists() || outputFile.length() <= 44) return null
        writeWavHeader(outputFile)
        return outputFile
    }

    private fun writeWavHeader(file: File) {
        val dataLength = (file.length() - 44).toInt()
        val sampleRate = 16000
        val header = ByteArray(44)
        fun putAscii(offset: Int, value: String) {
            value.toByteArray(Charsets.US_ASCII).copyInto(header, offset)
        }
        fun putInt(offset: Int, value: Int) {
            for (i in 0..3) header[offset + i] = (value shr (8 * i)).toByte()
        }
        fun putShort(offset: Int, value: Int) {
            header[offset] = value.toByte()
            header[offset + 1] = (value shr 8).toByte()
        }

        putAscii(0, "RIFF")
        putInt(4, dataLength + 36)
        putAscii(8, "WAVE")
        putAscii(12, "fmt ")
        putInt(16, 16)
        putShort(20, 1)
        putShort(22, 1)
        putInt(24, sampleRate)
        putInt(28, sampleRate * 2)
        putShort(32, 2)
        putShort(34, 16)
        putAscii(36, "data")
        putInt(40, dataLength)

        RandomAccessFile(file, "rw").use {
            it.seek(0)
            it.write(header)
        }
    }
}
