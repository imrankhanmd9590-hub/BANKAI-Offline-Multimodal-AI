package com.example.executorchllamademo

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/** English-only, explicitly offline, opt-in speech playback for BANKAI. */
class OfflineTtsController(context: Context) : TextToSpeech.OnInitListener {
    private val mainHandler = Handler(Looper.getMainLooper())
    private var engine: TextToSpeech? = null
    private var closed = false
    private var activeUtteranceId: String? = null

    var isReady by mutableStateOf(false)
        private set
    var speakingMessageId by mutableStateOf<String?>(null)
        private set
    var statusMessage by mutableStateOf("Offline voice is initialising")
        private set

    init {
        // This Google TTS engine is confirmed installed on the Pixel 6 Pro.
        // A network-dependent voice is never selected.
        engine = TextToSpeech(context.applicationContext, this, "com.google.android.tts")
    }

    override fun onInit(status: Int) {
        // Android can notify errors before constructor assignment completes.
        mainHandler.post {
            if (closed) return@post
            val tts = engine ?: return@post
            if (status != TextToSpeech.SUCCESS) {
                statusMessage = "Android text-to-speech engine failed to initialise"
                return@post
            }
            try {
                val voice = tts.voices.orEmpty()
                    .filter { candidate ->
                        candidate.locale.language == "en" &&
                            !candidate.isNetworkConnectionRequired &&
                            candidate.features?.contains(
                                TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED
                            ) != true
                    }
                    .sortedWith(
                        compareByDescending<Voice> { it.locale.country == "GB" }
                            .thenByDescending { it.quality }
                    )
                    .firstOrNull()

                if (voice == null) {
                    statusMessage = "No installed offline English TTS voice. Check Android speech settings."
                    return@post
                }
                if (tts.setVoice(voice) != TextToSpeech.SUCCESS) {
                    statusMessage = "Could not select the offline English voice"
                    return@post
                }
                tts.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String) = Unit

                    override fun onDone(utteranceId: String) {
                        mainHandler.post { finishIfActive(utteranceId, null) }
                    }

                    override fun onError(utteranceId: String) {
                        mainHandler.post {
                            finishIfActive(utteranceId, "Offline speech synthesis failed")
                        }
                    }
                })
                isReady = true
                statusMessage = "Offline English voice ready: ${voice.name}"
            } catch (error: Exception) {
                isReady = false
                statusMessage = "Offline voice unavailable: ${error.message}"
            }
        }
    }

    private fun finishIfActive(utteranceId: String, error: String?) {
        if (closed || activeUtteranceId != utteranceId) return
        activeUtteranceId = null
        speakingMessageId = null
        if (error != null) statusMessage = error
    }

    fun speak(messageId: String, text: String): Boolean {
        val tts = engine
        if (!isReady || tts == null || closed) return false
        val message = text.trim()
        if (message.isEmpty()) return false

        val maxChars = (TextToSpeech.getMaxSpeechInputLength() - 1).coerceAtLeast(100)
        val toSpeak = message.take(maxChars)
        val utteranceId = "BANKAI_TTS_${System.nanoTime()}"
        val result = tts.speak(toSpeak, TextToSpeech.QUEUE_FLUSH, null, utteranceId)
        if (result != TextToSpeech.SUCCESS) {
            statusMessage = "Offline speech request failed"
            return false
        }
        activeUtteranceId = utteranceId
        speakingMessageId = messageId
        statusMessage = if (message.length > maxChars) {
            "Speaking the first part only; long-reply playback is not yet implemented"
        } else {
            "Speaking offline"
        }
        return true
    }

    fun stop() {
        activeUtteranceId = null
        speakingMessageId = null
        engine?.stop()
    }

    fun shutdown() {
        if (closed) return
        closed = true
        stop()
        isReady = false
        engine?.shutdown()
        engine = null
    }
}
