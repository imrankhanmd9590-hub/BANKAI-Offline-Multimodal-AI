package com.example.executorchllamademo

import android.content.Context
import org.json.JSONObject
import org.vosk.Model
import org.vosk.Recognizer
import java.io.File
import java.io.FileInputStream

class VoskTranscriber(context: Context) {
    private val modelDirectory =
        File(context.filesDir, "vosk-model-small-en-us-0.15")

    fun transcribe(wavFile: File): String {
        require(File(modelDirectory, "am/final.mdl").exists()) {
            "Offline speech model is missing. Import it first."
        }

        require(wavFile.exists() && wavFile.length() > 44) {
            "Recording is empty or missing."
        }

        val model = Model(modelDirectory.absolutePath)

        try {
            Recognizer(model, 16000.0f).use { recognizer ->
                FileInputStream(wavFile).use { input ->
                    input.skip(44) // Skip the WAV header; Vosk receives raw PCM.
                    val buffer = ByteArray(4096)
                    val transcript = StringBuilder()

                    while (true) {
                        val count = input.read(buffer)
                        if (count <= 0) break

                        if (recognizer.acceptWaveForm(buffer, count)) {
                            val text = JSONObject(recognizer.result)
                                .optString("text")
                            if (text.isNotBlank()) {
                                transcript.append(text).append(' ')
                            }
                        }
                    }

                    val finalText = JSONObject(recognizer.finalResult)
                        .optString("text")
                    if (finalText.isNotBlank()) {
                        transcript.append(finalText)
                    }

                    return transcript.toString().trim()
                }
            }
        } finally {
            model.close()
        }
    }
}
