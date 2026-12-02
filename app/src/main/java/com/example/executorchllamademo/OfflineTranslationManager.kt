package com.example.executorchllamademo

import android.os.Handler
import android.os.Looper
import android.util.Log
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.Translator
import com.google.mlkit.nl.translate.TranslatorOptions

/**
 * Translation engine for the existing on-device AI pipelines.
 *
 * Preparation may download models over Wi-Fi.
 * Translation itself never requests a download.
 *
 * The caller must prepare the language before using it offline.
 * Callbacks are delivered on the Android main thread.
 */
object OfflineTranslationManager {

    private const val TAG = "OFFLINE_TRANSLATION"

    private val mainHandler = Handler(Looper.getMainLooper())

    val supportedLanguages = setOf(
        "en", "hi", "ur", "te", "ar", "es"
    )

    private fun onMain(action: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            action()
        } else {
            mainHandler.post(action)
        }
    }

    private fun createTranslator(
        source: String,
        target: String
    ): Translator {

        val options = TranslatorOptions.Builder()
            .setSourceLanguage(source)
            .setTargetLanguage(target)
            .build()

        return Translation.getClient(options)
    }

    /**
     * Explicitly provision models for English <-> selected language.
     *
     * Non-English languages use English as the pivot because our
     * existing SmolVLM2 and Llama 3 pipelines operate in English.
     *
     * A Wi-Fi connection may be needed on first preparation.
     */
    fun prepareLanguage(
        languageCode: String,
        onComplete: (Result<Unit>) -> Unit
    ) {
        if (languageCode !in supportedLanguages) {
            onMain {
                onComplete(
                    Result.failure(
                        IllegalArgumentException(
                            "Unsupported language: $languageCode"
                        )
                    )
                )
            }
            return
        }

        if (languageCode == TranslateLanguage.ENGLISH) {
            Log.i(TAG, "MODEL_BUILT_IN code=en")
            onMain {
                onComplete(Result.success(Unit))
            }
            return
        }

        try {
            val modelManager =
                com.google.mlkit.common.model.RemoteModelManager
                    .getInstance()

            val remoteModel =
                com.google.mlkit.nl.translate.TranslateRemoteModel
                    .Builder(languageCode)
                    .build()

            val conditions = DownloadConditions.Builder()
                .build()

            Log.i(
                TAG,
                "MODEL_DOWNLOAD_REQUEST code=$languageCode wifiRequired=false meteredAllowed=true"
            )

            modelManager.download(remoteModel, conditions)
                .addOnCompleteListener { downloadTask ->

                    if (!downloadTask.isSuccessful) {
                        val error = downloadTask.exception
                            ?: IllegalStateException(
                                "Model download failed"
                            )

                        val mlKitCode =
                            (error as? com.google.mlkit.common.MlKitException)
                                ?.errorCode

                        Log.e(
                            TAG,
                            "MODEL_DOWNLOAD_FAILED " +
                                "code=$languageCode mlKitCode=$mlKitCode",
                            error
                        )

                        onMain {
                            onComplete(Result.failure(error))
                        }

                    } else {
                        Log.i(
                            TAG,
                            "MODEL_DOWNLOAD_TASK_SUCCESS code=$languageCode"
                        )

                        modelManager.isModelDownloaded(remoteModel)
                            .addOnCompleteListener { verifyTask ->

                                if (
                                    verifyTask.isSuccessful &&
                                    verifyTask.result == true
                                ) {
                                    Log.i(
                                        TAG,
                                        "MODEL_INSTALL_VERIFIED code=$languageCode"
                                    )

                                    onMain {
                                        onComplete(Result.success(Unit))
                                    }

                                } else {
                                    val error = verifyTask.exception
                                        ?: IllegalStateException(
                                            "Downloaded model not found " +
                                                "in ML Kit inventory"
                                        )

                                    Log.e(
                                        TAG,
                                        "MODEL_INSTALL_NOT_VERIFIED " +
                                            "code=$languageCode",
                                        error
                                    )

                                    onMain {
                                        onComplete(
                                            Result.failure(error)
                                        )
                                    }
                                }
                            }
                    }
                }

        } catch (error: Exception) {
            Log.e(
                TAG,
                "MODEL_DOWNLOAD_EXCEPTION code=$languageCode",
                error
            )

            onMain {
                onComplete(Result.failure(error))
            }
        }
    }

    /**
     * Translate text using models that are already on-device.
     *
     * IMPORTANT: This method never calls downloadModelIfNeeded.
     * Missing models produce a failure rather than requiring network.
     */
    fun translatePrepared(
        text: String,
        sourceLanguageCode: String,
        targetLanguageCode: String,
        onComplete: (Result<String>) -> Unit
    ) {
        if (
            sourceLanguageCode !in supportedLanguages ||
            targetLanguageCode !in supportedLanguages
        ) {
            onMain {
                onComplete(
                    Result.failure(
                        IllegalArgumentException(
                            "Unsupported translation language"
                        )
                    )
                )
            }
            return
        }

        if (sourceLanguageCode == targetLanguageCode ||
            text.isEmpty()
        ) {
            onMain { onComplete(Result.success(text)) }
            return
        }

        if (
            sourceLanguageCode != TranslateLanguage.ENGLISH &&
            targetLanguageCode != TranslateLanguage.ENGLISH
        ) {
            onMain {
                onComplete(
                    Result.failure(
                        IllegalArgumentException(
                            "Translation must use English as one endpoint"
                        )
                    )
                )
            }
            return
        }

        var translator: Translator? = null

        try {
            translator = createTranslator(
                sourceLanguageCode,
                targetLanguageCode
            )

            val client = translator

            client.translate(text)
                .addOnCompleteListener { task ->

                    val result = if (task.isSuccessful) {
                        Log.i(
                            TAG,
                            "LOCAL_TRANSLATION_SUCCESS " +
                                "$sourceLanguageCode->$targetLanguageCode"
                        )

                        Result.success(task.result)

                    } else {
                        val error = task.exception
                            ?: IllegalStateException(
                                "Offline translation failed"
                            )

                        Log.e(
                            TAG,
                            "LOCAL_TRANSLATION_FAILED " +
                                "$sourceLanguageCode->$targetLanguageCode",
                            error
                        )

                        Result.failure(error)
                    }

                    runCatching { client.close() }

                    onMain { onComplete(result) }
                }

        } catch (error: Exception) {
            translator?.let { runCatching { it.close() } }

            Log.e(
                TAG,
                "LOCAL_TRANSLATION_ERROR",
                error
            )

            onMain {
                onComplete(Result.failure(error))
            }
        }
    }
}
