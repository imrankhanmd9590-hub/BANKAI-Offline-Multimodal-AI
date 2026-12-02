/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package com.example.executorchllamademo.ui.viewmodel

import android.app.ActivityManager
import android.app.Application
import android.content.Context
import android.net.Uri
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import com.example.executorchllamademo.BackendType
import com.example.executorchllamademo.AppSettings
import com.example.executorchllamademo.DemoSharedPreferences
import com.example.executorchllamademo.ETImage
import com.example.executorchllamademo.ETLogging
import com.example.executorchllamademo.Message
import com.example.executorchllamademo.MessageType
import com.example.executorchllamademo.ModelConfiguration
import com.example.executorchllamademo.ModelType
import com.example.executorchllamademo.ModelUtils
import com.example.executorchllamademo.PromptFormat
import com.example.executorchllamademo.SkinClassifier
import com.example.executorchllamademo.ModuleSettings
import com.google.gson.Gson
import com.google.gson.GsonBuilder
import com.google.gson.InstanceCreator
import com.google.gson.reflect.TypeToken
import org.json.JSONException
import org.json.JSONObject
import org.pytorch.executorch.ExecutorchRuntimeException
import org.pytorch.executorch.extension.llm.LlmCallback
import org.pytorch.executorch.extension.llm.LlmModule
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.Paths
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

class ChatViewModel(application: Application) : AndroidViewModel(application), LlmCallback {

    private val _messages = mutableStateListOf<Message>()

    // Compose-observed state must be updated on the UI thread.
    private val mainThreadHandler =
        android.os.Handler(android.os.Looper.getMainLooper())
    val messages: List<Message> = _messages

    var inputText by mutableStateOf("")
    var isModelReady by mutableStateOf(false)
    var isGenerating by mutableStateOf(false)
    var thinkMode by mutableStateOf(false)
    var showMediaSelector by mutableStateOf(false)
    var ramUsage by mutableStateOf("0 MB")
    var showMediaButtons by mutableStateOf(false)
    var supportsImageInput by mutableStateOf(false)
    var supportsAudioInput by mutableStateOf(false)

    // SmolVLM2 runs through llama.cpp JNI, independently of ExecuTorch.
    // Default off to preserve the existing model and skin-classifier workflow.
    var isSmolVlmMode by mutableStateOf(false)
        private set

    // Persist the user's selected assistant language locally.
    private val languagePreferences =
        getApplication<Application>().getSharedPreferences(
            "assistant_language_preferences",
            android.content.Context.MODE_PRIVATE
        )

    var selectedLanguageCode by mutableStateOf(
        languagePreferences.getString("language_code", "en") ?: "en"
    )
        private set

    fun setAssistantLanguage(code: String) {
        if (isGenerating || languagePreparationBusy || languageTestBusy) return

        val supported = setOf(
            "en", "hi", "ur", "te", "ar", "es"
        )

        if (code !in supported) return

        selectedLanguageCode = code

        languagePreferences.edit()
            .putString("language_code", code)
            .apply()

        android.util.Log.i(
            "ChatViewModel",
            "ASSISTANT_LANGUAGE_SELECTED: $code"
        )
    }

    var languagePreparationBusy by mutableStateOf(false)
        private set

    var languagePreparationStatus by mutableStateOf(
        "Choose a language, then prepare its offline pack."
    )
        private set

    var languageInventoryStatus by mutableStateOf(
        "Installed language models not checked."
    )
        private set

    var languageTestBusy by mutableStateOf(false)
        private set

    var languageTestStatus by mutableStateOf(
        "Offline translation not tested."
    )
        private set

    fun testSelectedLanguageOffline() {
        if (isGenerating ||
            languagePreparationBusy ||
            languageTestBusy
        ) return

        val code = selectedLanguageCode

        if (code == "en") {
            languageTestStatus =
                "Select a non-English language."
            return
        }

        languageTestBusy = true
        languageTestStatus =
            "Testing locally installed translation model..."

        Log.i(
            "OFFLINE_TRANSLATION",
            "OFFLINE_TEST_START code=$code"
        )

        fun finishTest(status: String) {
            mainThreadHandler.post {
                languageTestBusy = false
                languageTestStatus = status

                Log.i(
                    "OFFLINE_TRANSLATION",
                    "OFFLINE_TEST_FINISHED code=$code status=$status"
                )
            }
        }

        try {
            val model =
                com.google.mlkit.nl.translate.TranslateRemoteModel
                    .Builder(code)
                    .build()

            val manager =
                com.google.mlkit.common.model.RemoteModelManager
                    .getInstance()

            manager.isModelDownloaded(model)
                .addOnCompleteListener { inventory ->

                    if (!inventory.isSuccessful) {
                        Log.e(
                            "OFFLINE_TRANSLATION",
                            "OFFLINE_TEST_INVENTORY_FAILED",
                            inventory.exception
                        )

                        finishTest(
                            "Could not check installed language model."
                        )

                    } else if (inventory.result != true) {
                        finishTest(
                            "Language model not installed: $code"
                        )

                    } else {
                        val sample =
                            "A small cat is sleeping in the garden."

                        com.example.executorchllamademo
                            .OfflineTranslationManager
                            .translatePrepared(
                                sample, "en", code
                            ) { forward ->

                                val translated =
                                    forward.getOrNull().orEmpty()

                                if (translated.isBlank()) {
                                    Log.e(
                                        "OFFLINE_TRANSLATION",
                                        "OFFLINE_TEST_FORWARD_FAILED",
                                        forward.exceptionOrNull()
                                    )

                                    finishTest(
                                        "English to $code translation failed."
                                    )

                                } else {
                                    Log.i(
                                        "OFFLINE_TRANSLATION",
                                        "OFFLINE_TEST_FORWARD " +
                                            "code=$code text=$translated"
                                    )

                                    com.example.executorchllamademo
                                        .OfflineTranslationManager
                                        .translatePrepared(
                                            translated, code, "en"
                                        ) { reverse ->

                                            val english =
                                                reverse.getOrNull()
                                                    .orEmpty()

                                            if (english.isBlank()) {
                                                Log.e(
                                                    "OFFLINE_TRANSLATION",
                                                    "OFFLINE_TEST_REVERSE_FAILED",
                                                    reverse.exceptionOrNull()
                                                )

                                                finishTest(
                                                    "$code to English translation failed."
                                                )

                                            } else {
                                                Log.i(
                                                    "OFFLINE_TRANSLATION",
                                                    "OFFLINE_TEST_REVERSE " +
                                                        "code=$code text=$english"
                                                )

                                                finishTest(
                                                    "Offline test PASS: en -> $code -> en"
                                                )
                                            }
                                        }
                                }
                            }
                    }
                }

        } catch (error: Exception) {
            Log.e(
                "OFFLINE_TRANSLATION",
                "OFFLINE_TEST_EXCEPTION",
                error
            )

            finishTest(
                "Offline translation test failed: " +
                    (error.localizedMessage ?: "Unknown error")
            )
        }
    }

    fun inspectInstalledLanguagePacks() {
        val selectedCode = selectedLanguageCode

        languageInventoryStatus =
            "Checking installed translation models..."

        android.util.Log.i(
            "OFFLINE_TRANSLATION",
            "MODEL_INVENTORY_REQUEST target=$selectedCode"
        )

        try {
            val manager =
                com.google.mlkit.common.model.RemoteModelManager
                    .getInstance()

            manager.getDownloadedModels(
                com.google.mlkit.nl.translate.TranslateRemoteModel::class.java
            ).addOnCompleteListener { task ->

                mainThreadHandler.post {
                    if (task.isSuccessful) {
                        val downloadedCodes = task.result
                            .map { it.language }
                            .sorted()

                        val available =
                            selectedCode == "en" ||
                            selectedCode in downloadedCodes

                        android.util.Log.i(
                            "OFFLINE_TRANSLATION",
                            "MODEL_INVENTORY_RESULT " +
                                "target=$selectedCode " +
                                "available=$available " +
                                "downloaded=$downloadedCodes"
                        )

                        languageInventoryStatus =
                            if (available) {
                                "Model installed: $selectedCode"
                            } else {
                                "Model not installed: $selectedCode"
                            }
                    } else {
                        val error = task.exception

                        android.util.Log.e(
                            "OFFLINE_TRANSLATION",
                            "MODEL_INVENTORY_FAILED",
                            error
                        )

                        languageInventoryStatus =
                            "Unable to check installed models: " +
                                (error?.localizedMessage
                                    ?: "Unknown error")
                    }
                }
            }
        } catch (error: Exception) {
            android.util.Log.e(
                "OFFLINE_TRANSLATION",
                "MODEL_INVENTORY_ERROR",
                error
            )

            languageInventoryStatus =
                "Model inspection failed: " +
                    (error.localizedMessage ?: "Unknown error")
        }
    }

    fun prepareSelectedLanguage() {
        if (isGenerating || languagePreparationBusy) return

        val code = selectedLanguageCode

        if (code == "en") {
            languagePreparationStatus =
                "English is already available."
            return
        }

        languagePreparationBusy = true
        languagePreparationStatus =
            "Preparing offline language resources ($code)..."

        android.util.Log.i(
            "OFFLINE_TRANSLATION",
            "LANGUAGE_PREP_REQUEST code=$code"
        )

        com.example.executorchllamademo.OfflineTranslationManager
            .prepareLanguage(code) { result ->

                languagePreparationBusy = false

                if (result.isSuccess) {
                    languagePreparationStatus =
                        "Offline language resources ready: $code"

                    addSystemMessage(
                        "Offline language resources ready for $code. " +
                            "Translation in chat will be enabled in the next update."
                    )
                } else {
                    val reason = result.exceptionOrNull()
                        ?.localizedMessage ?: "Unknown error"

                    languagePreparationStatus =
                        "Language preparation failed: $reason"

                    addSystemMessage(
                        "Could not prepare language $code. " +
                            "Check Wi-Fi and try again."
                    )
                }
            }
    }

    fun toggleSmolVlmMode() {
        if (isGenerating) {
            addSystemMessage(
                "Please wait until generation finishes before switching vision mode."
            )
            return
        }

        isSmolVlmMode = !isSmolVlmMode

        addSystemMessage(
            if (isSmolVlmMode) {
                "SmolVLM2 Vision enabled. Attach a photo and ask a question."
            } else {
                "SmolVLM2 Vision disabled. Existing model mode restored."
            }
        )
    }

    // Thinking mode state: tracks whether we're inside a <think>...</think> block
    private var isInThinkingBlock = false

    private val _selectedImages = mutableStateListOf<Uri>()
    val selectedImages: List<Uri> = _selectedImages

    // Dialog states
    var showModelLoadErrorDialog by mutableStateOf(false)
    var modelLoadError by mutableStateOf("")

    // LoRA mode state
    var isLoraMode by mutableStateOf(false)
        private set
    var availableModels by mutableStateOf<List<ModelConfiguration>>(emptyList())
        private set
    var activeModelId by mutableStateOf("")
        private set

    // Map of loaded LlmModules by model ID for LoRA mode
    private val loadedModules = mutableMapOf<String, LlmModule>()

    private var module: LlmModule? = null
    @Volatile
    private var llamaTranslationCancelRequested = false

    private var llamaTranslationLanguage: String? = null
    private val llamaEnglishOutput = StringBuilder()

    private var resultMessage: Message? = null
    private val demoSharedPreferences = DemoSharedPreferences(application)
    private var currentSettingsFields = ModuleSettings()
    private var appSettings = AppSettings()
    private var promptID = 0
    private var sawStartHeaderId = false
    private var audioFileToPrefill: String? = null
    private var shouldAddSystemPrompt = true

    private val executor: Executor = Executors.newSingleThreadExecutor()

    // Temporary diagnostics for synchronous ExecuTorch LLM generation.
    private val diagnosticCallbackCount = AtomicInteger(0)
    @Volatile private var diagnosticGenerationStartMs = 0L
    private val contentResolver = application.contentResolver
    private val skinClassifier by lazy { SkinClassifier(application) }

    init {
        // Check for clear chat history flag BEFORE loading saved messages
        val moduleSettings = demoSharedPreferences.getModuleSettings()
        appSettings = demoSharedPreferences.getAppSettings()
        if (moduleSettings.isClearChatHistory) {
            // Clear the flag and don't load messages
            // Keep isLoadModel flag so model still loads in checkAndLoadSettings()
            demoSharedPreferences.removeExistingMessages()
            demoSharedPreferences.saveModuleSettings(moduleSettings.copy(isClearChatHistory = false))
            // Don't update currentSettingsFields here - let checkAndLoadSettings() handle it
            // so it detects the change and loads the model if needed
        } else {
            loadSavedMessages()
        }
    }

    private fun loadSavedMessages() {
        val appSettings = demoSharedPreferences.getAppSettings()
        // Only load saved messages if saveChatHistory is enabled
        if (!appSettings.saveChatHistory) {
            // Clear any existing saved messages since saving is disabled
            demoSharedPreferences.removeExistingMessages()
            return
        }

        val existingMsgJSON = demoSharedPreferences.getSavedMessages()
        if (existingMsgJSON.isNotEmpty()) {
            // Use InstanceCreator so that Gson calls the Message constructor (which
            // assigns default values like id = UUID). Without this, Gson uses
            // Unsafe.allocateInstance() and fields missing from old JSON become null.
            val gson = GsonBuilder()
                .registerTypeAdapter(Message::class.java, InstanceCreator<Message> {
                    Message("", false, MessageType.TEXT, 0)
                })
                .create()
            val type = object : TypeToken<ArrayList<Message>>() {}.type
            val savedMessages: ArrayList<Message>? = gson.fromJson(existingMsgJSON, type)
            savedMessages?.let {
                _messages.addAll(it)
                promptID = _messages.maxOfOrNull { msg -> msg.promptID }?.plus(1) ?: 0
            }
        }
    }

    fun saveMessages() {
        val appSettings = demoSharedPreferences.getAppSettings()
        // Only save messages if saveChatHistory is enabled
        if (appSettings.saveChatHistory) {
            demoSharedPreferences.addMessages(_messages.toList())
        } else {
            // Make sure no messages are persisted
            demoSharedPreferences.removeExistingMessages()
        }
    }

    private val systemPromptMessage = "To get started, select your desired model and tokenizer from the top right corner"

    fun checkAndLoadSettings() {
        val updatedSettingsFields = demoSharedPreferences.getModuleSettings()
        appSettings = demoSharedPreferences.getAppSettings()
        val isUpdated = currentSettingsFields != updatedSettingsFields
        val isLoadModel = updatedSettingsFields.isLoadModel

        // Update LoRA mode state
        isLoraMode = updatedSettingsFields.isLoraMode
        availableModels = updatedSettingsFields.models
        activeModelId = updatedSettingsFields.activeModelId

        if (isUpdated) {
            val settingsAfterClear = checkForClearChatHistory(updatedSettingsFields)

            if (isLoadModel) {
                // Update local copy BEFORE checking media capabilities
                val settingsWithLoadFlagCleared = settingsAfterClear.copy(isLoadModel = false)
                currentSettingsFields = settingsWithLoadFlagCleared
                demoSharedPreferences.saveModuleSettings(settingsWithLoadFlagCleared)

                // Update media capabilities after settings are updated
                setBackendMode(settingsAfterClear.backendType)

                if (isLoraMode && settingsAfterClear.hasModels()) {
                    // LoRA mode: Load all configured models
                    loadLoraModels(settingsAfterClear)
                } else {
                    // Legacy single-model mode
                    loadLocalModelAndParameters(
                        settingsAfterClear.modelFilePath,
                        settingsAfterClear.tokenizerFilePath,
                        settingsAfterClear.dataPath,
                        settingsAfterClear.temperature.toFloat()
                    )
                }
            } else {
                currentSettingsFields = settingsAfterClear.copy()
                // Update media capabilities after settings are updated
                setBackendMode(settingsAfterClear.backendType)
                if (module == null && loadedModules.isEmpty()) {
                    addSystemMessage(systemPromptMessage)
                }
            }
        } else {
            // Settings unchanged, but still update media capabilities for current settings
            setBackendMode(updatedSettingsFields.backendType)
            val modelPath = updatedSettingsFields.modelFilePath
            val tokenizerPath = updatedSettingsFields.tokenizerFilePath
            if (modelPath.isEmpty() || tokenizerPath.isEmpty()) {
                if (!isLoraMode || !updatedSettingsFields.hasModels()) {
                    addSystemMessage(systemPromptMessage)
                }
            }
        }
    }

    /**
     * Loads all models configured in LoRA mode.
     */
    private fun loadLoraModels(settings: ModuleSettings) {
        Thread {
            val sharedDataPath = settings.getEffectiveDataPath()

            // Build detailed loading message with args for each model
            val loadingDetails = StringBuilder("Loading ${settings.models.size} LoRA model(s):\n")
            settings.models.forEachIndexed { index, modelConfig ->
                if (modelConfig.isValid()) {
                    val dataFiles = mutableListOf<String>()
                    if (sharedDataPath.isNotEmpty()) {
                        dataFiles.add(sharedDataPath)
                    }
                    dataFiles.addAll(modelConfig.adapterFilePaths)

                    loadingDetails.append("\n${index + 1}. ${modelConfig.displayName}\n")
                    loadingDetails.append("   PTE: ${modelConfig.modelFilePath.substringAfterLast('/')}\n")
                    loadingDetails.append("   Tokenizer: ${modelConfig.tokenizerFilePath.substringAfterLast('/')}\n")
                    loadingDetails.append("   Data files: ${if (dataFiles.isEmpty()) "none" else dataFiles.joinToString(", ") { it.substringAfterLast('/') }}\n")
                }
            }

            val modelLoadingMessage = Message(loadingDetails.toString(), false, MessageType.SYSTEM, 0)
            _messages.add(modelLoadingMessage)
            isModelReady = false

            var loadedCount = 0
            var firstLoadedModelId: String? = null

            for (modelConfig in settings.models) {
                if (!modelConfig.isValid()) continue

                try {
                    // Build dataFiles list: foundation PTD + adapter PTDs
                    val dataFiles = mutableListOf<String>()
                    if (sharedDataPath.isNotEmpty()) {
                        dataFiles.add(sharedDataPath)
                    }
                    dataFiles.addAll(modelConfig.adapterFilePaths)

                    val dataFilesLog = if (dataFiles.isEmpty()) "no data files" else dataFiles.joinToString(", ")
                    ETLogging.getInstance().log(
                        "LoRA: Loading model ${modelConfig.displayName} with tokenizer ${modelConfig.tokenizerFilePath}, data files: $dataFilesLog"
                    )

                    val runStartTime = System.currentTimeMillis()
                    val llmModule = LlmModule(
                        ModelUtils.getModelCategory(modelConfig.modelType, modelConfig.backendType),
                        modelConfig.modelFilePath,
                        modelConfig.tokenizerFilePath,
                        modelConfig.temperature.toFloat(),
                        dataFiles.firstOrNull() ?: ""
                    )

                    llmModule.load()
                    val loadDuration = System.currentTimeMillis() - runStartTime

                    // Store in map
                    loadedModules[modelConfig.id] = llmModule
                    loadedCount++

                    if (firstLoadedModelId == null) {
                        firstLoadedModelId = modelConfig.id
                    }

                    ETLogging.getInstance().log(
                        "LoRA: Loaded ${modelConfig.displayName} in ${loadDuration.toFloat() / 1000} sec"
                    )
                } catch (e: ExecutorchRuntimeException) {
                    ETLogging.getInstance().log("LoRA: Failed to load ${modelConfig.displayName}: ${e.message}")
                    _messages.add(Message("Failed to load ${modelConfig.displayName}: ${e.message}", false, MessageType.SYSTEM, 0))
                }
            }

            _messages.remove(modelLoadingMessage)

            if (loadedCount > 0) {
                // Set the active module
                val activeId = if (settings.activeModelId.isNotEmpty() && loadedModules.containsKey(settings.activeModelId)) {
                    settings.activeModelId
                } else {
                    firstLoadedModelId ?: ""
                }

                activeModelId = activeId
                module = loadedModules[activeId]

                val activeModelName = settings.getModelById(activeId)?.displayName ?: "Unknown"
                _messages.add(Message(
                    "Successfully loaded $loadedCount model(s). Active: $activeModelName. Use the switch button to change models.",
                    false, MessageType.SYSTEM, 0
                ))
                isModelReady = true
            } else {
                _messages.add(Message("No models loaded. Please check your configuration.", false, MessageType.SYSTEM, 0))
                isModelReady = false
            }
        }.start()
    }

    /**
     * Switches to a different model in LoRA mode.
     * Creates a new LlmModule with the selected PTE and the same PTD.
     */
    fun switchToModel(modelId: String) {
        if (!isLoraMode) return
        if (isGenerating) {
            addSystemMessage("Cannot switch models while generating. Please wait or stop generation.")
            return
        }

        val modelConfig = currentSettingsFields.getModelById(modelId)
        if (modelConfig == null) {
            addSystemMessage("Model not found.")
            return
        }

        // Check if model is already loaded
        if (loadedModules.containsKey(modelId)) {
            // Just switch to the already loaded module
            module = loadedModules[modelId]
            activeModelId = modelId

            // Update settings with new active model
            currentSettingsFields = currentSettingsFields.setActiveModel(modelId)
            demoSharedPreferences.saveModuleSettings(currentSettingsFields)

            addSystemMessage("Switched to ${modelConfig.displayName}")
            ETLogging.getInstance().log("LoRA: Switched to already loaded model ${modelConfig.displayName}")
        } else {
            // Need to load the model first
            Thread {
                val sharedDataPath = currentSettingsFields.getEffectiveDataPath()
                addSystemMessage("Loading ${modelConfig.displayName}...")
                isModelReady = false

                try {
                    // Build dataFiles list: foundation PTD + adapter PTDs
                    val dataFiles = mutableListOf<String>()
                    if (sharedDataPath.isNotEmpty()) {
                        dataFiles.add(sharedDataPath)
                    }
                    dataFiles.addAll(modelConfig.adapterFilePaths)

                    val runStartTime = System.currentTimeMillis()
                    val llmModule = LlmModule(
                        ModelUtils.getModelCategory(modelConfig.modelType, modelConfig.backendType),
                        modelConfig.modelFilePath,
                        modelConfig.tokenizerFilePath,
                        modelConfig.temperature.toFloat(),
                        dataFiles.firstOrNull() ?: ""
                    )

                    llmModule.load()
                    val loadDuration = System.currentTimeMillis() - runStartTime

                    // Store and switch
                    loadedModules[modelId] = llmModule
                    module = llmModule
                    activeModelId = modelId

                    // Update settings
                    currentSettingsFields = currentSettingsFields.setActiveModel(modelId)
                    demoSharedPreferences.saveModuleSettings(currentSettingsFields)

                    addSystemMessage("Switched to ${modelConfig.displayName} (loaded in ${loadDuration.toFloat() / 1000} sec)")
                    ETLogging.getInstance().log("LoRA: Loaded and switched to ${modelConfig.displayName} in ${loadDuration.toFloat() / 1000} sec")
                    isModelReady = true
                } catch (e: ExecutorchRuntimeException) {
                    addSystemMessage("Failed to load ${modelConfig.displayName}: ${e.message}")
                    ETLogging.getInstance().log("LoRA: Failed to load ${modelConfig.displayName}: ${e.message}")
                    isModelReady = loadedModules.isNotEmpty()
                }
            }.start()
        }
    }

    private fun setBackendMode(backendType: BackendType) {
        // Media buttons visibility depends on backend (MediaTek doesn't support media)
        val backendSupportsMedia = when (backendType) {
            BackendType.XNNPACK, BackendType.QUALCOMM, BackendType.VULKAN -> true
            BackendType.MEDIATEK -> false
        }
        updateMediaCapabilities(backendSupportsMedia)
    }

    private fun updateMediaCapabilities(backendSupportsMedia: Boolean) {
        // In LoRA mode, use foundation model type; otherwise use regular model type
        val modelType = if (currentSettingsFields.isLoraMode) {
            currentSettingsFields.foundationModelType
        } else {
            currentSettingsFields.modelType
        }

        supportsImageInput = backendSupportsMedia && modelType.supportsImage()
        supportsAudioInput = backendSupportsMedia && modelType.supportsAudio()
        showMediaButtons = supportsImageInput || supportsAudioInput
        ETLogging.getInstance().log("updateMediaCapabilities: modelType=$modelType, supportsImage=${modelType.supportsImage()}, supportsAudio=${modelType.supportsAudio()}, showMediaButtons=$showMediaButtons")
    }

    private fun getCapabilityDescription(modelType: ModelType): String {
        return when {
            modelType.supportsImage() && modelType.supportsAudio() ->
                "You can send text, images, or audio for inference."
            modelType.supportsImage() ->
                "You can send text or images for inference."
            modelType.supportsAudio() ->
                "You can send text or audio for inference."
            else ->
                "You can send text for inference."
        }
    }

    private fun checkForClearChatHistory(updatedSettingsFields: ModuleSettings): ModuleSettings {
        if (updatedSettingsFields.isClearChatHistory) {
            _messages.clear()
            demoSharedPreferences.removeExistingMessages()
            val clearedSettings = updatedSettingsFields.copy(isClearChatHistory = false)
            demoSharedPreferences.saveModuleSettings(clearedSettings)
            module?.resetContext()
            shouldAddSystemPrompt = true
            promptID = 0
            return clearedSettings
        }
        return updatedSettingsFields
    }

    private fun loadLocalModelAndParameters(
        modelFilePath: String,
        tokenizerFilePath: String,
        dataPath: String,
        temperature: Float
    ) {
        Thread {
            setLocalModel(modelFilePath, tokenizerFilePath, dataPath, temperature)
        }.start()
    }

    private fun setLocalModel(
        modelPath: String,
        tokenizerPath: String,
        dataPath: String,
        temperature: Float
    ) {
        val modelLoadingMessage = Message("Loading model...", false, MessageType.SYSTEM, 0)
        ETLogging.getInstance().log(
            "Loading model $modelPath with tokenizer $tokenizerPath data path $dataPath"
        )

        isModelReady = false
        _messages.add(modelLoadingMessage)

        val runStartTime = System.currentTimeMillis()
        module = if (dataPath.isEmpty()) {
            LlmModule(
                ModelUtils.getModelCategory(
                    currentSettingsFields.modelType,
                    currentSettingsFields.backendType
                ),
                modelPath,
                tokenizerPath,
                temperature
            )
        } else {
            LlmModule(
                ModelUtils.getModelCategory(
                    currentSettingsFields.modelType,
                    currentSettingsFields.backendType
                ),
                modelPath,
                tokenizerPath,
                temperature,
                dataPath
            )
        }

        var loadDuration = System.currentTimeMillis() - runStartTime
        var modelInfo: String

        var loadSuccess = false
        try {
            ETLogging.getInstance().log(
                "INIT_ORDER_TEST: Loading skin classifier before Llama"
            )

            skinClassifier.preloadModule()

            ETLogging.getInstance().log(
                "INIT_ORDER_TEST: Skin classifier preloaded and cached"
            )

            ETLogging.getInstance().log(
                "INIT_ORDER_TEST: Now loading Llama"
            )

            module?.load()
            val pteName = modelPath.substringAfterLast('/')
            val tokenizerName = tokenizerPath.substringAfterLast('/')
            val capabilityText = getCapabilityDescription(currentSettingsFields.modelType)
            modelInfo = "Successfully loaded model. $pteName and tokenizer $tokenizerName in ${loadDuration.toFloat() / 1000} sec. $capabilityText"

            if (currentSettingsFields.modelType == ModelType.LLAVA_1_5) {
                val llavaPresetPrompt = PromptFormat.getLlavaPresetPrompt()
                ETLogging.getInstance().log("Llava start prefill prompt: $llavaPresetPrompt")
                module?.prefillPrompt(llavaPresetPrompt)
                ETLogging.getInstance().log("Llava completes prefill prompt")
            }
            loadSuccess = true
        } catch (e: ExecutorchRuntimeException) {
            modelInfo = "Model load failure: ${e.message}"
            loadDuration = 0
            modelLoadError = modelInfo
            showModelLoadErrorDialog = true
        }

        val modelLoadedMessage = Message(modelInfo, false, MessageType.SYSTEM, 0)
        val modelLoggingInfo = "Model path: $modelPath\n" +
                "Tokenizer path: $tokenizerPath\n" +
                "Backend: ${currentSettingsFields.backendType}\n" +
                "ModelType: ${ModelUtils.getModelCategory(currentSettingsFields.modelType, currentSettingsFields.backendType)}\n" +
                "Temperature: $temperature\n" +
                "Model loaded time: $loadDuration ms"
        ETLogging.getInstance().log("Load complete. $modelLoggingInfo")

        isModelReady = loadSuccess
        _messages.remove(modelLoadingMessage)
        _messages.add(modelLoadedMessage)
    }

    fun updateMemoryUsage() {
        val context = getApplication<Application>()
        val memoryInfo = ActivityManager.MemoryInfo()
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            ?: return
        activityManager.getMemoryInfo(memoryInfo)
        val totalMem = memoryInfo.totalMem / (1024 * 1024)
        val availableMem = memoryInfo.availMem / (1024 * 1024)
        val usedMem = totalMem - availableMem
        ramUsage = "${usedMem}MB"
    }

    fun toggleThinkMode() {
        thinkMode = !thinkMode
        val thinkingModeText = if (thinkMode) "on" else "off"
        _messages.add(Message("Thinking mode is $thinkingModeText", false, MessageType.SYSTEM, 0))
    }

    fun toggleMediaSelector() {
        showMediaSelector = !showMediaSelector
    }

    fun addImage(uri: Uri) {
        if (_selectedImages.size < MAX_NUM_OF_IMAGES) {
            _selectedImages.add(uri)
            // Image processing occurs when SmolVLM2 receives the question.
        }
    }

    fun removeImage(uri: Uri) {
        _selectedImages.remove(uri)
    }

    fun clearImages() {
        _selectedImages.clear()
    }

    fun setAudioFile(path: String) {
        audioFileToPrefill = path
        _messages.add(Message("Selected audio: $path", false, MessageType.SYSTEM, 0))
    }

    private fun prefillImageIfNeeded() {
        if (currentSettingsFields.modelType == ModelType.LLAVA_1_5 ||
            currentSettingsFields.modelType == ModelType.GEMMA_3
        ) {
            val processedImageList = getProcessedImagesForModel(_selectedImages)
            if (processedImageList.isNotEmpty()) {
                _messages.add(
                    Message("Starting image prefill.", false, MessageType.SYSTEM, 0)
                )
                executor.execute {
                    android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_MORE_FAVORABLE)
                    ETLogging.getInstance().log("Starting runnable prefill image")
                    val img = processedImageList[0]
                    ETLogging.getInstance().log("Starting prefill image")
                    if (currentSettingsFields.modelType == ModelType.LLAVA_1_5) {
                        module?.prefillImages(
                            img.getInts(),
                            img.width,
                            img.height,
                            ModelUtils.VISION_MODEL_IMAGE_CHANNELS
                        )
                    } else if (currentSettingsFields.modelType == ModelType.GEMMA_3) {
                        val gemmaPreImagePrompt = PromptFormat.getGemmaPreImagePrompt()
                        ETLogging.getInstance().log("Gemma prefill pre-image prompt: $gemmaPreImagePrompt")
                        module?.prefillPrompt(gemmaPreImagePrompt)
                        module?.prefillImages(
                            img.getFloats(),
                            img.width,
                            img.height,
                            ModelUtils.VISION_MODEL_IMAGE_CHANNELS
                        )
                    }
                }
            }
        }
    }

    private fun getInputImageSideSize(): Int {
        return when (currentSettingsFields.modelType) {
            ModelType.LLAVA_1_5 -> 336
            ModelType.GEMMA_3 -> 896
            else -> throw IllegalArgumentException("Unsupported model type: ${currentSettingsFields.modelType}")
        }
    }

    private fun getProcessedImagesForModel(uris: List<Uri>): List<ETImage> {
        val imageList = mutableListOf<ETImage>()
        uris.forEach { uri ->
            imageList.add(ETImage(contentResolver, uri, getInputImageSideSize()))
        }
        return imageList
    }

    @Volatile
    private var smolVlmRequestActive = false

    @Volatile
    private var smolVlmCancelRequested = false

    private fun translateSmolVlmText(
        text: String,
        sourceCode: String,
        targetCode: String
    ): String {
        check(
            android.os.Looper.myLooper() !=
                android.os.Looper.getMainLooper()
        ) {
            "Offline translation must not block the UI thread"
        }

        if (sourceCode == targetCode || text.isBlank()) {
            return text
        }

        val completed = java.util.concurrent.CountDownLatch(1)

        val translated =
            java.util.concurrent.atomic.AtomicReference<String?>(null)

        val failure =
            java.util.concurrent.atomic.AtomicReference<Throwable?>(null)

        com.example.executorchllamademo.OfflineTranslationManager
            .translatePrepared(
                text,
                sourceCode,
                targetCode
            ) { result ->
                if (result.isSuccess) {
                    translated.set(result.getOrNull())
                } else {
                    failure.set(
                        result.exceptionOrNull()
                            ?: IllegalStateException(
                                "Local translation failed"
                            )
                    )
                }

                completed.countDown()
            }

        val deadline =
            android.os.SystemClock.elapsedRealtime() + 30_000L

        while (
            !completed.await(
                100L,
                java.util.concurrent.TimeUnit.MILLISECONDS
            )
        ) {
            if (smolVlmCancelRequested) {
                throw java.util.concurrent.CancellationException(
                    "User stopped generation"
                )
            }

            if (
                android.os.SystemClock.elapsedRealtime() >= deadline
            ) {
                throw IllegalStateException(
                    "Offline translation timed out: " +
                        "$sourceCode->$targetCode"
                )
            }
        }

        if (smolVlmCancelRequested) {
            throw java.util.concurrent.CancellationException(
                "User stopped generation"
            )
        }

        failure.get()?.let { error ->
            throw IllegalStateException(
                "Offline translation failed " +
                    "$sourceCode->$targetCode: ${error.message}",
                error
            )
        }

        return translated.get()
            ?.takeIf { it.isNotBlank() }
            ?: throw IllegalStateException(
                "Offline translation returned empty text"
            )
    }

    private fun sendSmolVlmMessage() {
        if (
            isGenerating ||
            languagePreparationBusy ||
            languageTestBusy
        ) return

        if (_selectedImages.isEmpty()) {
            addSystemMessage(
                "SmolVLM2 Vision requires a photo. Attach an image first."
            )
            return
        }

        if (_selectedImages.size != 1) {
            addSystemMessage(
                "SmolVLM2 currently supports one image per question."
            )
            return
        }

        val context = getApplication<Application>()
        val modelFile = java.io.File(context.filesDir, "smolvlm/model.gguf")
        val projectorFile = java.io.File(context.filesDir, "smolvlm/mmproj.gguf")

        if (!modelFile.isFile || !projectorFile.isFile) {
            addSystemMessage(
                "SmolVLM2 model files are missing from app-private storage."
            )
            return
        }

        val imageUri = _selectedImages.first()
        val typedQuestion = inputText.trim()

        val question = typedQuestion.ifEmpty {
            "Describe this image in detail."
        }

        val languageAtSend = selectedLanguageCode
        val translateQuestion =
            languageAtSend != "en" && typedQuestion.isNotEmpty()

        val requestId = promptID++

        _messages.add(
            Message(imageUri.toString(), true, MessageType.IMAGE, requestId)
        )
        _messages.add(
            Message(question, true, MessageType.TEXT, requestId)
        )

        val response = Message("", false, MessageType.TEXT, requestId)
        _messages.add(response)

        inputText = ""
        _selectedImages.clear()
        showMediaSelector = false
        val visionBridge =
            com.example.executorchllamademo.SmolVlmBridge()

        visionBridge.nativeResetCancel()
        smolVlmCancelRequested = false
        smolVlmRequestActive = true
        isGenerating = true

        executor.execute {
            val started = System.currentTimeMillis()
            var temporaryImage: java.io.File? = null

            try {
                temporaryImage = java.io.File.createTempFile(
                    "smolvlm_chat_",
                    ".jpg",
                    context.cacheDir
                )

                val original = context.contentResolver.openInputStream(imageUri)
                    ?: error("Cannot open the selected image")

                original.use { input ->
                    val bitmap = android.graphics.BitmapFactory.decodeStream(input)
                        ?: error("Cannot decode the selected image")

                    val maxSide = 512
                    val longestSide = maxOf(bitmap.width, bitmap.height)

                    val scale = if (longestSide > maxSide) {
                        maxSide.toFloat() / longestSide.toFloat()
                    } else {
                        1f
                    }

                    val targetWidth = maxOf(1, (bitmap.width * scale).toInt())
                    val targetHeight = maxOf(1, (bitmap.height * scale).toInt())

                    val processedBitmap =
                        if (scale < 1f) {
                            android.graphics.Bitmap.createScaledBitmap(
                                bitmap,
                                targetWidth,
                                targetHeight,
                                true
                            )
                        } else {
                            bitmap
                        }

                    try {
                        android.util.Log.i(
                            "SMOLVLM_CHAT",
                            "Vision image resized: " +
                                "${bitmap.width}x${bitmap.height} -> " +
                                "${processedBitmap.width}x${processedBitmap.height}"
                        )

                        temporaryImage.outputStream().use { output ->
                            check(
                                processedBitmap.compress(
                                    android.graphics.Bitmap.CompressFormat.JPEG,
                                    85,
                                    output
                                )
                            ) { "JPEG conversion failed" }
                        }
                    } finally {
                        if (processedBitmap !== bitmap) {
                            processedBitmap.recycle()
                        }
                        bitmap.recycle()
                    }
                }

                val questionForModel =
                    if (translateQuestion) {
                        val english = translateSmolVlmText(
                            question,
                            languageAtSend,
                            "en"
                        )

                        Log.i(
                            "OFFLINE_TRANSLATION",
                            "VLM_INPUT_TRANSLATED " +
                                "language=$languageAtSend"
                        )

                        english
                    } else {
                        question
                    }

                if (smolVlmCancelRequested) {
                    throw java.util.concurrent.CancellationException(
                        "User stopped generation"
                    )
                }

                val answer =
                    visionBridge.nativeAnalyzeImage(
                            modelFile.absolutePath,
                            projectorFile.absolutePath,
                            temporaryImage.absolutePath,
                            questionForModel
                        )

                val localizedAnswer =
                    if (
                        smolVlmCancelRequested ||
                        languageAtSend == "en" ||
                        answer.isBlank()
                    ) {
                        answer
                    } else {
                        val translatedAnswer =
                            translateSmolVlmText(
                                answer,
                                "en",
                                languageAtSend
                            )

                        Log.i(
                            "OFFLINE_TRANSLATION",
                            "VLM_OUTPUT_TRANSLATED " +
                                "language=$languageAtSend"
                        )

                        translatedAnswer
                    }

                android.os.Handler(
                    android.os.Looper.getMainLooper()
                ).post {
                    response.appendText(
                        if (smolVlmCancelRequested) {
                            "Generation stopped by user."
                        } else {
                            localizedAnswer.ifBlank {
                                "SmolVLM2 returned an empty response."
                            }
                        }
                    )
                    val index = _messages.indexOfFirst { it === response }
                    if (index >= 0) {
                        response.totalGenerationTime =
                            System.currentTimeMillis() - started
                        _messages[index] = response.copy()
                    }
                    smolVlmRequestActive = false
                    isGenerating = false
                }
            } catch (error: Throwable) {
                android.util.Log.e(
                    "SMOLVLM_CHAT",
                    "SmolVLM2 chat inference failed",
                    error
                )

                android.os.Handler(
                    android.os.Looper.getMainLooper()
                ).post {
                    response.appendText(
                        if (
                            smolVlmCancelRequested ||
                            error is java.util.concurrent.CancellationException
                        ) {
                            "Generation stopped by user."
                        } else {
                            "SmolVLM2 inference/translation failed: " +
                                (error.message
                                    ?: error.javaClass.simpleName)
                        }
                    )
                    val index = _messages.indexOfFirst { it === response }
                    if (index >= 0) {
                        _messages[index] = response.copy()
                    }
                    smolVlmRequestActive = false
                    isGenerating = false
                }
            } finally {
                temporaryImage?.delete()
            }
        }
    }

    private fun translateLlamaQuestionBlocking(
        question: String,
        languageCode: String
    ): String {
        check(
            android.os.Looper.myLooper() !=
                android.os.Looper.getMainLooper()
        ) {
            "Question translation cannot block the UI thread"
        }

        val completed =
            java.util.concurrent.CountDownLatch(1)

        val translated =
            java.util.concurrent.atomic.AtomicReference<String?>(null)

        val failure =
            java.util.concurrent.atomic.AtomicReference<Throwable?>(null)

        com.example.executorchllamademo.OfflineTranslationManager
            .translatePrepared(
                question,
                languageCode,
                "en"
            ) { result ->
                translated.set(result.getOrNull())
                failure.set(result.exceptionOrNull())
                completed.countDown()
            }

        val deadline =
            android.os.SystemClock.elapsedRealtime() + 30_000L

        while (
            !completed.await(
                100L,
                java.util.concurrent.TimeUnit.MILLISECONDS
            )
        ) {
            if (llamaTranslationCancelRequested) {
                throw java.util.concurrent.CancellationException(
                    "Generation stopped by user"
                )
            }

            if (
                android.os.SystemClock.elapsedRealtime() >= deadline
            ) {
                throw IllegalStateException(
                    "Offline question translation timed out"
                )
            }
        }

        if (llamaTranslationCancelRequested) {
            throw java.util.concurrent.CancellationException(
                "Generation stopped by user"
            )
        }

        failure.get()?.let { throw it }

        return translated.get()
            ?.takeIf { it.isNotBlank() }
            ?: throw IllegalStateException(
                "Offline question translation returned no text"
            )
    }

    private fun replaceLlamaVisibleText(text: String) {
        check(
            android.os.Looper.myLooper() ==
                android.os.Looper.getMainLooper()
        )

        val previous = resultMessage ?: return

        val index = _messages.indexOfLast {
            it === previous
        }

        if (index < 0) return

        val replacement = Message(
            text,
            false,
            MessageType.TEXT,
            previous.promptID,
            previous.timestamp,
            previous.id
        )

        replacement.tokensPerSecond =
            previous.tokensPerSecond

        replacement.totalGenerationTime =
            previous.totalGenerationTime

        replacement.thinkingContent =
            previous.thinkingContent

        _messages[index] = replacement
        resultMessage = replacement
    }

    // A facility search is a directory lookup, not medical diagnosis.
    // No location permission or patient text is sent automatically.
    var pendingFacilityRequest by mutableStateOf<
        com.example.executorchllamademo.FacilitySearchRequest?
    >(null)
        private set

    fun acceptsFacilityQuery(text: String): Boolean {
        val router =
            com.example.executorchllamademo.MedicalFacilityRouter

        return router.parse(text) != null ||
            router.completeArea(pendingFacilityRequest, text) != null
    }

    // Results from the most recent NHS site search.
    var nhsSiteSelections by mutableStateOf<
        List<com.example.executorchllamademo.NhsSite>
    >(emptyList())
        private set

    fun openNhsSiteInMaps(index: Int) {
        val site = nhsSiteSelections.getOrNull(index)
            ?: return

        // User-initiated address handoff.
        // Does not access GPS or provide directions itself.
        val destination = listOf(
            site.name,
            site.address,
            site.town,
            site.postcode,
            "United Kingdom"
        ).filter {
            it.isNotBlank()
        }.joinToString(", ")

        val uri = android.net.Uri.parse(
            "geo:0,0?q=${android.net.Uri.encode(destination)}"
        )

        val intent = android.content.Intent(
            android.content.Intent.ACTION_VIEW,
            uri
        ).apply {
            addFlags(
                android.content.Intent.FLAG_ACTIVITY_NEW_TASK
            )
        }

        try {
            getApplication<Application>().startActivity(intent)

            Log.i(
                "MEDICAL_FACILITY",
                "NHS_SITE_MAP_INTENT_SENT " +
                    "odsCode=${site.odsCode}"
            )
        } catch (error: Exception) {
            Log.e(
                "MEDICAL_FACILITY",
                "NHS site map handoff failed",
                error
            )

            _messages.add(
                Message(
                    "Could not open a compatible map application. " +
                        "Use the facility postcode: ${site.postcode}",
                    false,
                    MessageType.TEXT,
                    promptID - 1
                )
            )
        }
    }

    fun openFacilitySearchInMaps() {
        val request = pendingFacilityRequest ?: return

        val search =
            com.example.executorchllamademo.MedicalFacilityRouter
                .mapQuery(request) ?: return

        val encoded = android.net.Uri.encode(search)
        val uri = android.net.Uri.parse("geo:0,0?q=$encoded")

        val intent = android.content.Intent(
            android.content.Intent.ACTION_VIEW,
            uri
        ).addFlags(
            android.content.Intent.FLAG_ACTIVITY_NEW_TASK
        )

        try {
            getApplication<Application>().startActivity(intent)
        } catch (error: Exception) {
            Log.w(
                "MEDICAL_FACILITY",
                "No compatible map application",
                error
            )

            _messages.add(
                Message(
                    "No compatible map application was found. " +
                        "Install a maps app or use an NHS service finder " +
                        "when internet access is available.",
                    false,
                    MessageType.TEXT,
                    promptID
                )
            )

            promptID++
        }
    }

    fun sendMessage() {
        // Handle explicit healthcare location searches before LLM inference.
        // Image analysis and ordinary medical questions remain unchanged.
        if (!isGenerating && _selectedImages.isEmpty()) {
            val router =
                com.example.executorchllamademo.MedicalFacilityRouter

            val facilityRequest =
                router.parse(inputText)
                    ?: router.completeArea(
                        pendingFacilityRequest,
                        inputText
                    )

            if (facilityRequest != null) {
                val userQuery = inputText.trim()

                _messages.add(
                    Message(
                        userQuery,
                        true,
                        MessageType.TEXT,
                        promptID
                    )
                )

                _messages.add(
                    Message(
                        router.response(
                            facilityRequest,
                            selectedLanguageCode
                        ),
                        false,
                        MessageType.TEXT,
                        promptID
                    )
                )

                promptID++
                pendingFacilityRequest = facilityRequest
                inputText = ""

                nhsSiteSelections = emptyList()

                Log.i(
                    "MEDICAL_FACILITY",
                    "FACILITY_SEARCH_READY " +
                        "category=${facilityRequest.serviceName} " +
                        "areaProvided=${facilityRequest.area != null}"
                )

                // Explicit location searches only.
                // The ODS dataset identifies NHS sites,
                // not verified diagnostic-test availability.
                val directoryEligible =
                    facilityRequest.area != null &&
                    (
                        facilityRequest.serviceName == "Hospital" ||
                        facilityRequest.serviceName ==
                            "Diagnostic centre"
                    )

                if (directoryEligible) {
                    val requestForLookup = facilityRequest
                    val lookupLanguage = selectedLanguageCode
                    val lookupPromptId = promptID - 1
                    val appContext =
                        getApplication<Application>()
                            .applicationContext

                    Thread(
                        {
                            var sitesForUi:
                                List<com.example.executorchllamademo.NhsSite> =
                                    emptyList()

                            val directoryResponse = try {
                                val results =
                                    com.example.executorchllamademo
                                        .OfflineNhsDirectory.search(
                                            appContext,
                                            requestForLookup,
                                            limit = 8
                                        )

                                sitesForUi = results

                                Log.i(
                                    "MEDICAL_FACILITY",
                                    "NHS_DIRECTORY_RESULTS " +
                                        "category=${requestForLookup.serviceName} " +
                                        "count=${results.size}"
                                )

                                com.example.executorchllamademo
                                    .NhsDirectoryFormatter.format(
                                        requestForLookup,
                                        results,
                                        lookupLanguage
                                    )
                            } catch (error: Exception) {
                                Log.e(
                                    "MEDICAL_FACILITY",
                                    "NHS directory lookup failed",
                                    error
                                )

                                if (lookupLanguage == "hi") {
                                    "ऑफ़लाइन NHS सूची इस समय उपलब्ध नहीं है। " +
                                        "कृपया Map विकल्प या आधिकारिक NHS सेवा खोज का उपयोग करें।"
                                } else {
                                    "The offline NHS directory could not be " +
                                        "opened. You can still use the care-map " +
                                        "search or the official NHS service finder."
                                }
                            }

                            android.os.Handler(
                                android.os.Looper.getMainLooper()
                            ).post {
                                if (
                                    pendingFacilityRequest ==
                                        requestForLookup
                                ) {
                                    nhsSiteSelections = sitesForUi

                                    _messages.add(
                                        Message(
                                            directoryResponse,
                                            false,
                                            MessageType.TEXT,
                                            lookupPromptId
                                        )
                                    )
                                }
                            }
                        },
                        "BANKAI_NHS_DIRECTORY"
                    ).start()
                }

                return
            }
        }

        if (isSmolVlmMode && _selectedImages.isNotEmpty()) {
            sendSmolVlmMessage()
            return
        }

        if (inputText.trim().isEmpty() && _selectedImages.isEmpty()) return
        if (
            !isModelReady ||
            isGenerating ||
            languagePreparationBusy ||
            languageTestBusy
        ) return

        // Add selected images to chat
        for (imageURI in _selectedImages) {
            _messages.add(Message(imageURI.toString(), true, MessageType.IMAGE, 0))
        }

        val settingsAtSend = currentSettingsFields
        val modelTypeAtSend = settingsAtSend.modelType

        val rawPrompt = inputText.trim().ifEmpty {
            if (_selectedImages.isNotEmpty()) {
                if (modelTypeAtSend == ModelType.LLAMA_3) {
                    "Please analyse the attached skin image using the " +
                        "experimental skin classifier and explain its results " +
                        "and limitations."
                } else {
                    "Please describe the attached image."
                }
            } else {
                ""
            }
        }
        val llamaLanguageAtSend =
            if (modelTypeAtSend == ModelType.LLAMA_3) {
                selectedLanguageCode
            } else {
                "en"
            }

        val needsLlamaTranslation =
            llamaLanguageAtSend != "en"

        val imagesForSkinAnalysis =
            if (modelTypeAtSend == ModelType.LLAMA_3) _selectedImages.toList()
            else emptyList()

        ETLogging.getInstance().log(
            "SKIN DISPATCH: modelType=$modelTypeAtSend, " +
                "selectedImages=${_selectedImages.size}, " +
                "queuedImages=${imagesForSkinAnalysis.size}"
        )
        val systemPromptNeededAtSend = shouldAddSystemPrompt
        val thinkModeAtSend = thinkMode
        val finalPrompt: String

        if (currentSettingsFields.modelType == ModelType.LLAVA_1_5 && _selectedImages.isNotEmpty()) {
            finalPrompt = PromptFormat.getLlavaMultimodalUserPrompt()
                .replace(PromptFormat.USER_PLACEHOLDER, rawPrompt)
        } else if (currentSettingsFields.modelType == ModelType.GEMMA_3 && _selectedImages.isNotEmpty()) {
            finalPrompt = PromptFormat.getGemmaMultimodalUserPrompt()
                .replace(PromptFormat.USER_PLACEHOLDER, rawPrompt)
        } else {
            finalPrompt = (if (shouldAddSystemPrompt) currentSettingsFields.getFormattedSystemPrompt() else "") +
                    currentSettingsFields.getFormattedUserPrompt(rawPrompt, thinkMode)
        }
        shouldAddSystemPrompt = false

        // Add user message
        _messages.add(Message(rawPrompt, true, MessageType.TEXT, promptID))
        inputText = ""

        // Create result message placeholder
        resultMessage = Message("", false, MessageType.TEXT, promptID)
        isInThinkingBlock = false
        _messages.add(resultMessage!!)

        // Clear selected images after adding to chat
        _selectedImages.clear()
        showMediaSelector = false
        promptID++

        // Initialize translation state before inference starts.
        llamaTranslationCancelRequested = false
        llamaTranslationLanguage =
            if (needsLlamaTranslation) {
                llamaLanguageAtSend
            } else {
                null
            }
        llamaEnglishOutput.setLength(0)

        // Update Compose state on the caller (UI) thread.
        isGenerating = true

        // Run heavy inference on the existing background executor.
        executor.execute {
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_MORE_FAVORABLE)
            ETLogging.getInstance().log("starting runnable generate()")
            ETLogging.getInstance().log(
                "SKIN WORKER: modelType=$modelTypeAtSend, " +
                    "queuedImages=${imagesForSkinAnalysis.size}"
            )
            val generateStartTime = System.currentTimeMillis()

            // Llama 3 is text-only. Analyse selected images locally and pass
            // the classifier's experimental scores as structured text.
            var modelUserPrompt = rawPrompt

            if (needsLlamaTranslation) {
                try {
                    modelUserPrompt =
                        translateLlamaQuestionBlocking(
                            rawPrompt,
                            llamaLanguageAtSend
                        )

                    Log.i(
                        "OFFLINE_TRANSLATION",
                        "LLAMA_INPUT_TRANSLATED " +
                            "language=$llamaLanguageAtSend"
                    )
                } catch (error: Exception) {
                    Log.e(
                        "OFFLINE_TRANSLATION",
                        "LLAMA_INPUT_TRANSLATION_FAILED",
                        error
                    )

                    mainThreadHandler.post {
                        val message =
                            if (llamaTranslationCancelRequested) {
                                "Generation stopped by user."
                            } else {
                                "Offline question translation failed. " +
                                    "Check the installed language pack. " +
                                    (error.localizedMessage ?: "")
                            }

                        replaceLlamaVisibleText(message)

                        shouldAddSystemPrompt =
                            systemPromptNeededAtSend

                        llamaTranslationLanguage = null
                        isGenerating = false
                    }

                    return@execute
                }

                if (llamaTranslationCancelRequested) {
                    mainThreadHandler.post {
                        replaceLlamaVisibleText(
                            "Generation stopped by user."
                        )
                        shouldAddSystemPrompt =
                            systemPromptNeededAtSend
                        llamaTranslationLanguage = null
                        isGenerating = false
                    }
                    return@execute
                }
            }

            var promptForGeneration =
                if (needsLlamaTranslation) {
                    (if (systemPromptNeededAtSend) {
                        settingsAtSend.getFormattedSystemPrompt()
                    } else {
                        ""
                    }) + settingsAtSend.getFormattedUserPrompt(
                        modelUserPrompt,
                        thinkModeAtSend
                    )
                } else {
                    finalPrompt
                }

            if (imagesForSkinAnalysis.isNotEmpty()) {
                ETLogging.getInstance().log(
                    "SKIN CLASSIFIER START: ${imagesForSkinAnalysis.size} image(s)"
                )
                val analysisText = try {
                    val result = skinClassifier.classifyImages(imagesForSkinAnalysis)
                    ETLogging.getInstance().log(
                        "SKIN_RESULT_DIAG: " +
                            if (result.contains("Classification unavailable:")) {
                                "CLASSIFICATION_FAILED"
                            } else if (
                                result.contains("Relative model scores") &&
                                listOf("ACK", "BCC", "MEL", "NEV", "SCC", "SEK")
                                    .all { result.contains("- $it (") }
                            ) {
                                "SIX_CLASS_SCORES_PRESENT"
                            } else {
                                "UNEXPECTED_CLASSIFIER_OUTPUT"
                            }
                    )
                    result
                } catch (e: Exception) {
                    Log.e("SkinClassifier", "Local skin inference failed", e)
                    ETLogging.getInstance().log(
                        "SKIN CLASSIFIER ERROR: ${Log.getStackTraceString(e)}"
                    )
                    "EXPERIMENTAL SKIN CLASSIFIER STATUS: UNAVAILABLE.\n" +
                        "The selected image was not successfully analysed. " +
                        "Do not infer its appearance or provide an image-based diagnosis. " +
                        "Explain that local analysis failed and recommend professional " +
                        "assessment for concerning skin changes."
                }

                val enrichedUserPrompt = buildString {
                    append(modelUserPrompt)
                    append("\n\n")
                    append(analysisText)
                    append(
                        """

                        Additional response safety requirements:
                        - These are experimental research-model scores, not calibrated disease probabilities.
                        - Do not diagnose, estimate a person's likelihood of cancer, rule out a condition, recommend treatment, or provide false reassurance.
                        - In held-out testing, melanoma was correctly classified in 2 of 6 lesions (33.3% recall), and squamous cell carcinoma in 2 of 22 lesions (9.1% recall). Low scores must never be used to rule out either condition.
                        - Explain uncertainty in plain language and encourage assessment by a qualified healthcare professional for new, changing, bleeding, or concerning lesions.
                        """.trimIndent()
                    )
                }

                promptForGeneration =
                    (if (systemPromptNeededAtSend) {
                        settingsAtSend.getFormattedSystemPrompt()
                    } else {
                        ""
                    }) + settingsAtSend.getFormattedUserPrompt(
                        enrichedUserPrompt,
                        thinkModeAtSend
                    )

                ETLogging.getInstance().log(
                    "Added local six-class skin analysis context to Llama prompt."
                )
            }

            if (ModelUtils.getModelCategory(
                    currentSettingsFields.modelType,
                    currentSettingsFields.backendType
                ) == ModelUtils.VISION_MODEL
            ) {
                if (currentSettingsFields.modelType == ModelType.VOXTRAL && audioFileToPrefill != null) {
                    prefillVoxtralAudio(audioFileToPrefill!!, promptForGeneration)
                    audioFileToPrefill = null
                    ETLogging.getInstance().log("Running vision model inference.. prompt=(empty after audio prefill)")
                    module?.generate("", appSettings.maxSeqLen, this, false)
                } else {
                    ETLogging.getInstance().log("Running vision model inference.. prompt=$promptForGeneration")
                    module?.generate(promptForGeneration, appSettings.maxSeqLen, this, false)
                }
            } else if (currentSettingsFields.modelType == ModelType.LLAMA_GUARD_3) {
                val llamaGuardPromptForClassification =
                    PromptFormat.getFormattedLlamaGuardPrompt(rawPrompt)
                ETLogging.getInstance().log("Running inference.. prompt=$llamaGuardPromptForClassification")
                module?.generate(
                    llamaGuardPromptForClassification,
                    llamaGuardPromptForClassification.length + 64,
                    this,
                    false
                )
            } else {
                val diagnosticStartMs = android.os.SystemClock.elapsedRealtime()
                diagnosticGenerationStartMs = diagnosticStartMs
                diagnosticCallbackCount.set(0)

                ETLogging.getInstance().log(
                    "LLM_DIAG: native generate starting; " +
                        "promptChars=${promptForGeneration.length}, " +
                        "maxSeqLen=${appSettings.maxSeqLen}, " +
                        "modelType=${currentSettingsFields.modelType}"
                )

                ETLogging.getInstance().log(
                    "LLM_CONTEXT_RESET: Resetting context before independent generation"
                )
                module?.resetContext()

                val generationReturnCode =
                    module?.generate(promptForGeneration, appSettings.maxSeqLen, this, false) ?: -1

                val diagnosticElapsedMs =
                    android.os.SystemClock.elapsedRealtime() - diagnosticStartMs

                ETLogging.getInstance().log(
                    "LLM_DIAG: native generate returned; " +
                        "code=$generationReturnCode, elapsedMs=$diagnosticElapsedMs, " +
                        "callbacks=${diagnosticCallbackCount.get()}"
                )
            }

            val generateDuration = System.currentTimeMillis() - generateStartTime

            // Execute after queued token and statistics callbacks.
            mainThreadHandler.post {
                resultMessage?.let { msg ->
                    msg.totalGenerationTime = generateDuration
                    val index = _messages.indexOfLast { it === msg }
                    if (index >= 0) {
                        val updated = msg.copy()
                        _messages[index] = updated
                        resultMessage = updated
                    }
                }

                if (!needsLlamaTranslation) {
                    isGenerating = false
                    ETLogging.getInstance().log(
                        "Inference completed"
                    )
                } else {
                    val englishAnswer =
                        llamaEnglishOutput.toString().trim()

                    val safetyNotice =
                        if (imagesForSkinAnalysis.isEmpty()) {
                            ""
                        } else if (llamaLanguageAtSend == "hi") {
                            """

                            ⚠️ सुरक्षा सूचना: ये प्रयोगात्मक शोध मॉडल के स्कोर हैं, चिकित्सकीय निदान नहीं। परीक्षण में मेलानोमा की पहचान 2/6 और स्क्वैमस सेल कार्सिनोमा की पहचान 2/22 थी। कम स्कोर किसी बीमारी को खारिज नहीं करते। नए, बदलते, खून आने वाले या चिंताजनक त्वचा के निशान की जाँच योग्य चिकित्सक से कराएँ।
                            """.trimIndent()
                        } else {
                            """

                            Experimental skin-classifier scores are not a medical diagnosis or calibrated cancer probabilities. Low scores cannot rule out disease. Seek professional assessment for concerning skin changes.
                            """.trimIndent()
                        }

                    fun finishLocalized(text: String) {
                        replaceLlamaVisibleText(text)
                        llamaTranslationLanguage = null
                        isGenerating = false
                        ETLogging.getInstance().log(
                            "Inference and localization completed"
                        )
                    }

                    if (llamaTranslationCancelRequested) {
                        finishLocalized(
                            "Generation stopped by user."
                        )
                    } else if (englishAnswer.isBlank()) {
                        finishLocalized(
                            "Llama 3 returned an empty response."
                        )
                    } else {
                        val responseId = resultMessage?.id

                        // Prevent an indefinitely stuck Stop button
                        // if a translation callback never arrives.
                        mainThreadHandler.postDelayed({
                            if (
                                isGenerating &&
                                llamaTranslationLanguage ==
                                    llamaLanguageAtSend &&
                                resultMessage?.id == responseId
                            ) {
                                Log.e(
                                    "OFFLINE_TRANSLATION",
                                    "LLAMA_OUTPUT_TRANSLATION_TIMEOUT"
                                )

                                finishLocalized(
                                    if (llamaTranslationCancelRequested) {
                                        "Generation stopped by user."
                                    } else {
                                        "Offline answer translation timed out. " +
                                            "Original English answer:" +
                                            "\n\n" + englishAnswer +
                                            "\n\n" + safetyNotice
                                    }
                                )
                            }
                        }, 30_000L)

                        com.example.executorchllamademo
                            .OfflineTranslationManager
                            .translatePrepared(
                                englishAnswer,
                                "en",
                                llamaLanguageAtSend
                            ) { translationResult ->

                                if (
                                    !isGenerating ||
                                    llamaTranslationLanguage !=
                                        llamaLanguageAtSend ||
                                    resultMessage?.id != responseId
                                ) {
                                    return@translatePrepared
                                }

                                if (llamaTranslationCancelRequested) {
                                    finishLocalized(
                                        "Generation stopped by user."
                                    )
                                } else {
                                    val translatedAnswer =
                                        translationResult.getOrNull()
                                            ?.takeIf { it.isNotBlank() }

                                    if (translatedAnswer != null) {
                                        Log.i(
                                            "OFFLINE_TRANSLATION",
                                            "LLAMA_OUTPUT_TRANSLATED " +
                                                "language=$llamaLanguageAtSend"
                                        )

                                        finishLocalized(
                                            translatedAnswer +
                                                "\n\n" + safetyNotice
                                        )
                                    } else {
                                        Log.e(
                                            "OFFLINE_TRANSLATION",
                                            "LLAMA_OUTPUT_TRANSLATION_FAILED",
                                            translationResult.exceptionOrNull()
                                        )

                                        finishLocalized(
                                            "Offline answer translation failed. " +
                                                "Original English answer:" +
                                                "\n\n" + englishAnswer +
                                                "\n\n" + safetyNotice
                                        )
                                    }
                                }
                            }
                    }
                }
            }
        }
    }

    fun stopGeneration() {
        Log.i("ChatViewModel", "stopGeneration called")

        if (smolVlmRequestActive) {
            smolVlmCancelRequested = true
            Log.i("ChatViewModel", "SMOLVLM_CANCEL: requesting native stop")
            com.example.executorchllamademo.SmolVlmBridge()
                .nativeCancel()
        } else {
            if (llamaTranslationLanguage != null) {
                llamaTranslationCancelRequested = true
            }
            module?.stop()
        }
    }

    private fun prefillVoxtralAudio(audioFeaturePath: String, textPrompt: String) {
        try {
            val byteData = Files.readAllBytes(Paths.get(audioFeaturePath))
            val buffer = ByteBuffer.wrap(byteData).order(ByteOrder.LITTLE_ENDIAN)
            val floatCount = byteData.size / java.lang.Float.BYTES
            val floats = FloatArray(floatCount)

            for (i in 0 until floatCount) {
                floats[i] = buffer.float
            }
            val bins = 128
            val frames = 3000
            val batchSize = floatCount / (bins * frames)
            val preAudioPrompt = "<s>[INST][BEGIN_AUDIO]"
            val postAudioPrompt = "$textPrompt[/INST]"
            ETLogging.getInstance().log("Voxtral prefill pre-audio prompt: $preAudioPrompt")
            module?.prefillPrompt(preAudioPrompt)
            module?.prefillAudio(floats, batchSize, bins, frames)
            ETLogging.getInstance().log("Voxtral prefill post-audio prompt: $postAudioPrompt")
            module?.prefillPrompt(postAudioPrompt)
        } catch (e: IOException) {
            Log.e("AudioPrefill", "Audio file error")
        }
    }

    fun dismissModelLoadErrorDialog() {
        showModelLoadErrorDialog = false
    }

    fun addSystemMessage(text: String) {
        if (!isDuplicateSystemMessage(text)) {
            _messages.add(Message(text, false, MessageType.SYSTEM, 0))
        }
    }

    private fun isDuplicateSystemMessage(text: String): Boolean {
        if (_messages.isEmpty()) return false
        val lastMessage = _messages.last()
        return lastMessage.messageType == MessageType.SYSTEM && text == lastMessage.text
    }

    // LlmCallback implementation
    override fun onResult(result: String) {
        if (
            android.os.Looper.myLooper() !=
            android.os.Looper.getMainLooper()
        ) {
            mainThreadHandler.post {
                onResult(result)
            }
            return
        }

        val callbackNumber = diagnosticCallbackCount.incrementAndGet()
        if (callbackNumber <= 5 || callbackNumber % 50 == 0) {
            val startedAt = diagnosticGenerationStartMs
            val elapsedMs = if (startedAt > 0L) {
                android.os.SystemClock.elapsedRealtime() - startedAt
            } else {
                -1L
            }
            Log.i(
                "LLM_DIAG",
                "onResult callback=$callbackNumber, elapsedMs=$elapsedMs, chunkChars=${result.length}"
            )
        }

        var processedResult = result

        if (processedResult == PromptFormat.getStopToken(currentSettingsFields.modelType)) {
            module?.stop()
            return
        }

        // Thinking mode state machine: intercept <think> / </think> tags
        if (processedResult == "<think>") {
            isInThinkingBlock = true
            return
        }
        if (processedResult == "</think>") {
            isInThinkingBlock = false
            return
        }

        processedResult = PromptFormat.replaceSpecialToken(currentSettingsFields.modelType, processedResult)

        if (currentSettingsFields.modelType == ModelType.LLAMA_3 &&
            processedResult == "<|start_header_id|>"
        ) {
            sawStartHeaderId = true
        }
        if (currentSettingsFields.modelType == ModelType.LLAMA_3 &&
            processedResult == "<|end_header_id|>"
        ) {
            sawStartHeaderId = false
            return
        }
        if (sawStartHeaderId) {
            return
        }

        if (isInThinkingBlock) {
            // Skip leading newlines in thinking content
            val keepThinking = !(processedResult == "\n" || processedResult == "\n\n") ||
                    resultMessage?.thinkingContent?.isNotEmpty() == true
            if (keepThinking) {
                resultMessage?.appendThinkingText(processedResult)
            }
        } else {
            val keepResult = !(processedResult == "\n" || processedResult == "\n\n") ||
                    resultMessage?.text?.isNotEmpty() == true
            if (keepResult) {
                if (
                    llamaTranslationLanguage != null &&
                    currentSettingsFields.modelType ==
                        ModelType.LLAMA_3
                ) {
                    llamaEnglishOutput.append(processedResult)
                } else {
                    resultMessage?.appendText(processedResult)
                }
            }
        }

        // Create a new Message reference to trigger recomposition under Compose strong
        // skipping mode, which compares unstable parameters by reference equality (===).
        val index = _messages.indexOfLast { it === resultMessage }
        if (index >= 0) {
            val updated = resultMessage!!.copy()
            _messages[index] = updated
            resultMessage = updated
        }
    }

    override fun onStats(stats: String) {
        if (
            android.os.Looper.myLooper() !=
            android.os.Looper.getMainLooper()
        ) {
            mainThreadHandler.post {
                onStats(stats)
            }
            return
        }

        val startedAt = diagnosticGenerationStartMs
        val elapsedMs = if (startedAt > 0L) {
            android.os.SystemClock.elapsedRealtime() - startedAt
        } else {
            -1L
        }
        Log.i("LLM_DIAG", "onStats received; elapsedMs=$elapsedMs, statsChars=${stats.length}")

        resultMessage?.let { msg ->
            var tps = 0f
            try {
                val jsonObject = JSONObject(stats)
                val numGeneratedTokens = jsonObject.getInt("generated_tokens")
                val inferenceEndMs = jsonObject.getInt("inference_end_ms")
                val promptEvalEndMs = jsonObject.getInt("prompt_eval_end_ms")
                tps = numGeneratedTokens.toFloat() / (inferenceEndMs - promptEvalEndMs) * 1000
            } catch (e: JSONException) {
                Log.e("LLM", "Error parsing JSON: ${e.message}")
            }
            msg.tokensPerSecond = tps
            // Create a new reference to trigger recomposition under strong skipping mode
            val index = _messages.indexOfLast { it === msg }
            if (index >= 0) {
                val updated = msg.copy()
                _messages[index] = updated
                resultMessage = updated
            }
        }
    }

    companion object {
        private const val MAX_NUM_OF_IMAGES = 5
    }
}
