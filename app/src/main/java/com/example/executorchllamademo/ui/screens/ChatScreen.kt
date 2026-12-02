/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

package com.example.executorchllamademo.ui.screens

import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.LazyRow
import android.Manifest
import android.content.pm.PackageManager
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import com.example.executorchllamademo.AudioRecorder
import com.example.executorchllamademo.VoskTranscriber
import com.example.executorchllamademo.OfflineTtsController
import com.example.executorchllamademo.MessageType

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.ArrowBack
import androidx.compose.material.icons.filled.Article
import androidx.compose.material.icons.filled.Language
import androidx.compose.material.icons.filled.KeyboardArrowDown
import androidx.compose.material.icons.filled.SwapHoriz
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.executorchllamademo.ui.components.ChatInput
import com.example.executorchllamademo.ui.components.MessageItem
import com.example.executorchllamademo.ui.theme.LocalAppColors
import com.example.executorchllamademo.ui.viewmodel.ChatViewModel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import android.net.Uri
import androidx.documentfile.provider.DocumentFile
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    viewModel: ChatViewModel,
    onBackClick: () -> Unit,
    onLogsClick: () -> Unit,
    onGalleryClick: () -> Unit,
    onCameraClick: () -> Unit,
    audioFiles: List<String>,
    onAudioFileSelected: (String) -> Unit
) {
    var showAudioDialog by remember { mutableStateOf(false) }
    var showModelSwitcherDialog by remember { mutableStateOf(false) }
    var showLanguageMenu by remember { mutableStateOf(false) }
    val listState = rememberLazyListState()
    val appColors = LocalAppColors.current
    val focusManager = LocalFocusManager.current
    val coroutineScope = rememberCoroutineScope()

    // Microphone recording state
    val context = LocalContext.current
    val audioRecorder = remember { AudioRecorder(context) }
    val offlineTts = remember(context) { OfflineTtsController(context) }
    DisposableEffect(offlineTts) {
        onDispose { offlineTts.shutdown() }
    }
    var isRecording by remember { mutableStateOf(false) }
    var savedRecordingPath by remember { mutableStateOf<String?>(null) }
    var isImportingVoskModel by remember { mutableStateOf(false) }

    val voskModelFolderLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocumentTree()
    ) { treeUri: Uri? ->
        if (treeUri != null) {
            coroutineScope.launch {
                isImportingVoskModel = true
                try {
                    context.contentResolver.takePersistableUriPermission(
                        treeUri,
                        android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION
                    )

                    val sourceFolder = DocumentFile.fromTreeUri(context, treeUri)
                    val targetFolder = File(
                        context.filesDir,
                        "vosk-model-small-en-us-0.15"
                    )

                    withContext(Dispatchers.IO) {
                        fun copyFolder(source: DocumentFile, target: File) {
                            target.mkdirs()
                            for (item in source.listFiles()) {
                                val destination = File(target, item.name ?: continue)
                                if (item.isDirectory) {
                                    copyFolder(item, destination)
                                } else {
                                    context.contentResolver.openInputStream(item.uri)?.use { input ->
                                        destination.outputStream().use { output ->
                                            input.copyTo(output)
                                        }
                                    } ?: error("Could not read ${item.name}")
                                }
                            }
                        }

                        copyFolder(
                            sourceFolder ?: error("Could not open selected folder"),
                            targetFolder
                        )
                    }

                    Toast.makeText(
                        context,
                        "Vosk model imported successfully",
                        Toast.LENGTH_LONG
                    ).show()
                } catch (error: Exception) {
                    Toast.makeText(
                        context,
                        "Model import failed: ${error.message}",
                        Toast.LENGTH_LONG
                    ).show()
                } finally {
                    isImportingVoskModel = false
                }
            }
        }
    }
    val microphonePermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            try {
                savedRecordingPath = null
                audioRecorder.start()
                isRecording = true
                Toast.makeText(context, "Recording started", Toast.LENGTH_SHORT).show()
            } catch (error: Exception) {
                Toast.makeText(
                    context,
                    "Could not start recording: ${error.message}",
                    Toast.LENGTH_LONG
                ).show()
            }
        } else {
            Toast.makeText(
                context,
                "Microphone permission is required to record audio",
                Toast.LENGTH_LONG
            ).show()
        }
    }

    // Detect whether the user is near the bottom of the list
    val isNearBottom by remember {
        derivedStateOf {
            val layoutInfo = listState.layoutInfo
            val lastVisible = layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: 0
            lastVisible >= layoutInfo.totalItemsCount - 2
        }
    }

    // Scroll to bottom when a new message is added (user sent or new response placeholder)
    LaunchedEffect(viewModel.messages.size) {
        if (viewModel.messages.isNotEmpty()) {
            listState.animateScrollToItem(viewModel.messages.size - 1)
        }
    }

    // During generation: poll and scroll only if user is near bottom (throttled)
    LaunchedEffect(viewModel.isGenerating) {
        if (viewModel.isGenerating) {
            while (viewModel.isGenerating) {
                delay(300)
                if (isNearBottom && viewModel.messages.isNotEmpty()) {
                    listState.scrollToItem(viewModel.messages.size - 1)
                }
            }
            // Final animated scroll when generation completes
            if (isNearBottom && viewModel.messages.isNotEmpty()) {
                listState.animateScrollToItem(viewModel.messages.size - 1)
            }
        }
    }

    // Periodically update memory usage
    LaunchedEffect(Unit) {
        while (true) {
            viewModel.updateMemoryUsage()
            delay(1000)
        }
    }

    // Check settings on resume (including when navigating back from Settings)
    val lifecycleOwner = LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                viewModel.checkAndLoadSettings()
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    // Save messages when composable leaves composition
    DisposableEffect(Unit) {
        onDispose {
            viewModel.saveMessages()
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Text(
                        text = "BANKAI",
                        fontSize = 16.sp,
                        fontWeight = FontWeight.Bold
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onBackClick) {
                        Icon(
                            imageVector = Icons.Filled.ArrowBack,
                            contentDescription = "Back",
                            tint = appColors.textOnNavBar
                        )
                    }
                },
                actions = {
                    // Multilingual language selector
                    Box {
                        IconButton(
                            onClick = { showLanguageMenu = true },
                            enabled = !viewModel.isGenerating
                        ) {
                            Icon(
                                imageVector = Icons.Filled.Language,
                                contentDescription = "Choose language",
                                tint = appColors.textOnNavBar
                            )
                        }

                        DropdownMenu(
                            expanded = showLanguageMenu,
                            onDismissRequest = {
                                showLanguageMenu = false
                            }
                        ) {
                            val languages = listOf(
                                "en" to "English",
                                "hi" to "Hindi - हिन्दी",
                                "ur" to "Urdu - اردو",
                                "te" to "Telugu - తెలుగు",
                                "ar" to "Arabic - العربية",
                                "es" to "Spanish - Español"
                            )

                            languages.forEach { (code, name) ->
                                DropdownMenuItem(
                                    text = {
                                        Text(
                                            if (
                                                viewModel.selectedLanguageCode
                                                == code
                                            ) {
                                                "✓ $name"
                                            } else {
                                                name
                                            }
                                        )
                                    },
                                    onClick = {
                                        viewModel.setAssistantLanguage(code)
                                        showLanguageMenu = false
                                    }
                                )
                            }

                            DropdownMenuItem(
                                text = {
                                    Text(
                                        if (viewModel.languageTestBusy) {
                                            "Testing offline translation..."
                                        } else {
                                            "Test offline translation (both directions)"
                                        }
                                    )
                                },
                                enabled =
                                    viewModel.selectedLanguageCode != "en" &&
                                    !viewModel.languageTestBusy &&
                                    !viewModel.languagePreparationBusy &&
                                    !viewModel.isGenerating,
                                onClick = {
                                    showLanguageMenu = false
                                    viewModel.testSelectedLanguageOffline()
                                }
                            )

                            Text(
                                text = viewModel.languageTestStatus,
                                fontSize = 12.sp
                            )

                            DropdownMenuItem(
                                text = {
                                    Text("Check installed language packs")
                                },
                                enabled = !viewModel.isGenerating,
                                onClick = {
                                    showLanguageMenu = false
                                    viewModel.inspectInstalledLanguagePacks()
                                }
                            )

                            Text(
                                text = viewModel.languageInventoryStatus,
                                fontSize = 12.sp
                            )

                            DropdownMenuItem(
                                text = {
                                    Text(
                                        if (viewModel.languagePreparationBusy) {
                                            "Preparing offline language..."
                                        } else {
                                            "Prepare pack (may use metered data)"
                                        }
                                    )
                                },
                                enabled =
                                    viewModel.selectedLanguageCode != "en" &&
                                    !viewModel.languagePreparationBusy &&
                                    !viewModel.isGenerating,
                                onClick = {
                                    showLanguageMenu = false
                                    viewModel.prepareSelectedLanguage()
                                }
                            )

                            Text(
                                text = viewModel.languagePreparationStatus,
                                fontSize = 12.sp
                            )
                        }
                    }

                    // Explicit on-device vision mode selector
                    TextButton(
                        onClick = { viewModel.toggleSmolVlmMode() },
                        enabled = !viewModel.isGenerating
                    ) {
                        Text(
                            text = if (viewModel.isSmolVlmMode) {
                                "VLM ON"
                            } else {
                                "VLM OFF"
                            },
                            color = appColors.textOnNavBar,
                            fontSize = 12.sp
                        )
                    }

                    Text(
                        text = viewModel.ramUsage,
                        color = appColors.textOnNavBar,
                        fontSize = 14.sp
                    )
                    // Model switcher button - only visible in LoRA mode
                    if (viewModel.isLoraMode) {
                        IconButton(onClick = { showModelSwitcherDialog = true }) {
                            Icon(
                                imageVector = Icons.Filled.SwapHoriz,
                                contentDescription = "Switch Model",
                                tint = appColors.textOnNavBar
                            )
                        }
                    }
                    IconButton(onClick = onLogsClick) {
                        Icon(
                            imageVector = Icons.Filled.Article,
                            contentDescription = "Logs",
                            tint = appColors.textOnNavBar
                        )
                    }
                },
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = appColors.navBar,
                    titleContentColor = appColors.textOnNavBar
                )
            )
        },
        containerColor = appColors.chatBackground
    ) { paddingValues ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(paddingValues)
                .imePadding()
                .pointerInput(Unit) {
                    detectTapGestures(onTap = { focusManager.clearFocus() })
                }
        ) {
            // Messages list with scroll-to-bottom FAB overlay
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            ) {
                LazyColumn(
                    state = listState,
                    modifier = Modifier
                        .fillMaxSize()
                        .background(appColors.chatBackground)
                        .padding(horizontal = 8.dp)
                ) {
                    items(
                        items = viewModel.messages,
                        key = { message -> message.id }
                    ) { message ->
                        MessageItem(message = message)
                        if (
                            message.messageType == MessageType.TEXT &&
                            !message.isSent &&
                            message.text.isNotBlank() &&
                            viewModel.selectedLanguageCode == "en"
                        ) {
                            val isSpeakingThis = offlineTts.speakingMessageId == message.id.toString()
                            TextButton(
                                onClick = {
                                    if (isSpeakingThis) {
                                        offlineTts.stop()
                                    } else if (!offlineTts.speak(message.id.toString(), message.text)) {
                                        Toast.makeText(
                                            context,
                                            offlineTts.statusMessage,
                                            Toast.LENGTH_LONG
                                        ).show()
                                    }
                                },
                                enabled = !viewModel.isGenerating || isSpeakingThis
                            ) {
                                Text(if (isSpeakingThis) "Stop speaking" else "Speak")
                            }
                        }
                    }
                }

                // Scroll-to-bottom FAB: shown when user scrolls up
                if (!isNearBottom && viewModel.messages.isNotEmpty()) {
                    SmallFloatingActionButton(
                        onClick = {
                            coroutineScope.launch {
                                listState.animateScrollToItem(viewModel.messages.size - 1)
                            }
                        },
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(12.dp)
                            .size(36.dp),
                        containerColor = appColors.navBar
                    ) {
                        Icon(
                            imageVector = Icons.Filled.KeyboardArrowDown,
                            contentDescription = "Scroll to bottom",
                            tint = appColors.textOnNavBar,
                            modifier = Modifier.size(20.dp)
                        )
                    }
                }
            }
        if (!File(context.filesDir, "vosk-model-small-en-us-0.15/am/final.mdl").exists()) {
            TextButton(
                onClick = {
                    voskModelFolderLauncher.launch(null)
                },
                enabled = !isImportingVoskModel
            ) {
                Text(
                    if (isImportingVoskModel) {
                        "Importing speech model..."
                    } else {
                        "Import offline speech model"
                    }
                )
            }
        }

            // Medical facility map action.
            // Displayed only after an area has been provided.
            if (viewModel.pendingFacilityRequest?.area != null) {
                TextButton(
                    onClick = {
                        viewModel.openFacilitySearchInMaps()
                    },
                    enabled = !viewModel.isGenerating
                ) {
                    Text(
                        "Open care map",
                        fontSize = 14.sp
                    )
                }
            }

            // Chat input
            // Maps for individually selected NHS records.
            if (viewModel.nhsSiteSelections.isNotEmpty()) {
                LazyRow(
                    modifier = Modifier.fillMaxWidth()
                ) {
                    itemsIndexed(
                        viewModel.nhsSiteSelections,
                        key = { _, site -> site.odsCode }
                    ) { index, site ->
                        TextButton(
                            onClick = {
                                viewModel.openNhsSiteInMaps(index)
                            }
                        ) {
                            Text(
                                "${index + 1}. Map: ${site.name}"
                            )
                        }
                    }
                }
            }

            ChatInput(
                inputText = viewModel.inputText,
                onInputTextChange = { viewModel.inputText = it },
                isModelReady = viewModel.isModelReady ||
                    viewModel.selectedImages.isNotEmpty() ||
                    viewModel.acceptsFacilityQuery(viewModel.inputText),
                isGenerating = viewModel.isGenerating,
                onSendClick = { viewModel.sendMessage() },
                onStopClick = { viewModel.stopGeneration() },
                showMediaButtons = true,
                showMediaSelector = viewModel.showMediaSelector,
                onAddMediaClick = { viewModel.toggleMediaSelector() },
                onGalleryClick = onGalleryClick,
                onCameraClick = onCameraClick,
                onAudioClick = { showAudioDialog = true },
                onMicrophoneClick = {
    if (isRecording) {
        try {
            val savedFile = audioRecorder.stop()
            isRecording = false

            if (savedFile != null) {
                savedRecordingPath = savedFile.absolutePath

                Toast.makeText(
                    context,
                    "Recording saved: ${savedFile.name}",
                    Toast.LENGTH_LONG
                ).show()

                coroutineScope.launch {
                    try {
                        Toast.makeText(
                            context,
                            "Transcribing audio offline...",
                            Toast.LENGTH_SHORT
                        ).show()

                        val transcript = withContext(Dispatchers.IO) {
                            VoskTranscriber(context).transcribe(savedFile)
                        }

                        if (transcript.isNotBlank()) {
                            viewModel.inputText = transcript
                            Toast.makeText(
                                context,
                                "Transcription complete. Review before sending.",
                                Toast.LENGTH_LONG
                            ).show()
                        } else {
                            Toast.makeText(
                                context,
                                "No speech detected. Please try again.",
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    } catch (error: Exception) {
                        Toast.makeText(
                            context,
                            "Transcription failed: ${error.message}",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            } else {
                Toast.makeText(
                    context,
                    "No audio was recorded",
                    Toast.LENGTH_SHORT
                ).show()
            }
        } catch (error: Exception) {
            isRecording = false
            Toast.makeText(
                context,
                "Could not stop recording: ${error.message}",
                Toast.LENGTH_LONG
            ).show()
        }
    } else if (
        ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
    ) {
        try {
            savedRecordingPath = null
            audioRecorder.start()
            isRecording = true
            Toast.makeText(
                context,
                "Recording started",
                Toast.LENGTH_SHORT
            ).show()
        } catch (error: Exception) {
            Toast.makeText(
                context,
                "Could not start recording: ${error.message}",
                Toast.LENGTH_LONG
            ).show()
        }
    } else {
        microphonePermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
    }
},
                selectedImages = viewModel.selectedImages,
                onRemoveImage = { viewModel.removeImage(it) },
                onAddMoreImages = onGalleryClick,
                supportsImageInput = true,
                supportsAudioInput = viewModel.supportsAudioInput
            )
        }
    }

    // Model load error dialog
    if (viewModel.showModelLoadErrorDialog) {
        AlertDialog(
            onDismissRequest = { viewModel.dismissModelLoadErrorDialog() },
            title = { Text("Model Load failure") },
            text = { Text(viewModel.modelLoadError) },
            confirmButton = {
                TextButton(onClick = { viewModel.dismissModelLoadErrorDialog() }) {
                    Text(stringResource(android.R.string.ok))
                }
            }
        )
    }

    // Audio file selection dialog
    if (showAudioDialog) {
        AlertDialog(
            onDismissRequest = { showAudioDialog = false },
            title = { Text("Select audio feature path") },
            text = {
                Column {
                    audioFiles.forEach { audioFile ->
                        Text(
                            text = audioFile,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable {
                                    onAudioFileSelected(audioFile)
                                    showAudioDialog = false
                                }
                                .padding(vertical = 12.dp)
                        )
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(onClick = { showAudioDialog = false }) {
                    Text("Cancel")
                }
            }
        )
    }

    // Model switcher dialog (LoRA mode)
    if (showModelSwitcherDialog && viewModel.isLoraMode) {
        AlertDialog(
            onDismissRequest = { showModelSwitcherDialog = false },
            title = { Text("Switch Model") },
            text = {
                Column {
                    if (viewModel.availableModels.isEmpty()) {
                        Text("No models configured. Add models in Settings.")
                    } else {
                        viewModel.availableModels.forEach { model ->
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable {
                                        viewModel.switchToModel(model.id)
                                        showModelSwitcherDialog = false
                                    }
                                    .padding(vertical = 8.dp),
                                verticalAlignment = androidx.compose.ui.Alignment.CenterVertically
                            ) {
                                RadioButton(
                                    selected = model.id == viewModel.activeModelId,
                                    onClick = {
                                        viewModel.switchToModel(model.id)
                                        showModelSwitcherDialog = false
                                    }
                                )
                                Column(modifier = Modifier.padding(start = 8.dp)) {
                                    Text(
                                        text = model.displayName.ifEmpty { "Unknown" },
                                        fontWeight = FontWeight.Bold
                                    )
                                    Text(
                                        text = "${model.modelType}",
                                        fontSize = 12.sp,
                                        color = appColors.settingsSecondaryText
                                    )
                                }
                            }
                        }
                    }
                }
            },
            confirmButton = {},
            dismissButton = {
                TextButton(onClick = { showModelSwitcherDialog = false }) {
                    Text("Cancel")
                }
            }
        )
    }
}
