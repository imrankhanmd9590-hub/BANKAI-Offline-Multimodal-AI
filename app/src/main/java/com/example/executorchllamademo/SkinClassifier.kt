package com.example.executorchllamademo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Local PAD-UFES-20 six-class research classifier.
 *
 * Input: RGB [1, 3, 224, 224], ImageNet normalised.
 * Output order: ACK, BCC, MEL, NEV, SCC, SEK.
 *
 * This is a research prototype, not a clinical diagnostic device.
 */
class SkinClassifier(context: Context) {

    private val appContext = context.applicationContext

    @Volatile
    private var module: Module? = null

    private val moduleLock = Any()

    private val classDescriptions = linkedMapOf(
        "ACK" to "Actinic keratosis",
        "BCC" to "Basal cell carcinoma",
        "MEL" to "Melanoma",
        "NEV" to "Nevus",
        "SCC" to "Squamous cell carcinoma",
        "SEK" to "Seborrheic keratosis"
    )

    fun classifyImages(uris: List<Uri>): String = synchronized(moduleLock) {
        classifyImagesLocked(uris)
    }

    private fun classifyImagesLocked(uris: List<Uri>): String {
        require(uris.isNotEmpty()) { "No images were supplied." }

        val output = StringBuilder()
        output.appendLine("EXPERIMENTAL LOCAL SKIN-IMAGE CLASSIFIER")
        output.appendLine(
            "This is a research model output, not a medical diagnosis."
        )

        uris.forEachIndexed { index, uri ->
            output.appendLine()
            output.appendLine("Image ${index + 1}:")

            try {
                val scores = classifyOne(uri)

                output.appendLine(
                    "Relative model scores (softmax-normalised; " +
                        "not calibrated clinical probabilities):"
                )

                scores.forEach { (code, score) ->
                    val description = classDescriptions[code] ?: code
                    val percentage = String.format(
                        Locale.US,
                        "%.2f%%",
                        score * 100.0
                    )
                    output.appendLine(
                        "- $code ($description): $percentage"
                    )
                }
            } catch (exception: Exception) {
                output.appendLine(
                    "Classification unavailable: " +
                        (exception.message ?: exception.javaClass.simpleName)
                )
            }
        }

        output.appendLine()
        output.appendLine(
            "Safety note: These scores must not be interpreted as " +
                "the probability that a person has a condition. A low " +
                "score does not rule out skin cancer. Do not diagnose, " +
                "recommend treatment, or reassure the user based on " +
                "these results. Encourage assessment by a qualified " +
                "healthcare professional for a new, changing, bleeding, " +
                "or otherwise concerning skin lesion."
        )

        return output.toString()
    }

    fun releaseModule() {
        synchronized(moduleLock) {
            val loadedModule = module ?: return
            module = null
            loadedModule.destroy()
        }
    }

    fun preloadModule() {
        synchronized(moduleLock) {
            getModule()
        }
    }

    fun diagnosticLoadOnly(): String {
        synchronized(moduleLock) {
            getModule()
            releaseModule()
        }

        return "EXPERIMENTAL LOCAL SKIN-IMAGE CLASSIFIER\\n" +
            "DIAGNOSTIC TEST: classifier model loaded and released.\\n" +
            "No image inference was performed.\\n" +
            "No classification scores or diagnosis are available."
    }

    private fun classifyOne(uri: Uri): List<Pair<String, Double>> {
        val input = createInputTensor(uri)

        val outputs = getModule().forward(EValue.from(input))
        require(outputs.isNotEmpty() && outputs[0].isTensor) {
            "The classifier returned no tensor output."
        }

        val logits = outputs[0].toTensor().getDataAsFloatArray()
        require(logits.size == classDescriptions.size) {
            "Expected six classifier outputs, received ${logits.size}."
        }
        require(logits.all { it.isFinite() }) {
            "The classifier returned non-finite values."
        }

        val maximum = logits.maxOrNull()!!.toDouble()
        val exponentials = logits.map {
            exp(it.toDouble() - maximum)
        }
        val total = exponentials.sum()

        require(total.isFinite() && total > 0.0) {
            "Could not calculate classifier scores."
        }

        return classDescriptions.keys
            .mapIndexed { index, code ->
                code to (exponentials[index] / total)
            }
            .sortedByDescending { it.second }
    }

    private fun getModule(): Module {
        module?.let { return it }

        synchronized(moduleLock) {
            module?.let { return it }

            val modelFile = copyModelFromAssets()
            val loadedModule = Module.load(modelFile.absolutePath)

            module = loadedModule
            return loadedModule
        }
    }

    private fun copyModelFromAssets(): File {
        val destination = File(appContext.filesDir, MODEL_ASSET)

        // Compare the packaged model with the app-private cache.
        // This allows updated classifier assets to replace old copies.
        fun sha256(input: java.io.InputStream): String {
            val digest = java.security.MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(64 * 1024)

            while (true) {
                val count = input.read(buffer)
                if (count == -1) break
                if (count > 0) digest.update(buffer, 0, count)
            }

            return digest.digest().joinToString("") { byte ->
                "%02x".format(byte.toInt() and 0xff)
            }
        }

        val packagedHash = appContext.assets.open(MODEL_ASSET).use {
            sha256(it)
        }

        val cachedHash = if (
            destination.isFile && destination.length() > 0L
        ) {
            destination.inputStream().use { sha256(it) }
        } else {
            null
        }

        if (cachedHash != packagedHash) {
            val temporary = File(appContext.filesDir, "$MODEL_ASSET.tmp")

            appContext.assets.open(MODEL_ASSET).use { input ->
                FileOutputStream(temporary).use { output ->
                    input.copyTo(output)
                    output.fd.sync()
                }
            }

            if (!temporary.renameTo(destination)) {
                temporary.copyTo(destination, overwrite = true)
                temporary.delete()
            }
        }

        require(destination.exists() && destination.length() > 0L) {
            "Unable to copy the skin classifier model."
        }

        check(
            destination.inputStream().use { sha256(it) } == packagedHash
        ) {
            "Skin classifier cache checksum mismatch."
        }

        return destination
    }

    private fun createInputTensor(uri: Uri): Tensor {
        val bitmap = appContext.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it)
        } ?: throw IllegalArgumentException("Unable to open the selected image.")

        try {
            val rgbBitmap = if (bitmap.config == Bitmap.Config.ARGB_8888) {
                bitmap
            } else {
                bitmap.copy(Bitmap.Config.ARGB_8888, false)
                    ?: throw IllegalArgumentException("Unable to convert image to RGB.")
            }

            try {
                val paddedPixels = createPaddedPixels(
                    rgbBitmap,
                    IMAGE_SIZE,
                    IMAGE_SIZE
                )
                val tensorData = normalisePixels(paddedPixels)

                return Tensor.fromBlob(
                    tensorData,
                    longArrayOf(1, 3, IMAGE_SIZE.toLong(), IMAGE_SIZE.toLong())
                )
            } finally {
                if (rgbBitmap !== bitmap) {
                    rgbBitmap.recycle()
                }
            }
        } finally {
            bitmap.recycle()
        }
    }

    /**
     * Reproduces aspect-preserving ImageOps.pad preprocessing:
     * bicubic resize, centred padding, and RGB padding colour (124,116,104).
     */
    private fun createPaddedPixels(
        bitmap: Bitmap,
        targetWidth: Int,
        targetHeight: Int
    ): IntArray {
        val scale = min(
            targetWidth.toDouble() / bitmap.width,
            targetHeight.toDouble() / bitmap.height
        )

        val resizedWidth = (bitmap.width * scale)
            .roundToInt().coerceIn(1, targetWidth)
        val resizedHeight = (bitmap.height * scale)
            .roundToInt().coerceIn(1, targetHeight)

        val sourcePixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(
            sourcePixels,
            0,
            bitmap.width,
            0,
            0,
            bitmap.width,
            bitmap.height
        )

        val resizedPixels = bicubicResize(
            sourcePixels,
            bitmap.width,
            bitmap.height,
            resizedWidth,
            resizedHeight
        )

        val padded = IntArray(targetWidth * targetHeight) {
            Color.rgb(124, 116, 104)
        }

        val left = (targetWidth - resizedWidth) / 2
        val top = (targetHeight - resizedHeight) / 2

        for (y in 0 until resizedHeight) {
            System.arraycopy(
                resizedPixels,
                y * resizedWidth,
                padded,
                (top + y) * targetWidth + left,
                resizedWidth
            )
        }

        return padded
    }

    /**
     * Separable bicubic resampling with a=-0.5 and widened support
     * when reducing image dimensions.
     */
    private fun bicubicResize(
        source: IntArray,
        sourceWidth: Int,
        sourceHeight: Int,
        targetWidth: Int,
        targetHeight: Int
    ): IntArray {
        if (sourceWidth == targetWidth && sourceHeight == targetHeight) {
            return source.copyOf()
        }

        val horizontal = IntArray(targetWidth * sourceHeight)
        val scaleX = sourceWidth.toDouble() / targetWidth
        val filterScaleX = max(1.0, scaleX)
        val supportX = 2.0 * filterScaleX

        for (y in 0 until sourceHeight) {
            for (x in 0 until targetWidth) {
                val center = (x + 0.5) * scaleX
                val first = max(
                    0,
                    floor(center - supportX + 0.5).toInt()
                )
                val last = min(
                    sourceWidth,
                    floor(center + supportX + 0.5).toInt()
                )

                var weightSum = 0.0
                var red = 0.0
                var green = 0.0
                var blue = 0.0

                for (sx in first until last) {
                    val weight = cubic(
                        (sx + 0.5 - center) / filterScaleX
                    )
                    val pixel = source[y * sourceWidth + sx]

                    weightSum += weight
                    red += Color.red(pixel) * weight
                    green += Color.green(pixel) * weight
                    blue += Color.blue(pixel) * weight
                }

                horizontal[y * targetWidth + x] = rgbFromDouble(
                    red / weightSum,
                    green / weightSum,
                    blue / weightSum
                )
            }
        }

        val output = IntArray(targetWidth * targetHeight)
        val scaleY = sourceHeight.toDouble() / targetHeight
        val filterScaleY = max(1.0, scaleY)
        val supportY = 2.0 * filterScaleY

        for (y in 0 until targetHeight) {
            val center = (y + 0.5) * scaleY
            val first = max(
                0,
                floor(center - supportY + 0.5).toInt()
            )
            val last = min(
                sourceHeight,
                floor(center + supportY + 0.5).toInt()
            )

            for (x in 0 until targetWidth) {
                var weightSum = 0.0
                var red = 0.0
                var green = 0.0
                var blue = 0.0

                for (sy in first until last) {
                    val weight = cubic(
                        (sy + 0.5 - center) / filterScaleY
                    )
                    val pixel = horizontal[sy * targetWidth + x]

                    weightSum += weight
                    red += Color.red(pixel) * weight
                    green += Color.green(pixel) * weight
                    blue += Color.blue(pixel) * weight
                }

                output[y * targetWidth + x] = rgbFromDouble(
                    red / weightSum,
                    green / weightSum,
                    blue / weightSum
                )
            }
        }

        return output
    }

    private fun cubic(value: Double): Double {
        val x = abs(value)

        return when {
            x < 1.0 -> (1.5 * x - 2.5) * x * x + 1.0
            x < 2.0 -> ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
            else -> 0.0
        }
    }

    private fun rgbFromDouble(
        red: Double,
        green: Double,
        blue: Double
    ): Int {
        return Color.rgb(
            red.roundToInt().coerceIn(0, 255),
            green.roundToInt().coerceIn(0, 255),
            blue.roundToInt().coerceIn(0, 255)
        )
    }

    private fun normalisePixels(pixels: IntArray): FloatArray {
        val planeSize = IMAGE_SIZE * IMAGE_SIZE
        val output = FloatArray(3 * planeSize)

        for (index in pixels.indices) {
            val pixel = pixels[index]

            output[index] =
                (Color.red(pixel) / 255.0f - MEAN[0]) / STD[0]

            output[planeSize + index] =
                (Color.green(pixel) / 255.0f - MEAN[1]) / STD[1]

            output[2 * planeSize + index] =
                (Color.blue(pixel) / 255.0f - MEAN[2]) / STD[2]
        }

        return output
    }

    companion object {
        private const val MODEL_ASSET = "skin_classifier.pte"
        private const val IMAGE_SIZE = 224

        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }
}
