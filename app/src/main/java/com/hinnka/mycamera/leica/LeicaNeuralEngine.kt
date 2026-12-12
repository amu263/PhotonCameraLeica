package com.hinnka.mycamera.leica

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import com.hinnka.mycamera.utils.PLog
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Direct port of the Jiangtherapee-to-Leica develop path.
 *
 * 512x384 semantic analysis produces the spatial control grids, the 384 px tile
 * renderer grades the frame with its context halo, and the M9 grain model from
 * darktable measured Leica noise profile is added last.
 *
 * The network weights are the project own published inference resources.
 * Jiangtherapee-to-Leica is PolyForm Noncommercial; see docs/leica-neural.md.
 */
internal object LeicaNeuralEngine {
    private const val TAG = "LeicaNeural"
    private const val TILE = 384
    private const val EDGE_LIMIT = 1280
    /** Upper bound for the float pipeline; above this the heap cannot hold three full frames. */
    private const val DEVELOP_EDGE_LIMIT = 2560
    private const val GRID1_CHANNELS = 32
    private const val GRID2_CHANNELS = 27
    private val STYLES = setOf("classic", "vivid")

    /** M9 noise profile anchors from the original grain model: ISO, shot, read. */
    private val ANCHORS = arrayOf(
        doubleArrayOf(80.0, 2.47033733915763e-6, 1.55858664715361e-8),
        doubleArrayOf(160.0, 2.49443661862630e-6, 1.62367233368578e-8),
        doubleArrayOf(200.0, 2.83264081007217e-6, 3.08333955651150e-8),
        doubleArrayOf(250.0, 3.34766335973452e-6, 5.06415379003563e-8),
        doubleArrayOf(320.0, 3.32696094423650e-6, 6.80208367255724e-8),
        doubleArrayOf(400.0, 4.02148975497485e-6, 1.12125821441367e-7),
        doubleArrayOf(500.0, 3.49247282055736e-6, 1.54190000286517e-7),
        doubleArrayOf(640.0, 4.42170401261388e-6, 2.67652209512430e-7),
        doubleArrayOf(800.0, 5.95236454615544e-6, 4.45290346743396e-7),
        doubleArrayOf(1000.0, 8.04003156849463e-6, 6.91790762911113e-7),
        doubleArrayOf(1250.0, 1.03080654478507e-5, 1.08266466102976e-6),
        doubleArrayOf(1600.0, 7.94067528500895e-6, 1.42536428040082e-6),
        doubleArrayOf(2000.0, 1.33701597020496e-5, 2.41956139003484e-6),
        doubleArrayOf(2500.0, 1.99092284525902e-5, 3.79134154732526e-6),
    )

    private class Sessions(
        val landscape: OrtSession,
        val portrait: OrtSession,
        val tile: OrtSession,
    )

    private class Controls(
        val fine: FloatArray, val fineHeight: Int, val fineWidth: Int, val fineChannels: Int,
        val prior: FloatArray, val priorHeight: Int, val priorWidth: Int, val priorChannels: Int,
        val grid1: FloatArray, val grid2: FloatArray,
        val grid1Shape: LongArray, val grid2Shape: LongArray,
    )

    @Volatile
    private var cached: Pair<String, Sessions>? = null

    fun isSupported(style: String): Boolean = style in STYLES

    /**
     * Develops [file] in place. Returns false when the model could not run, in which
     * case the caller keeps the already saved frame untouched.
     */
    /** Maps a look id to the neural style it asks for, or null when this look is a plain LUT. */
    fun styleForLut(lutId: String?): String? = when (lutId) {
        "leica_neural_identity_classic", "leica_neural_classic", "builtin_leica_neural_classic" -> "classic"
        "leica_neural_identity_vivid", "leica_neural_vivid", "builtin_leica_neural_vivid" -> "vivid"
        else -> null
    }

    /** Develops [file] in place. Returns false when the model could not run. */
    fun developInPlace(
        context: Context,
        file: File,
        style: String,
        onProgress: (Int, Int) -> Unit = { _, _ -> },
    ): Boolean {
        if (style !in STYLES || !file.isFile || file.length() == 0L) return false
        return try {
            val options = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
            val decoded = BitmapFactory.decodeFile(file.absolutePath, options) ?: return false
            val output = developBitmap(context, decoded, style, readIso(file), onProgress) ?: return false
            decoded.recycle()
            val scratch = File(file.parentFile, file.name + ".jtl")
            FileOutputStream(scratch).use { stream ->
                output.compress(Bitmap.CompressFormat.JPEG, 95, stream)
            }
            val width = output.width
            val height = output.height
            output.recycle()
            if (scratch.length() <= 0L) {
                scratch.delete()
                return false
            }
            if (!scratch.renameTo(file)) {
                if (!file.delete()) {
                    scratch.delete()
                    return false
                }
                if (!scratch.renameTo(file)) {
                    scratch.delete()
                    return false
                }
            }
            PLog.d(TAG, "develop done: " + file.name + " " + width + "x" + height)
            true
        } catch (error: Throwable) {
            PLog.e(TAG, "develop failed", error)
            false
        }
    }

    /**
     * Develops [source] at its native resolution and returns a new bitmap.
     * This is the path the capture pipeline uses: the graded bitmap is what gets
     * written to the gallery and exported, so the model result is what the user sees.
     */
    fun developBitmap(
        context: Context,
        source: Bitmap,
        style: String,
        iso: Int = 400,
        onProgress: (Int, Int) -> Unit = { _, _ -> },
    ): Bitmap? {
        if (style !in STYLES) return null
        val started = System.currentTimeMillis()
        return try {
            val longest = max(source.width, source.height)
            val scaled = if (longest > DEVELOP_EDGE_LIMIT) {
                val factor = DEVELOP_EDGE_LIMIT.toFloat() / longest
                Bitmap.createScaledBitmap(
                    source,
                    max(1, (source.width * factor).roundToInt()),
                    max(1, (source.height * factor).roundToInt()),
                    true,
                )
            } else null
            val frame = scaled ?: source
            val width = frame.width
            val height = frame.height
            val pixels = IntArray(width * height)
            frame.getPixels(pixels, 0, width, 0, 0, width, height)

            val linear = FloatArray(width * height * 3)
            var index = 0
            for (value in pixels) {
                linear[index] = srgbToLinear(((value shr 16) and 0xFF) / 255f)
                linear[index + 1] = srgbToLinear(((value shr 8) and 0xFF) / 255f)
                linear[index + 2] = srgbToLinear((value and 0xFF) / 255f)
                index += 3
            }

            val sessions = models(context, style)
            val controls = analyse(sessions, linear, width, height)
            LeicaNeuralProgress.begin(context)
            val graded = try {
                renderTiles(sessions, linear, width, height, controls, style) { done, total ->
                    val percent = if (total <= 0) 0 else done * 100 / total
                    LeicaNeuralProgress.update(context, percent)
                    onProgress(done, total)
                }
            } finally {
                LeicaNeuralProgress.end(context, true)
            }
            val encoded = encode(graded, width, height)
            applyM9Grain(encoded, iso)

            val output = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            output.setPixels(encoded, 0, width, 0, 0, width, height)
            val restored = if (scaled != null) {
                Bitmap.createScaledBitmap(output, source.width, source.height, true)
                    .also { output.recycle(); scaled.recycle() }
            } else output
            PLog.d(TAG, "developed " + width + "x" + height + " -> " + restored.width + "x" +
                restored.height + " in " + (System.currentTimeMillis() - started) + " ms")
            restored
        } catch (error: Throwable) {
            PLog.e(TAG, "develop failed", error)
            null
        }
    }

    private fun analyse(sessions: Sessions, linear: FloatArray, width: Int, height: Int): Controls {
        val portrait = width < height
        val targetWidth = if (portrait) 384 else 512
        val targetHeight = if (portrait) 512 else 384
        val scale = min(targetWidth.toFloat() / width, targetHeight.toFloat() / height)
        val smallWidth = max(1, (width * scale).roundToInt())
        val smallHeight = max(1, (height * scale).roundToInt())
        val small = boxResize(linear, width, height, smallWidth, smallHeight)
        val left = (targetWidth - smallWidth) / 2
        val top = (targetHeight - smallHeight) / 2
        val proxy = FloatArray(targetWidth * targetHeight * 3)
        for (y in 0 until targetHeight) {
            val sourceY = (y - top).coerceIn(0, smallHeight - 1)
            for (x in 0 until targetWidth) {
                val sourceX = (x - left).coerceIn(0, smallWidth - 1)
                val from = (sourceY * smallWidth + sourceX) * 3
                val to = (y * targetWidth + x) * 3
                proxy[to] = small[from]
                proxy[to + 1] = small[from + 1]
                proxy[to + 2] = small[from + 2]
            }
        }

        val environment = OrtEnvironment.getEnvironment()
        val session = if (portrait) sessions.portrait else sessions.landscape
        OnnxTensor.createTensor(
            environment,
            directBuffer(planarize(proxy, targetWidth, targetHeight), proxy.size),
            longArrayOf(1, 3, targetHeight.toLong(), targetWidth.toLong()),
        ).use { tensor ->
            session.run(mapOf("linear_rgb" to tensor)).use { result ->
                val fine = read(result, "fine")
                val prior = read(result, "prior")
                val grid1 = read(result, "grid1")
                val grid2 = read(result, "grid2")
                return Controls(
                    fine.values, fine.shape[2].toInt(), fine.shape[3].toInt(), fine.shape[1].toInt(),
                    prior.values, prior.shape[2].toInt(), prior.shape[3].toInt(), prior.shape[1].toInt(),
                    grid1.values, grid2.values, grid1.shape, grid2.shape,
                )
            }
        }
    }

    private class Field(val values: FloatArray, val shape: LongArray)

    private fun read(result: ai.onnxruntime.OrtSession.Result, name: String): Field {
        val value = result.get(name).orElseThrow { IllegalStateException("missing " + name) }
        return (value as OnnxTensor).use { tensor ->
            val buffer = tensor.floatBuffer
            val values = FloatArray(buffer.remaining())
            buffer.get(values)
            Field(values, tensor.info.shape)
        }
    }

    private fun renderTiles(
        sessions: Sessions,
        linear: FloatArray,
        width: Int,
        height: Int,
        controls: Controls,
        style: String,
        onProgress: (Int, Int) -> Unit,
    ): FloatArray {
        val halo = if (style == "classic") 28 else 16
        val environment = OrtEnvironment.getEnvironment()
        val destination = FloatArray(width * height * 3)
        val columns = ceil(width / TILE.toFloat()).toInt()
        val rows = ceil(height / TILE.toFloat()).toInt()
        val total = columns * rows
        var done = 0
        for (top in 0 until height step TILE) {
            for (left in 0 until width step TILE) {
                val bottom = min(height, top + TILE)
                val right = min(width, left + TILE)
                val first = max(0, left - halo)
                val last = min(width, right + halo)
                val upper = max(0, top - halo)
                val lower = min(height, bottom + halo)
                val patchWidth = last - first
                val patchHeight = lower - upper

                val source = FloatArray(patchWidth * patchHeight * 3)
                for (y in 0 until patchHeight) {
                    val from = ((upper + y) * width + first) * 3
                    System.arraycopy(linear, from, source, y * patchWidth * 3, patchWidth * 3)
                }
                val px = FloatArray(patchWidth) { (first + it + 0.5f) / width }
                val py = FloatArray(patchHeight) { (upper + it + 0.5f) / height }
                val finePatch = sample(
                    controls.fine, controls.fineChannels, controls.fineHeight, controls.fineWidth, px, py,
                )
                val priorPatch = sample(
                    controls.prior, controls.priorChannels, controls.priorHeight, controls.priorWidth, px, py,
                )
                val position = FloatArray(patchWidth * patchHeight * 2)
                var cursor = 0
                for (y in 0 until patchHeight) {
                    for (x in 0 until patchWidth) {
                        position[cursor] = 2f * px[x] - 1f
                        position[cursor + 1] = 2f * py[y] - 1f
                        cursor += 2
                    }
                }

                val plane = patchWidth * patchHeight
                val inputs = HashMap<String, OnnxTensor>()
                try {
                    val sourcePlanar = planarize(source, patchWidth, patchHeight)
                    inputs["source"] = OnnxTensor.createTensor(
                        environment, directBuffer(sourcePlanar, sourcePlanar.size),
                        longArrayOf(1, 3, patchHeight.toLong(), patchWidth.toLong()),
                    )
                    inputs["fine"] = OnnxTensor.createTensor(
                        environment, directBuffer(finePatch, finePatch.size),
                        longArrayOf(1, controls.fineChannels.toLong(), patchHeight.toLong(), patchWidth.toLong()),
                    )
                    inputs["prior"] = OnnxTensor.createTensor(
                        environment, directBuffer(priorPatch, priorPatch.size),
                        longArrayOf(1, controls.priorChannels.toLong(), patchHeight.toLong(), patchWidth.toLong()),
                    )
                    inputs["grid1"] = OnnxTensor.createTensor(
                        environment, directBuffer(controls.grid1, controls.grid1.size),
                        controls.grid1Shape,
                    )
                    inputs["grid2"] = OnnxTensor.createTensor(
                        environment, directBuffer(controls.grid2, controls.grid2.size),
                        controls.grid2Shape,
                    )
                    inputs["position"] = OnnxTensor.createTensor(
                        environment, directBuffer(position, position.size),
                        longArrayOf(1, patchHeight.toLong(), patchWidth.toLong(), 2),
                    )
                    sessions.tile.run(inputs).use { result ->
                        val tensor = result.get(0) as OnnxTensor
                        val buffer = tensor.floatBuffer
                        val graded = FloatArray(buffer.remaining())
                        buffer.get(graded)
                        for (channel in 0 until 3) {
                            for (y in 0 until (bottom - top)) {
                                val from = channel * plane + (top - upper + y) * patchWidth + (left - first)
                                val to = ((top + y) * width + left) * 3 + channel
                                var write = to
                                var readAt = from
                                for (x in 0 until (right - left)) {
                                    destination[write] = graded[readAt]
                                    write += 3
                                    readAt += 1
                                }
                            }
                        }
                    }
                } finally {
                    inputs.values.forEach { value -> value.close() }
                }
                done++
                onProgress(done, total)
            }
        }
        return destination
    }

    private fun sample(
        field: FloatArray, channels: Int, fieldHeight: Int, fieldWidth: Int,
        px: FloatArray, py: FloatArray,
    ): FloatArray {
        val outWidth = px.size
        val outHeight = py.size
        val plane = outWidth * outHeight
        val result = FloatArray(channels * plane)
        for (channel in 0 until channels) {
            val base = channel * fieldHeight * fieldWidth
            for (row in 0 until outHeight) {
                val fy = (py[row] * fieldHeight - 0.5f).coerceIn(0f, (fieldHeight - 1).toFloat())
                val y0 = floor(fy).toInt()
                val y1 = min(y0 + 1, fieldHeight - 1)
                val wy = fy - y0
                for (column in 0 until outWidth) {
                    val fx = (px[column] * fieldWidth - 0.5f).coerceIn(0f, (fieldWidth - 1).toFloat())
                    val x0 = floor(fx).toInt()
                    val x1 = min(x0 + 1, fieldWidth - 1)
                    val wx = fx - x0
                    val above = field[base + y0 * fieldWidth + x0] * (1 - wx) +
                        field[base + y0 * fieldWidth + x1] * wx
                    val below = field[base + y1 * fieldWidth + x0] * (1 - wx) +
                        field[base + y1 * fieldWidth + x1] * wx
                    result[channel * plane + row * outWidth + column] = above * (1 - wy) + below * wy
                }
            }
        }
        return result
    }

    private fun models(context: Context, style: String): Sessions {
        cached?.let { if (it.first == style) return it.second }
        val directory = ensureModels(context, style)
        val environment = OrtEnvironment.getEnvironment()
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        val created = Sessions(
            environment.createSession(File(directory, "landscape.onnx").absolutePath, options),
            environment.createSession(File(directory, "portrait.onnx").absolutePath, options),
            environment.createSession(File(directory, "tile.onnx").absolutePath, options),
        )
        PLog.d(TAG, "models ready: " + directory.absolutePath)
        cached = style to created
        return created
    }

    private fun ensureModels(context: Context, style: String): File {
        val directory = File(context.filesDir, "leica-neural/" + style)
        val names = arrayOf(
            "landscape.onnx", "portrait.onnx", "tile.onnx",
            if (style == "vivid") "paired.bin" else "gallery.bin",
        )
        directory.mkdirs()
        for (name in names) {
            val target = File(directory, name)
            if (target.isFile && target.length() > 0L) continue
            context.assets.open("leica-neural/" + style + "/" + name).use { input ->
                FileOutputStream(target).use { output -> input.copyTo(output, 1 shl 20) }
            }
        }
        return directory
    }

    /** Reads EXIF tag 0x8827 (ISOSpeedRatings) straight from the JPEG APP1 segment. */
    private fun readIso(file: File): Int {
        return try {
            val bytes = file.readBytes()
            if (bytes.size < 4 || (bytes[0].toInt() and 0xFF) != 0xFF) return 400
            var position = 2
            while (position + 4 < bytes.size) {
                if ((bytes[position].toInt() and 0xFF) != 0xFF) return 400
                val marker = bytes[position + 1].toInt() and 0xFF
                if (marker == 0xDA || marker == 0xD9) return 400
                val length = ((bytes[position + 2].toInt() and 0xFF) shl 8) or
                    (bytes[position + 3].toInt() and 0xFF)
                val isExif = marker == 0xE1 && position + 10 < bytes.size &&
                    bytes[position + 4] == 0x45.toByte() && bytes[position + 5] == 0x78.toByte()
                if (isExif) {
                    val tiff = position + 10
                    val little = bytes[tiff] == 0x49.toByte()
                    fun u16(at: Int): Int = if (little) {
                        (bytes[at].toInt() and 0xFF) or ((bytes[at + 1].toInt() and 0xFF) shl 8)
                    } else {
                        ((bytes[at].toInt() and 0xFF) shl 8) or (bytes[at + 1].toInt() and 0xFF)
                    }
                    fun u32(at: Int): Int = if (little) {
                        u16(at) or (u16(at + 2) shl 16)
                    } else {
                        (u16(at) shl 16) or u16(at + 2)
                    }
                    val ifd0 = tiff + u32(tiff + 4)
                    val count = u16(ifd0)
                    for (index in 0 until count) {
                        val entry = ifd0 + 2 + index * 12
                        if (u16(entry) == 0x8827) {
                            val value = u16(entry + 8)
                            return if (value > 0) value else 400
                        }
                    }
                    return 400
                }
                position += 2 + length
            }
            400
        } catch (error: Throwable) {
            400
        }
    }

    private fun applyM9Grain(pixels: IntArray, iso: Int) {
        val shot = interpolate(iso, 1)
        val read = interpolate(iso, 2)
        if (shot <= 0.0 || read <= 0.0) return
        val size = pixels.size
        var seed = 73129L
        val noise = FloatArray(size) {
            seed = seed * 6364136223846793005L + 1442695040888963407L
            (((seed ushr 33).toInt() and 0x7FFFFFFF) / 2147483647f) * 2f - 1f
        }
        var local = 73129L
        for (i in 0 until size) {
            local = local * 6364136223846793005L + 1442695040888963407L
            noise[i] = (((local ushr 33).toInt() and 0x7FFFFFFF) / 2147483647f) * 2f - 1f
        }
        val tap = 0.16f
        val horizontal = FloatArray(size)
        for (i in 0 until size) {
            val left = if (i >= 1) noise[i - 1] else 0f
            val right = if (i + 1 < size) noise[i + 1] else 0f
            horizontal[i] = noise[i] + tap * (left + right)
        }
        val smoothed = FloatArray(size)
        for (i in 0 until size) {
            val up = if (i >= 1) horizontal[i - 1] else 0f
            val down = if (i + 1 < size) horizontal[i + 1] else 0f
            smoothed[i] = (horizontal[i] + tap * (up + down)) / (1f + 2f * tap * tap)
        }
        for (i in 0 until size) {
            val value = pixels[i]
            val r = ((value shr 16) and 0xFF) / 255f
            val g = ((value shr 8) and 0xFF) / 255f
            val b = (value and 0xFF) / 255f
            val encoded = 0.2126f * r + 0.7152f * g + 0.0722f * b
            val linear = srgbToLinear(encoded)
            val slope = if (linear <= 0.0031308f) 12.92f
            else ((1.055 / 2.4) * linear.toDouble().pow(1.0 / 2.4 - 1.0)).toFloat()
            val sigma = (sqrt(shot * linear + read) * slope).toFloat() * 255f
            val headroom = minOf(r, g, b, 1f - maxOf(r, g, b)) * 255f
            val delta = (sigma * smoothed[i]).coerceIn(-headroom, headroom)
            val nr = (r * 255f + delta).coerceIn(0f, 255f).roundToInt()
            val ng = (g * 255f + delta).coerceIn(0f, 255f).roundToInt()
            val nb = (b * 255f + delta).coerceIn(0f, 255f).roundToInt()
            pixels[i] = (0xFF shl 24) or (nr shl 16) or (ng shl 8) or nb
        }
    }

    private fun interpolate(iso: Int, column: Int): Double {
        val clamped = iso.coerceIn(ANCHORS.first()[0].toInt(), ANCHORS.last()[0].toInt())
        val x = ln(clamped.toDouble()) / ln(2.0)
        var low = ANCHORS[0]
        for (index in 1 until ANCHORS.size) {
            val high = ANCHORS[index]
            val x1 = ln(high[0]) / ln(2.0)
            if (x <= x1) {
                val x0 = ln(low[0]) / ln(2.0)
                val t = if (x1 == x0) 0.0 else (x - x0) / (x1 - x0)
                return low[column] + (high[column] - low[column]) * t
            }
            low = high
        }
        return low[column]
    }

    private fun encode(linear: FloatArray, width: Int, height: Int): IntArray {
        val pixels = IntArray(width * height)
        var index = 0
        for (i in pixels.indices) {
            val r = (linearToSrgb(linear[index]) * 255f).coerceIn(0f, 255f).roundToInt()
            val g = (linearToSrgb(linear[index + 1]) * 255f).coerceIn(0f, 255f).roundToInt()
            val b = (linearToSrgb(linear[index + 2]) * 255f).coerceIn(0f, 255f).roundToInt()
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            index += 3
        }
        return pixels
    }

    /** Converts interleaved RGB (H,W,3) into the planar NCHW layout the models expect. */
    private fun planarize(hwc: FloatArray, width: Int, height: Int): FloatArray {
        val plane = width * height
        val planar = FloatArray(hwc.size)
        var read = 0
        for (i in 0 until plane) {
            planar[i] = hwc[read]
            planar[plane + i] = hwc[read + 1]
            planar[2 * plane + i] = hwc[read + 2]
            read += 3
        }
        return planar
    }

    private fun directBuffer(values: FloatArray, size: Int): FloatBuffer {
        val buffer = ByteBuffer.allocateDirect(size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        buffer.put(values, 0, size).position(0)
        return buffer
    }

    private fun boxResize(
        source: FloatArray, width: Int, height: Int, targetWidth: Int, targetHeight: Int,
    ): FloatArray {
        val result = FloatArray(targetWidth * targetHeight * 3)
        for (y in 0 until targetHeight) {
            val y0 = y * height / targetHeight
            val y1 = max(y0 + 1, (y + 1) * height / targetHeight)
            for (x in 0 until targetWidth) {
                val x0 = x * width / targetWidth
                val x1 = max(x0 + 1, (x + 1) * width / targetWidth)
                var r = 0f
                var g = 0f
                var b = 0f
                var count = 0
                for (sy in y0 until min(y1, height)) {
                    var readAt = (sy * width + x0) * 3
                    for (sx in x0 until min(x1, width)) {
                        r += source[readAt]
                        g += source[readAt + 1]
                        b += source[readAt + 2]
                        readAt += 3
                        count++
                    }
                }
                val target = (y * targetWidth + x) * 3
                val divisor = max(1, count).toFloat()
                result[target] = r / divisor
                result[target + 1] = g / divisor
                result[target + 2] = b / divisor
            }
        }
        return result
    }

    private fun fitEdge(bitmap: Bitmap, limit: Int): Bitmap {
        val longest = max(bitmap.width, bitmap.height)
        if (longest <= limit) return bitmap
        val scale = limit.toFloat() / longest
        return Bitmap.createScaledBitmap(
            bitmap,
            max(1, (bitmap.width * scale).roundToInt()),
            max(1, (bitmap.height * scale).roundToInt()),
            true,
        )
    }

    private fun sampleSize(width: Int, height: Int): Int {
        var size = 1
        while (max(width, height) / (size * 2) >= EDGE_LIMIT) size *= 2
        return size
    }

    private fun srgbToLinear(value: Float): Float =
        if (value <= 0.04045f) value / 12.92f
        else ((value + 0.055f) / 1.055f).toDouble().pow(2.4).toFloat()

    private fun linearToSrgb(value: Float): Float {
        val clamped = value.coerceIn(0f, 1f)
        return if (clamped <= 0.0031308f) clamped * 12.92f
        else (1.055f * clamped.toDouble().pow(1.0 / 2.4) - 0.055).toFloat()
    }
}
