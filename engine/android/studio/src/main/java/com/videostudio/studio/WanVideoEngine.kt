package com.videostudio.studio

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import android.os.StatFs
import java.io.File
import java.io.FileOutputStream
import java.io.InputStreamReader
import java.security.MessageDigest
import java.util.ArrayDeque
import java.util.concurrent.TimeUnit

/**
 * Local Wan2.1 T2V runner for the standalone Video Studio Android app.
 * The process/CLI contract follows the documented Saient Wan pipeline, while this
 * Android adapter is independently implemented for this repository (the Saient
 * application repository does not provide a project-wide source licence).
 *
 * No model is downloaded automatically. Users import the three separately licensed
 * model files through Android's document picker. The native executable is built from
 * the pinned MIT-licensed stable-diffusion.cpp source by scripts/build-wan-android.sh.
 */
object WanVideoEngine {
    const val PACK_ID = "wan2.1-t2v-1.3b-q4-v1"
    const val BINARY_NAME = "libquartz-wan.so"
    private const val MODEL_DIR = "models/$PACK_ID"
    private const val THREADS = "6"
    private const val WIDTH = 416
    private const val HEIGHT = 240
    private const val FPS = 8
    private const val FLOW_SHIFT = "8.0"
    private const val DEFAULT_NEGATIVE = "low quality, blurry, flickering, distorted anatomy, malformed hands, duplicate subjects, text, watermark, overexposed, washed out"

    data class ModelFile(val name: String, val bytes: Long, val sha256: String)
    data class Request(
        val prompt: String,
        val negativePrompt: String = "",
        val frames: Int = 17,
        val steps: Int = 8,
        val seed: Long = System.currentTimeMillis().rem(2_147_483_647L),
        val guidance: Double = 6.0,
    )

    // Hashes and sizes are copied from the upstream Saient model-pack lock for
    // validation only. No model weights or download endpoint are bundled here.
    private val modelFiles = listOf(
        ModelFile("wan2.1_t2v_1.3B_Q4_K.gguf", 816061024L, "65181afff758fba25cf311399ccb0638a746f8e0e6533e07a84a5a23e0c12318"),
        ModelFile("umt5-xxl-encoder-Q4_K_M.gguf", 3655145312L, "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40"),
        ModelFile("wan_2.1_vae.safetensors", 253815318L, "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
    )

    @Volatile private var activeProcess: Process? = null
    @Volatile private var cancellationRequested = false
    private val processLock = Any()

    fun readinessMessage(context: Context): String {
        val binary = File(context.applicationInfo.nativeLibraryDir, BINARY_NAME)
        if (!binary.isFile) return "Native Wan engine is not built yet. Run the Build Wan Android Engine workflow."
        val root = modelRoot(context)
        val missing = modelFiles.filter { val f = File(root, it.name); !f.isFile || f.length() != it.bytes }
        if (missing.isNotEmpty()) {
            val names = missing.joinToString { it.name }
            return "Wan model pack incomplete. Import these files: $names. Total pack size is about 4.73 GB."
        }
        return "Wan engine and model files are present. Model hashes are checked before generation. Mali/Vulkan inference is still experimental on this device."
    }

    fun isReady(context: Context): Boolean {
        val binary = File(context.applicationInfo.nativeLibraryDir, BINARY_NAME)
        if (!binary.isFile) return false
        val root = modelRoot(context)
        return modelFiles.all { val f = File(root, it.name); f.isFile && f.length() == it.bytes }
    }

    /** Import selected files by their exact expected names; stream to disk and verify SHA-256. */
    fun importModelFiles(context: Context, uris: List<Uri>): String {
        require(uris.isNotEmpty()) { "Select the three Wan model files first." }
        val root = modelRoot(context).apply { mkdirs() }
        val installed = mutableListOf<String>()
        val skipped = mutableListOf<String>()
        for (uri in uris) {
            val name = displayName(context, uri) ?: continue
            val spec = modelFiles.firstOrNull { it.name == name }
            if (spec == null) { skipped += name; continue }
            val available = StatFs(context.filesDir.path).availableBytes
            require(available >= spec.bytes + 128L * 1024L * 1024L) {
                "Not enough free internal storage to import $name. Keep at least 128 MB free after the file."
            }
            val partial = File(root, "$name.part")
            partial.delete()
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(partial).use { output ->
                    val buffer = ByteArray(1024 * 1024)
                    while (true) {
                        val count = input.read(buffer)
                        if (count < 0) break
                        output.write(buffer, 0, count)
                    }
                    output.fd.sync()
                }
            } ?: error("Could not open $name from the selected document provider.")
            require(partial.length() == spec.bytes) {
                partial.delete(); "The imported $name has the wrong file size."
            }
            require(sha256(partial) == spec.sha256) {
                partial.delete(); "$name failed its SHA-256 integrity check."
            }
            val target = File(root, name)
            if (target.exists()) target.delete()
            require(partial.renameTo(target)) { "Could not install $name into the app's private model folder." }
            installed += name
        }
        require(installed.isNotEmpty()) {
            "No recognised Wan files were imported. Use the exact filenames shown in the model pack instructions."
        }
        val state = readinessMessage(context)
        return buildString {
            append("Verified and imported: ").append(installed.joinToString()).append(". ")
            if (skipped.isNotEmpty()) append("Skipped unrelated files: ").append(skipped.joinToString()).append(". ")
            append(state)
        }
    }

    /** Blocking generation call. Run from a worker thread or foreground service. */
    fun generate(context: Context, request: Request, onUpdate: (Int?, String) -> Unit): File {
        val prompt = request.prompt.trim()
        require(prompt.isNotEmpty() && prompt.length <= 1000) { "Prompt must contain 1–1,000 characters." }
        require(request.negativePrompt.length <= 1000) { "Negative prompt must be 1,000 characters or shorter." }
        require(request.steps in 8..20) { "Wan2.1 mobile profile requires 8–20 steps." }
        require(request.frames in 5..41 && (request.frames - 1) % 4 == 0) {
            "Frame count must be 5–41 in increments of four (5, 9, 13, 17, ...)."
        }
        require(request.seed in 0..2_147_483_647L) { "Seed is outside the supported range." }
        require(request.guidance.isFinite() && request.guidance in 0.0..30.0) { "Guidance must be between 0 and 30." }

        val binary = File(context.applicationInfo.nativeLibraryDir, BINARY_NAME)
        require(binary.isFile) { readinessMessage(context) }
        val root = modelRoot(context)
        validateModelPack(root)
        synchronized(processLock) {
            check(activeProcess == null) { "A Wan generation is already running." }
            cancellationRequested = false
        }

        val outputDir = File(context.filesDir, "generated/wan").apply { mkdirs() }
        val output = File(outputDir, "wan-${System.currentTimeMillis()}.webm")
        val negative = if (request.negativePrompt.isBlank()) DEFAULT_NEGATIVE else "$DEFAULT_NEGATIVE, ${request.negativePrompt.trim()}"
        val command = listOf(
            binary.absolutePath,
            "--mode", "vid_gen",
            "--diffusion-model", File(root, modelFiles[0].name).absolutePath,
            "--vae", File(root, modelFiles[2].name).absolutePath,
            "--t5xxl", File(root, modelFiles[1].name).absolutePath,
            "--prompt", prompt,
            "--negative-prompt", negative,
            "--cfg-scale", request.guidance.toString(),
            "--sampling-method", "euler",
            "--steps", request.steps.toString(),
            "--width", WIDTH.toString(),
            "--height", HEIGHT.toString(),
            "--video-frames", request.frames.toString(),
            "--fps", FPS.toString(),
            "--flow-shift", FLOW_SHIFT,
            "--seed", request.seed.toString(),
            "--threads", THREADS,
            "--diffusion-fa",
            "--backend", "te=cpu,vae=cpu,diffusion=vulkan0",
            "--params-backend", "disk",
            "--max-vram", "cpu=0.20,vulkan0=0.75",
            "--vae-tiling",
            "--output", output.absolutePath,
        )
        val logs = ArrayDeque<String>()
        var process: Process? = null
        try {
            onUpdate(null, "Starting local Wan2.1 inference. Text encoder/VAE use CPU; diffusion uses Vulkan.")
            process = ProcessBuilder(command).redirectErrorStream(true).apply {
                environment()["RAYON_NUM_THREADS"] = THREADS
                environment()["OMP_NUM_THREADS"] = THREADS
            }.start()
            synchronized(processLock) {
                activeProcess = process
                if (cancellationRequested) process.destroy()
            }
            val percentPattern = Regex("(\\d{1,3})\\s*%")
            val stepPattern = Regex("(?:step|steps)\\s*[:=]?\\s*(\\d+)\\s*/\\s*(\\d+)", RegexOption.IGNORE_CASE)
            val line = StringBuilder()
            fun consumeLine() {
                val value = line.toString().replace(Regex("\\u001B\\[[;\\d]*[ -/]*[@-~]"), "").trim()
                line.setLength(0)
                if (value.isEmpty()) return
                if (logs.size >= 80) logs.removeFirst()
                logs.addLast(value.take(1200))
                val percent = percentPattern.find(value)?.groupValues?.get(1)?.toIntOrNull()?.coerceIn(0, 100)
                val step = stepPattern.find(value)?.groupValues?.let { m ->
                    val done = m[1].toIntOrNull(); val total = m[2].toIntOrNull()
                    if (done != null && total != null && total > 0) (done * 100 / total).coerceIn(0, 100) else null
                }
                onUpdate(percent ?: step, value)
            }
            InputStreamReader(process.inputStream, Charsets.UTF_8).use { reader ->
                while (true) {
                    val code = reader.read()
                    if (code < 0) break
                    val ch = code.toChar()
                    if (ch == '\\r' || ch == '\\n') consumeLine()
                    else if (line.length < 2048) line.append(ch)
                }
            }
            consumeLine()
            val exitCode = process.waitFor()
            if (cancellationRequested) error("Wan generation cancelled.")
            if (exitCode != 0) {
                val diagnostic = logs.toList().lastOrNull { it.contains("[ERROR", true) || it.contains("GGML_ASSERT", true) || it.contains("failed", true) }
                    ?: logs.lastOrNull()
                error(diagnostic ?: "Wan engine exited with code $exitCode.")
            }
            require(output.isFile && output.length() > 1000L) { "Wan engine finished without a valid WebM output file." }
            onUpdate(100, "Video generation completed. Output: ${output.name}")
            return output
        } catch (error: Throwable) {
            output.delete()
            if (cancellationRequested) throw IllegalStateException("Wan generation cancelled.", error)
            throw error
        } finally {
            synchronized(processLock) { activeProcess = null; cancellationRequested = false }
        }
    }

    fun cancel() {
        cancellationRequested = true
        val process = activeProcess ?: return
        if (process.isAlive) {
            process.destroy()
            if (!process.waitFor(2, TimeUnit.SECONDS)) process.destroyForcibly()
        }
    }

    private fun modelRoot(context: Context) = File(context.filesDir, MODEL_DIR)

    private fun validateModelPack(root: File) {
        for (spec in modelFiles) {
            val file = File(root, spec.name)
            require(file.isFile && file.length() == spec.bytes) { "Missing or incorrect model file: ${spec.name}" }
            require(sha256(file) == spec.sha256) { "Model file failed SHA-256 validation: ${spec.name}" }
        }
    }

    private fun sha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().buffered(1024 * 1024).use { input ->
            val buffer = ByteArray(1024 * 1024)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun displayName(context: Context, uri: Uri): String? = runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) cursor.getString(cursor.getColumnIndexOrThrow(OpenableColumns.DISPLAY_NAME)) else null
        }
    }.getOrNull()
}
