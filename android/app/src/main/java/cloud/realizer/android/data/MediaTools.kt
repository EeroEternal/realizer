package cloud.realizer.android.data

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object MediaTools {
    private fun cacheDir(context: Context): File =
        File(context.cacheDir, "realizer_media").apply { mkdirs() }

    suspend fun uriToAttachedImage(
        context: Context,
        uri: Uri,
        label: String
    ): AttachedImage = withContext(Dispatchers.IO) {
        val rawBytes = context.contentResolver.openInputStream(uri)?.use { it.readBytes() }
            ?: throw IOException("无法读取所选图片")
        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size)
            ?: throw IOException("不支持的图片格式")
        try {
            bitmapToAttachedImage(context, decoded, label)
        } finally {
            decoded.recycle()
        }
    }

    suspend fun bitmapToAttachedImage(
        context: Context,
        source: Bitmap,
        label: String
    ): AttachedImage = withContext(Dispatchers.IO) {
        val normalized = normalizeBitmapForH3(source)
        val jpegBytes = ByteArrayOutputStream().use { out ->
            normalized.compress(Bitmap.CompressFormat.JPEG, 88, out)
            out.toByteArray()
        }
        if (normalized !== source) normalized.recycle()

        val previewFile = File(cacheDir(context), "img_${System.currentTimeMillis()}.jpg")
        previewFile.writeBytes(jpegBytes)
        val b64 = Base64.encodeToString(jpegBytes, Base64.NO_WRAP)
        AttachedImage(
            dataUrl = "data:image/jpeg;base64,$b64",
            previewPath = previewFile.absolutePath,
            label = label
        )
    }

    private fun normalizeBitmapForH3(src: Bitmap): Bitmap {
        var w = src.width
        var h = src.height
        val maxDim = 1600
        val minDim = 320
        val scale = when {
            max(w, h) > maxDim -> maxDim.toFloat() / max(w, h)
            min(w, h) < minDim -> minDim.toFloat() / min(w, h)
            else -> 1f
        }
        w = max(256, (w * scale).roundToInt())
        h = max(256, (h * scale).roundToInt())
        return if (w == src.width && h == src.height) {
            src
        } else {
            Bitmap.createScaledBitmap(src, w, h, true)
        }
    }

    suspend fun extractFrameFromVideo(
        context: Context,
        videoFile: File,
        positionMs: Long?
    ): Pair<AttachedImage, Double> = withContext(Dispatchers.IO) {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(videoFile.absolutePath)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 5000L
            val targetMs = if (positionMs == null) {
                max(0L, durationMs - 150L)
            } else {
                positionMs.coerceIn(0L, max(0L, durationMs - 50L))
            }
            val bitmap = retriever.getFrameAtTime(
                targetMs * 1000L,
                MediaMetadataRetriever.OPTION_CLOSEST
            ) ?: retriever.getFrameAtTime(
                targetMs * 1000L,
                MediaMetadataRetriever.OPTION_CLOSEST_SYNC
            ) ?: throw IOException("无法从视频提取该时刻画面")
            try {
                val sec = targetMs / 1000.0
                val attached = bitmapToAttachedImage(
                    context = context,
                    source = bitmap,
                    label = String.format("第 %.1f 秒画面", sec)
                )
                attached to sec
            } finally {
                bitmap.recycle()
            }
        } finally {
            runCatching { retriever.release() }
        }
    }

    /**
     * Generates a 4x2 contact sheet with 7 evenly-spaced frames and the 8th slot blank,
     * matching Realizer Cloud's REVIEW_USER_PROMPT specification.
     */
    suspend fun buildReviewContactSheet(
        context: Context,
        videoFile: File
    ): Pair<String, File> = withContext(Dispatchers.IO) {
        val retriever = MediaMetadataRetriever()
        val frames = mutableListOf<Bitmap>()
        try {
            retriever.setDataSource(videoFile.absolutePath)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull()?.coerceAtLeast(500L) ?: 5000L
            val count = 7
            for (i in 0 until count) {
                val fraction = (i + 0.5) / count.toDouble()
                val tsUs = (durationMs * fraction * 1000.0).toLong()
                val bmp = retriever.getFrameAtTime(tsUs, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                    ?: retriever.getFrameAtTime(tsUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (bmp != null) frames.add(bmp)
            }
            if (frames.isEmpty()) throw IOException("无法抽样视频帧")

            val first = frames.first()
            val cellW = 384
            val cellH = max(180, (cellW * first.height / max(1, first.width)).coerceAtMost(420))
            val gap = 6
            val cols = 4
            val rows = 2
            val sheetW = cols * cellW + (cols + 1) * gap
            val sheetH = rows * cellH + (rows + 1) * gap

            val sheet = Bitmap.createBitmap(sheetW, sheetH, Bitmap.Config.ARGB_8888)
            val canvas = Canvas(sheet)
            canvas.drawColor(Color.rgb(12, 13, 15))
            val paint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
            val badgeBg = Paint().apply { color = Color.argb(175, 0, 0, 0) }
            val badgeText = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                textSize = 22f
            }

            frames.take(7).forEachIndexed { idx, bmp ->
                val col = idx % cols
                val row = idx / cols
                val left = gap + col * (cellW + gap)
                val top = gap + row * (cellH + gap)
                val dst = Rect(left, top, left + cellW, top + cellH)
                canvas.drawBitmap(bmp, null, dst, paint)
                canvas.drawRect(left + 8f, top + 8f, left + 44f, top + 38f, badgeBg)
                canvas.drawText("#${idx + 1}", left + 14f, top + 30f, badgeText)
            }

            val jpegBytes = ByteArrayOutputStream().use { out ->
                sheet.compress(Bitmap.CompressFormat.JPEG, 82, out)
                out.toByteArray()
            }
            sheet.recycle()

            val file = File(cacheDir(context), "sheet_${System.currentTimeMillis()}.jpg")
            file.writeBytes(jpegBytes)
            val dataUrl = "data:image/jpeg;base64,${Base64.encodeToString(jpegBytes, Base64.NO_WRAP)}"
            dataUrl to file
        } finally {
            frames.forEach { it.recycle() }
            runCatching { retriever.release() }
        }
    }

    suspend fun saveVideoToGallery(
        context: Context,
        sourceFile: File,
        title: String
    ): String = withContext(Dispatchers.IO) {
        val safeTitle = title
            .replace(Regex("[^\\p{L}\\p{N}_-]"), "_")
            .take(36)
            .ifBlank { "realizer_clip" }
        val fileName = "${safeTitle}_${System.currentTimeMillis() / 1000}.mp4"

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, fileName)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                put(MediaStore.Video.Media.RELATIVE_PATH, "${Environment.DIRECTORY_MOVIES}/Realizer")
                put(MediaStore.Video.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw IOException("无法创建相册视频文件")
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    sourceFile.inputStream().use { input -> input.copyTo(out) }
                } ?: throw IOException("无法写入相册")
                values.clear()
                values.put(MediaStore.Video.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                "Movies/Realizer/$fileName"
            } catch (e: Exception) {
                resolver.delete(uri, null, null)
                throw e
            }
        } else {
            val dir = File(
                Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES),
                "Realizer"
            ).apply { mkdirs() }
            val target = File(dir, fileName)
            sourceFile.copyTo(target, overwrite = true)
            target.absolutePath
        }
    }

    fun formatDuration(seconds: Int): String {
        if (seconds <= 0) return ""
        val m = seconds / 60
        val s = seconds % 60
        return String.format("%d:%02d", m, s)
    }
}
