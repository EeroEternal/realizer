package cloud.realizer.android.data

import com.google.gson.Gson
import com.google.gson.JsonObject
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.File
import java.io.IOException
import java.util.concurrent.TimeUnit
import kotlin.math.abs

class RealizerApi {
    private val gson = Gson()
    private val jsonMediaType = "application/json; charset=utf-8".toMediaType()

    val httpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .writeTimeout(90, TimeUnit.SECONDS)
        .followRedirects(true)
        .build()

    fun resolveUrl(baseUrl: String, pathOrUrl: String?): String {
        if (pathOrUrl.isNullOrBlank()) return ""
        if (pathOrUrl.startsWith("http://") || pathOrUrl.startsWith("https://")) return pathOrUrl
        val base = baseUrl.trim().trimEnd('/')
        return if (pathOrUrl.startsWith("/")) "$base$pathOrUrl" else "$base/$pathOrUrl"
    }

    private fun originOf(baseUrl: String): String {
        val parsed = baseUrl.toHttpUrlOrNull() ?: return baseUrl.trimEnd('/')
        val defaultPort = (parsed.scheme == "https" && parsed.port == 443) ||
            (parsed.scheme == "http" && parsed.port == 80)
        return if (defaultPort) {
            "${parsed.scheme}://${parsed.host}"
        } else {
            "${parsed.scheme}://${parsed.host}:${parsed.port}"
        }
    }

    private fun Request.Builder.withRealizerHeaders(
        settings: AppSettings,
        health: HealthInfo?,
        includeOrigin: Boolean = true
    ): Request.Builder {
        val base = settings.normalizedBaseUrl
        if (includeOrigin) {
            header("Origin", originOf(base))
        }
        val mode = health?.mode ?: "p2"
        if (mode == "p2") {
            if (settings.accessKey.isNotBlank()) {
                header("X-Realizer-Key", settings.accessKey.trim())
            }
        } else if (settings.apiKey.isNotBlank()) {
            header("Authorization", "Bearer ${settings.apiKey.trim()}")
        }
        return this
    }

    private fun parseError(body: String?, fallback: String): String {
        if (body.isNullOrBlank()) return fallback
        return try {
            val obj = gson.fromJson(body, JsonObject::class.java)
            obj?.get("detail")?.asString?.takeIf { it.isNotBlank() } ?: fallback
        } catch (_: Exception) {
            fallback
        }
    }

    suspend fun fetchHealth(settings: AppSettings): HealthInfo = withContext(Dispatchers.IO) {
        val req = Request.Builder()
            .url("${settings.normalizedBaseUrl}/api/health")
            .get()
            .build()
        httpClient.newCall(req).execute().use { res ->
            val body = res.body?.string().orEmpty()
            if (!res.isSuccessful) {
                throw IOException(parseError(body, "服务连接失败 (HTTP ${res.code})"))
            }
            gson.fromJson(body, HealthInfo::class.java) ?: HealthInfo()
        }
    }

    suspend fun fetchShowcase(settings: AppSettings): List<ShowcaseVideo> = withContext(Dispatchers.IO) {
        val req = Request.Builder()
            .url("${settings.normalizedBaseUrl}/api/showcase")
            .get()
            .build()
        httpClient.newCall(req).execute().use { res ->
            val body = res.body?.string().orEmpty()
            if (!res.isSuccessful) {
                throw IOException(parseError(body, "片单加载失败 (HTTP ${res.code})"))
            }
            val parsed = gson.fromJson(body, ShowcaseResponse::class.java)
            parsed?.videos ?: emptyList()
        }
    }

    suspend fun fetchSampleBatch(settings: AppSettings, health: HealthInfo?): List<SampleIdea> =
        withContext(Dispatchers.IO) {
            val payload = JsonObject().apply { addProperty("batch", true) }
            val req = Request.Builder()
                .url("${settings.normalizedBaseUrl}/api/h3/sample")
                .withRealizerHeaders(settings, health)
                .post(gson.toJson(payload).toRequestBody(jsonMediaType))
                .build()
            httpClient.newCall(req).execute().use { res ->
                val body = res.body?.string().orEmpty()
                if (!res.isSuccessful) {
                    throw IOException(parseError(body, "灵感生成失败 (HTTP ${res.code})"))
                }
                gson.fromJson(body, SampleBatchResponse::class.java)?.samples ?: emptyList()
            }
        }

    suspend fun writeScreenplay(
        settings: AppSettings,
        health: HealthInfo?,
        idea: String,
        shots: Int,
        duration: Int
    ): Screenplay = withContext(Dispatchers.IO) {
        val payload = JsonObject().apply {
            addProperty("idea", idea.trim())
            addProperty("shots", shots)
            addProperty("duration", duration)
            addProperty("region", settings.region)
        }
        val req = Request.Builder()
            .url("${settings.normalizedBaseUrl}/api/h3/write")
            .withRealizerHeaders(settings, health)
            .post(gson.toJson(payload).toRequestBody(jsonMediaType))
            .build()
        httpClient.newCall(req).execute().use { res ->
            val body = res.body?.string().orEmpty()
            if (!res.isSuccessful) {
                throw IOException(parseError(body, "AI 导演分镜失败 (HTTP ${res.code})"))
            }
            val parsed = gson.fromJson(body, ScreenplayResponse::class.java)?.script
                ?: throw IOException("分镜结果为空，请重试")
            parsed
        }
    }

    suspend fun createVideo(
        settings: AppSettings,
        health: HealthInfo?,
        reqData: CreateVideoRequest
    ): String = withContext(Dispatchers.IO) {
        val payload = JsonObject().apply {
            addProperty("prompt", reqData.prompt.trim())
            addProperty("model", reqData.model)
            addProperty("resolution", reqData.resolution)
            addProperty("duration", reqData.duration)
            addProperty("ratio", reqData.ratio)
            addProperty("region", reqData.region)
            if (!reqData.movement.isNullOrBlank()) addProperty("movement", reqData.movement)
            if (reqData.lensMm != null) addProperty("lens_mm", reqData.lensMm)
            if (!reqData.imageDataUrl.isNullOrBlank()) addProperty("image", reqData.imageDataUrl)
            if (!reqData.lastImageDataUrl.isNullOrBlank()) addProperty("last_image", reqData.lastImageDataUrl)
            if (!reqData.actorDataUrl.isNullOrBlank()) addProperty("actor", reqData.actorDataUrl)
            if (!reqData.locationDataUrl.isNullOrBlank()) addProperty("location", reqData.locationDataUrl)
            if (!reqData.identity.isNullOrBlank() && !reqData.actorDataUrl.isNullOrBlank()) {
                addProperty("identity", reqData.identity.trim().take(300))
            }
        }
        val req = Request.Builder()
            .url("${settings.normalizedBaseUrl}/api/h3/create")
            .withRealizerHeaders(settings, health)
            .post(gson.toJson(payload).toRequestBody(jsonMediaType))
            .build()
        httpClient.newCall(req).execute().use { res ->
            val body = res.body?.string().orEmpty()
            if (!res.isSuccessful) {
                throw IOException(parseError(body, "提交生成失败 (HTTP ${res.code})"))
            }
            val obj = gson.fromJson(body, JsonObject::class.java)
            obj?.get("id")?.asString?.takeIf { it.isNotBlank() }
                ?: throw IOException("服务未返回任务编号")
        }
    }

    suspend fun queryVideo(
        settings: AppSettings,
        health: HealthInfo?,
        id: String,
        region: String
    ): QueryResult = withContext(Dispatchers.IO) {
        val payload = JsonObject().apply {
            addProperty("id", id)
            addProperty("region", region)
        }
        val req = Request.Builder()
            .url("${settings.normalizedBaseUrl}/api/h3/query")
            .withRealizerHeaders(settings, health)
            .post(gson.toJson(payload).toRequestBody(jsonMediaType))
            .build()
        httpClient.newCall(req).execute().use { res ->
            val body = res.body?.string().orEmpty()
            if (!res.isSuccessful) {
                throw IOException(parseError(body, "查询任务失败 (HTTP ${res.code})"))
            }
            gson.fromJson(body, QueryResult::class.java) ?: QueryResult()
        }
    }

    suspend fun reviewContactSheet(
        settings: AppSettings,
        health: HealthInfo?,
        sheetDataUrl: String
    ): String = withContext(Dispatchers.IO) {
        val payload = JsonObject().apply {
            addProperty("sheet", sheetDataUrl)
            addProperty("region", settings.region)
        }
        val req = Request.Builder()
            .url("${settings.normalizedBaseUrl}/api/h3/review")
            .withRealizerHeaders(settings, health)
            .post(gson.toJson(payload).toRequestBody(jsonMediaType))
            .build()
        httpClient.newCall(req).execute().use { res ->
            val body = res.body?.string().orEmpty()
            if (!res.isSuccessful) {
                throw IOException(parseError(body, "AI 评审失败 (HTTP ${res.code})"))
            }
            val obj = gson.fromJson(body, JsonObject::class.java)
            obj?.get("review")?.asString?.takeIf { it.isNotBlank() }
                ?: throw IOException("AI 评审返回为空")
        }
    }

    suspend fun downloadVideoToFile(
        settings: AppSettings,
        health: HealthInfo?,
        video: PlayableVideo,
        destFile: File
    ): File = withContext(Dispatchers.IO) {
        val urls = listOfNotNull(
            video.originalUrl.takeIf { it.isNotBlank() },
            video.primaryUrl.takeIf { it.isNotBlank() },
            video.alternateUrl?.takeIf { it.isNotBlank() }
        ).distinct()

        var lastErr: Exception? = null
        for (url in urls) {
            try {
                val req = Request.Builder().url(url).get().build()
                httpClient.newCall(req).execute().use { res ->
                    if (!res.isSuccessful) throw IOException("HTTP ${res.code}")
                    val body = res.body ?: throw IOException("空响应")
                    destFile.parentFile?.mkdirs()
                    destFile.outputStream().use { out -> body.byteStream().copyTo(out) }
                    if (destFile.length() > 1024) return@withContext destFile
                }
            } catch (e: Exception) {
                lastErr = e
            }
        }

        // Fallback via /api/h3/asset for user creations
        if (video.isCreation) {
            val payload = JsonObject().apply {
                addProperty("id", video.id)
                addProperty("region", video.region)
            }
            val req = Request.Builder()
                .url("${settings.normalizedBaseUrl}/api/h3/asset")
                .withRealizerHeaders(settings, health)
                .post(gson.toJson(payload).toRequestBody(jsonMediaType))
                .build()
            httpClient.newCall(req).execute().use { res ->
                if (!res.isSuccessful) {
                    throw IOException(parseError(res.body?.string(), "视频下载失败 (HTTP ${res.code})"))
                }
                val body = res.body ?: throw IOException("空视频文件")
                destFile.parentFile?.mkdirs()
                destFile.outputStream().use { out -> body.byteStream().copyTo(out) }
                return@withContext destFile
            }
        }

        throw lastErr ?: IOException("无法下载视频文件")
    }

    companion object {
        private val movementRules = listOf(
            Regex("固定|静止|locked|static", RegexOption.IGNORE_CASE) to "locked",
            Regex("环绕|弧形|orbit", RegexOption.IGNORE_CASE) to "orbit",
            Regex("后拉|拉远|pull", RegexOption.IGNORE_CASE) to "pull",
            Regex("升起|升降|摇臂|crane", RegexOption.IGNORE_CASE) to "crane",
            Regex("跟随|跟拍|横移|track", RegexOption.IGNORE_CASE) to "track",
            Regex("推近|推进|push", RegexOption.IGNORE_CASE) to "push"
        )
        private val validLenses = listOf(24, 35, 50, 85)

        fun compileScreenplayShots(script: Screenplay, duration: Int): List<CompiledShot> {
            return script.shots.mapIndexed { idx, s ->
                val scene = script.scenes[s.scene]
                val castLines = s.cast.mapNotNull { name ->
                    val actor = script.actors[name] ?: return@mapNotNull null
                    "$name，${actor.appearance}，${actor.costume}"
                }
                val matchedMovement = movementRules.firstOrNull { (regex, _) ->
                    regex.containsMatchIn(s.movement)
                }?.second ?: ""
                val dialogueLines = s.dialogue.map { d ->
                    "${d.actor}说：“${d.text}”。保留台词原语言，嘴形与发音同步。"
                }
                val parts = buildList {
                    scene?.setting?.takeIf { it.isNotBlank() }?.let { add(it) }
                    addAll(castLines)
                    if (s.action.isNotBlank()) add(s.action)
                    if (s.lighting.isNotBlank()) add(s.lighting)
                    addAll(dialogueLines)
                    if (matchedMovement.isEmpty() && s.movement.isNotBlank()) add(s.movement)
                    if (s.outcome.isNotBlank()) add("结尾：${s.outcome}")
                }
                val nearestLens = validLenses.minByOrNull { abs(it - s.lensMm) } ?: 50
                CompiledShot(
                    index = idx,
                    prompt = parts.joinToString("\n").take(6700),
                    movement = matchedMovement,
                    lensMm = nearestLens,
                    duration = duration,
                    action = s.action,
                    sceneTitle = scene?.title ?: "场景 ${idx + 1}",
                    dialogueLine = s.dialogue.firstOrNull()?.let { "${it.actor}：${it.text}" } ?: ""
                )
            }
        }

        fun selectAutoModel(
            prompt: String,
            duration: Int,
            movement: String,
            lensMm: Int?,
            hasActor: Boolean
        ): String {
            val standard = "MiniMax-H3"
            val fast = "MiniMax-H3-Highspeed"
            if (hasActor || lensMm == 85 ||
                Regex("对白|开口|说道|说话|特写|[“”\"]|dialogue|close.up", RegexOption.IGNORE_CASE).containsMatchIn(prompt)
            ) {
                return standard
            }
            if (duration >= 10 || movement == "orbit" || movement == "crane" ||
                Regex("追逐|奔跑|爆炸|追车|fight|chase", RegexOption.IGNORE_CASE).containsMatchIn(prompt)
            ) {
                return standard
            }
            return fast
        }
    }
}
