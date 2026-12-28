package cloud.realizer.android.ui

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import cloud.realizer.android.data.*
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File

enum class MainTab(val label: String) {
    DISCOVER("发现"),
    CREATE("创作"),
    LIBRARY("我的")
}

data class PlayerUiState(
    val video: PlayableVideo,
    val useOriginalQuality: Boolean = false,
    val busyAction: String? = null,
    val statusMessage: String? = null,
    val contactSheetPath: String? = null,
    val contactSheetDataUrl: String? = null,
    val reviewText: String? = null,
    val reviewLoading: Boolean = false
)

data class RealizerUiState(
    val activeTab: MainTab = MainTab.DISCOVER,
    val settings: AppSettings = AppSettings(),
    val health: HealthInfo? = null,
    val healthLoading: Boolean = false,
    val healthError: String? = null,
    val showSettingsDialog: Boolean = false,

    // Discover / Showcase
    val showcase: List<ShowcaseVideo> = emptyList(),
    val showcaseLoading: Boolean = false,
    val showcaseError: String? = null,
    val featuredIndex: Int = 0,
    val pinnedKeys: List<String> = emptyList(),
    val filmFilter: FilmFilter = FilmFilter.ALL,
    val searchQuery: String = "",
    val pageSize: Int = 24,
    val currentPage: Int = 1,

    // Create Studio
    val showGuideDialog: Boolean = false,
    val prompt: String = "",
    val duration: Int = 5,
    val ratio: String = "16:9",
    val resolution: String = "768P",
    val movement: String = "",
    val lensMm: Int? = null,
    val imageMode: ImageMode = ImageMode.FRAMES,
    val slot1Image: AttachedImage? = null,
    val slot2Image: AttachedImage? = null,
    val actorName: String = "",
    val actorAppearance: String = "",
    val showCameraSection: Boolean = false,
    val showDirectorSection: Boolean = false,

    // AI Samples
    val sampleLoading: Boolean = false,
    val activeSampleKind: String? = null,
    val sampleTip: String = "不知道写什么？点上方灵感标签一键生成电影级提示词。",

    // AI Director Storyboard
    val shotCount: Int = 4,
    val screenplayTitle: String = "",
    val screenplayLogline: String = "",
    val compiledShots: List<CompiledShot> = emptyList(),
    val activeShotIndex: Int = -1,
    val directorLoading: Boolean = false,

    // Submission
    val submitting: Boolean = false,
    val createError: String? = null,

    // My Creations
    val jobs: List<CreationJob> = emptyList(),
    val minePage: Int = 1,

    // Player
    val player: PlayerUiState? = null,

    // Transient Toast/Snackbar
    val snackbarMessage: String? = null
) {
    val isAdaptiveRatio: Boolean
        get() = imageMode == ImageMode.FRAMES && (slot1Image != null || slot2Image != null)

    val effectiveDurations: List<Int>
        get() = if (health?.mode == "p2") listOf(5, 6, 8, 10, 12) else listOf(4, 5, 6, 8, 10, 12, 15)

    val pendingJobCount: Int
        get() = jobs.count { it.isPending }

    fun isPinned(key: String): Boolean = key.isNotBlank() && pinnedKeys.contains(key)

    val pinnedShowcaseCount: Int
        get() = showcase.count { isPinned(it.pinKey) }

    val filteredShowcase: List<ShowcaseVideo>
        get() {
            val base = when (filmFilter) {
                FilmFilter.ALL -> showcase
                FilmFilter.PINS -> showcase.filter { isPinned(it.pinKey) }
                is FilmFilter.Collection -> showcase.filter { it.collectionName == filmFilter.name }
            }
            val q = searchQuery.trim().lowercase()
            val searched = if (q.isBlank()) {
                base
            } else {
                base.filter {
                    it.title.lowercase().contains(q) || it.description.lowercase().contains(q)
                }
            }
            return RealizerCatalog.sortByPinned(searched, pinnedKeys) { it.pinKey }
        }

    val showcaseTotalPages: Int
        get() = maxOf(1, (filteredShowcase.size + pageSize - 1) / pageSize)

    val safeCurrentPage: Int
        get() = currentPage.coerceIn(1, showcaseTotalPages)

    val pagedShowcase: List<ShowcaseVideo>
        get() {
            val list = filteredShowcase
            val start = (safeCurrentPage - 1) * pageSize
            if (start >= list.size) return emptyList()
            return list.subList(start, minOf(start + pageSize, list.size))
        }

    val orderedJobs: List<CreationJob>
        get() = RealizerCatalog.sortByPinned(jobs, pinnedKeys) { it.pinKey }

    val mineTotalPages: Int
        get() = maxOf(1, (orderedJobs.size + RealizerCatalog.MINE_PAGE_SIZE - 1) / RealizerCatalog.MINE_PAGE_SIZE)

    val safeMinePage: Int
        get() = minePage.coerceIn(1, mineTotalPages)

    val pagedJobs: List<CreationJob>
        get() {
            val list = orderedJobs
            val start = (safeMinePage - 1) * RealizerCatalog.MINE_PAGE_SIZE
            if (start >= list.size) return emptyList()
            return list.subList(start, minOf(start + RealizerCatalog.MINE_PAGE_SIZE, list.size))
        }
}

class RealizerViewModel(application: Application) : AndroidViewModel(application) {
    val api = RealizerApi()
    private val store = LocalStore(application)
    private val _uiState = MutableStateFlow(RealizerUiState())
    val uiState: StateFlow<RealizerUiState> = _uiState.asStateFlow()

    private val samplePool = ArrayDeque<SampleIdea>()
    private var prefetchJob: Job? = null
    private val activePollers = mutableMapOf<String, Job>()
    private var lastFallbackIdx = -1

    init {
        val savedSettings = store.loadSettings()
        val savedJobs = store.loadJobs()
        val savedPins = store.loadPinnedKeys()
        val savedPageSize = store.loadPageSize()
        _uiState.update {
            it.copy(
                settings = savedSettings,
                jobs = savedJobs,
                pinnedKeys = savedPins,
                pageSize = savedPageSize
            )
        }
        refreshAll()
        resumePendingPolls()
    }

    fun selectTab(tab: MainTab) {
        _uiState.update { it.copy(activeTab = tab) }
        if (tab == MainTab.CREATE && samplePool.size < 2) {
            prefetchSamples()
        }
    }

    fun openSettings(open: Boolean) {
        _uiState.update { it.copy(showSettingsDialog = open) }
    }

    fun clearSnackbar() {
        _uiState.update { it.copy(snackbarMessage = null) }
    }

    fun notify(message: String) {
        showToast(message)
    }

    private fun showToast(message: String) {
        _uiState.update { it.copy(snackbarMessage = message) }
    }

    fun saveSettings(newSettings: AppSettings) {
        val cleaned = newSettings.copy(
            baseUrl = newSettings.baseUrl.trim().ifBlank { "https://realizer.cloud" }.trimEnd('/'),
            accessKey = newSettings.accessKey.trim(),
            apiKey = newSettings.apiKey.trim()
        )
        store.saveSettings(cleaned)
        _uiState.update { it.copy(settings = cleaned, showSettingsDialog = false) }
        refreshAll()
        resumePendingPolls()
        showToast("设置已保存")
    }

    fun refreshAll() {
        refreshHealth()
        refreshShowcase()
    }

    fun refreshHealth() {
        viewModelScope.launch {
            _uiState.update { it.copy(healthLoading = true, healthError = null) }
            try {
                val info = api.fetchHealth(_uiState.value.settings)
                _uiState.update {
                    val safeDuration = if (info.mode == "p2") it.duration.coerceIn(5, 14) else it.duration
                    it.copy(
                        health = info,
                        healthLoading = false,
                        healthError = null,
                        duration = safeDuration
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        healthLoading = false,
                        healthError = e.message ?: "无法连接服务"
                    )
                }
            }
        }
    }

    fun refreshShowcase() {
        viewModelScope.launch {
            _uiState.update { it.copy(showcaseLoading = true, showcaseError = null) }
            try {
                val list = api.fetchShowcase(_uiState.value.settings)
                _uiState.update {
                    it.copy(
                        showcase = list,
                        filmFilter = when (val current = it.filmFilter) {
                            is FilmFilter.Collection -> if (list.any { film -> film.collectionName == current.name }) current else FilmFilter.ALL
                            else -> current
                        },
                        showcaseLoading = false,
                        showcaseError = null,
                        featuredIndex = if (list.isEmpty()) 0 else it.featuredIndex.coerceIn(0, list.lastIndex)
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        showcaseLoading = false,
                        showcaseError = e.message ?: "片单加载失败"
                    )
                }
            }
        }
    }

    fun stepFeatured(delta: Int) {
        _uiState.update { s ->
            if (s.showcase.isEmpty()) s
            else {
                val next = ((s.featuredIndex + delta) % s.showcase.size + s.showcase.size) % s.showcase.size
                s.copy(featuredIndex = next)
            }
        }
    }

    // --- Pins, Filter, Search, Pagination ---
    fun togglePin(key: String) {
        if (key.isBlank()) return
        val wasPinned = _uiState.value.pinnedKeys.contains(key)
        val next = if (wasPinned) {
            _uiState.value.pinnedKeys.filterNot { it == key }
        } else {
            listOf(key) + _uiState.value.pinnedKeys
        }
        store.savePinnedKeys(next)
        _uiState.update { s ->
            val updated = s.copy(pinnedKeys = next)
            updated.copy(
                currentPage = updated.safeCurrentPage,
                minePage = updated.safeMinePage
            )
        }
        showToast(if (wasPinned) "已取消置顶" else "已置顶到最前")
    }

    fun setFilmFilter(filter: FilmFilter) {
        _uiState.update { it.copy(filmFilter = filter, currentPage = 1) }
    }

    fun updateSearchQuery(query: String) {
        _uiState.update { it.copy(searchQuery = query, currentPage = 1) }
    }

    fun setPageSize(size: Int) {
        if (size !in RealizerCatalog.pageSizes) return
        store.savePageSize(size)
        _uiState.update { it.copy(pageSize = size, currentPage = 1) }
    }

    fun setCurrentPage(page: Int) {
        _uiState.update { s -> s.copy(currentPage = page.coerceIn(1, s.showcaseTotalPages)) }
    }

    fun setMinePage(page: Int) {
        _uiState.update { s -> s.copy(minePage = page.coerceIn(1, s.mineTotalPages)) }
    }

    fun openGuide(open: Boolean) {
        _uiState.update { it.copy(showGuideDialog = open) }
    }

    fun applyGuidePreset(preset: GuidePreset) {
        _uiState.update { s ->
            val safeDuration = if (s.health?.mode == "p2") preset.duration.coerceIn(5, 14) else preset.duration
            s.copy(
                showGuideDialog = false,
                activeTab = MainTab.CREATE,
                prompt = preset.prompt,
                duration = safeDuration,
                ratio = if (s.isAdaptiveRatio) s.ratio else preset.ratio,
                resolution = preset.resolution,
                movement = preset.movement,
                lensMm = preset.lensMm,
                shotCount = if (preset.kind == "director") 4 else s.shotCount,
                showDirectorSection = preset.openDirector,
                showCameraSection = preset.openCamera,
                sampleTip = preset.tip,
                createError = null
            )
        }
        showToast("已载入玩法示例")
    }

    fun resolveMediaUrl(pathOrUrl: String?): String =
        api.resolveUrl(_uiState.value.settings.normalizedBaseUrl, pathOrUrl)

    // --- Create Studio state updates ---
    fun updatePrompt(value: String) {
        _uiState.update { it.copy(prompt = value.take(7000), createError = null) }
    }

    fun updateDuration(value: Int) {
        _uiState.update { it.copy(duration = value) }
    }

    fun updateRatio(value: String) {
        _uiState.update { it.copy(ratio = value) }
    }

    fun updateResolution(value: String) {
        _uiState.update { it.copy(resolution = value) }
    }

    fun updateMovement(value: String) {
        _uiState.update { it.copy(movement = value) }
    }

    fun updateLens(value: Int?) {
        _uiState.update { it.copy(lensMm = value) }
    }

    fun toggleCameraSection() {
        _uiState.update { it.copy(showCameraSection = !it.showCameraSection) }
    }

    fun toggleDirectorSection() {
        _uiState.update { it.copy(showDirectorSection = !it.showDirectorSection) }
    }

    fun updateImageMode(mode: ImageMode) {
        _uiState.update { s ->
            if (s.imageMode == mode) s
            else s.copy(
                imageMode = mode,
                slot1Image = null,
                slot2Image = null,
                actorName = "",
                actorAppearance = ""
            )
        }
    }

    fun updateActorName(value: String) {
        _uiState.update { it.copy(actorName = value.take(48)) }
    }

    fun updateActorAppearance(value: String) {
        _uiState.update { it.copy(actorAppearance = value.take(240)) }
    }

    fun attachImageFromUri(slotIndex: Int, uri: Uri) {
        viewModelScope.launch {
            try {
                val label = when (_uiState.value.imageMode) {
                    ImageMode.FRAMES -> if (slotIndex == 0) "首帧" else "尾帧"
                    ImageMode.REFERENCES -> if (slotIndex == 0) "人物参考" else "场景参考"
                }
                val attached = MediaTools.uriToAttachedImage(getApplication(), uri, label)
                _uiState.update { s ->
                    if (slotIndex == 0) s.copy(slot1Image = attached, createError = null)
                    else s.copy(slot2Image = attached, createError = null)
                }
            } catch (e: Exception) {
                showToast(e.message ?: "图片读取失败")
            }
        }
    }

    fun removeAttachedImage(slotIndex: Int) {
        _uiState.update { s ->
            if (slotIndex == 0) s.copy(slot1Image = null, actorName = "", actorAppearance = "")
            else s.copy(slot2Image = null)
        }
    }

    fun resetCreateForm() {
        _uiState.update {
            it.copy(
                prompt = "",
                duration = 5,
                ratio = "16:9",
                resolution = "768P",
                movement = "",
                lensMm = null,
                slot1Image = null,
                slot2Image = null,
                actorName = "",
                actorAppearance = "",
                screenplayTitle = "",
                screenplayLogline = "",
                compiledShots = emptyList(),
                activeShotIndex = -1,
                activeSampleKind = null,
                createError = null
            )
        }
    }

    // --- AI Inspiration Samples ---
    private fun prefetchSamples() {
        if (prefetchJob?.isActive == true || samplePool.size >= 4) return
        prefetchJob = viewModelScope.launch {
            try {
                val state = _uiState.value
                val samples = api.fetchSampleBatch(state.settings, state.health)
                samples.forEach { if (it.prompt.isNotBlank()) samplePool.addLast(it) }
            } catch (_: Exception) {
                // Silent prefetch fallback
            }
        }
    }

    private fun popSample(kind: String): SampleIdea? {
        if (samplePool.isEmpty()) return null
        if (kind == "random") return samplePool.removeFirst()
        val idx = samplePool.indexOfFirst { it.kind == kind }
        if (idx >= 0) {
            val picked = samplePool[idx]
            samplePool.removeAt(idx)
            return picked
        }
        return null
    }

    private fun fallbackSample(kind: String): SampleIdea {
        val candidates = if (kind == "random") {
            RealizerCatalog.fallbackSamples
        } else {
            RealizerCatalog.fallbackSamples.filter { it.kind == kind }.ifEmpty { RealizerCatalog.fallbackSamples }
        }
        var pick = (candidates.indices).random()
        if (candidates.size > 1 && pick == lastFallbackIdx) {
            pick = (pick + 1) % candidates.size
        }
        lastFallbackIdx = pick
        return candidates[pick]
    }

    fun generateSample(kind: String = "random") {
        if (_uiState.value.sampleLoading) return
        val cached = popSample(kind)
        if (cached != null) {
            applySample(cached)
            if (samplePool.size <= 2) prefetchSamples()
            return
        }
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    sampleLoading = true,
                    sampleTip = "正在用 Gemini 4 Neon 实时创作灵感…"
                )
            }
            try {
                val state = _uiState.value
                val batch = api.fetchSampleBatch(state.settings, state.health)
                batch.forEach { if (it.prompt.isNotBlank()) samplePool.addLast(it) }
                val picked = popSample(kind) ?: popSample("random") ?: fallbackSample(kind)
                applySample(picked)
            } catch (_: Exception) {
                applySample(fallbackSample(kind))
            } finally {
                _uiState.update { it.copy(sampleLoading = false) }
            }
        }
    }

    private fun applySample(item: SampleIdea) {
        val tip = when (item.kind) {
            "director" -> "已生成短片创意《${item.title}》，点下方「AI 生成分镜」可拆成多镜逐个拍摄。"
            "portrait" -> "已生成竖屏人像《${item.title}》（9:16 · ${item.lens.ifBlank { "85" }}mm），可直接生成。"
            "scenic" -> "已生成广角场景《${item.title}》（${item.duration}秒 · ${item.lens.ifBlank { "24" }}mm），直接点生成体验运镜。"
            else -> "已生成单镜灵感《${item.title}》，可直接点「生成视频」；成片后还能接拍下一镜。"
        }
        _uiState.update { s ->
            val safeDuration = if (s.health?.mode == "p2") item.duration.coerceIn(5, 14) else item.duration
            s.copy(
                prompt = item.prompt,
                duration = safeDuration,
                ratio = item.ratio.ifBlank { "16:9" },
                resolution = item.resolution.ifBlank { "768P" },
                movement = item.movement,
                lensMm = item.lens.toIntOrNull(),
                activeSampleKind = item.kind,
                sampleTip = tip,
                showDirectorSection = item.kind == "director" || s.showDirectorSection,
                showCameraSection = item.movement.isNotBlank() || item.lens.isNotBlank() || s.showCameraSection,
                createError = null
            )
        }
    }

    // --- AI Director Screenplay ---
    fun updateShotCount(count: Int) {
        _uiState.update { it.copy(shotCount = count.coerceIn(1, 12)) }
    }

    fun generateStoryboard() {
        val state = _uiState.value
        val idea = state.prompt.trim()
        if (idea.isBlank() || idea.length > 1800) {
            _uiState.update { it.copy(createError = "请先在上方输入 1–1800 字的故事创意，再生成分镜。") }
            return
        }
        if (state.directorLoading) return
        viewModelScope.launch {
            _uiState.update { it.copy(directorLoading = true, createError = null) }
            try {
                val script = api.writeScreenplay(
                    settings = state.settings,
                    health = state.health,
                    idea = idea,
                    shots = state.shotCount,
                    duration = state.duration
                )
                val shots = RealizerApi.compileScreenplayShots(script, state.duration)
                _uiState.update {
                    it.copy(
                        directorLoading = false,
                        screenplayTitle = script.title,
                        screenplayLogline = script.logline,
                        compiledShots = shots,
                        activeShotIndex = -1,
                        showDirectorSection = true
                    )
                }
                showToast("已编写《${script.title}》共 ${shots.size} 镜，点击任意分镜即可载入拍摄")
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        directorLoading = false,
                        createError = e.message ?: "AI 导演编写分镜失败"
                    )
                }
            }
        }
    }

    fun selectCompiledShot(index: Int) {
        val state = _uiState.value
        val shot = state.compiledShots.getOrNull(index) ?: return
        _uiState.update {
            it.copy(
                activeShotIndex = index,
                prompt = shot.prompt,
                duration = shot.duration,
                movement = shot.movement,
                lensMm = shot.lensMm,
                showCameraSection = true,
                createError = null
            )
        }
        showToast("已载入第 ${index + 1} 镜，确认后点「生成视频」")
    }

    // --- Submit Generation & Background Polling ---
    fun submitVideoGeneration() {
        val state = _uiState.value
        val promptText = state.prompt.trim()
        if (promptText.isBlank()) {
            _uiState.update { it.copy(createError = "请输入画面描述，或先点上方 AI 随机灵感。") }
            return
        }
        if (state.submitting) return

        val needsApiKey = state.health != null && state.health.mode != "p2" && state.settings.apiKey.isBlank()
        if (needsApiKey) {
            _uiState.update { it.copy(createError = "当前服务为 BYOK 模式，请先在右上角设置中填写 MiniMax API Key。") }
            return
        }
        val needsAccessKey = state.health?.accessKeyRequired == true && state.settings.accessKey.isBlank()
        if (needsAccessKey) {
            _uiState.update { it.copy(createError = "该服务端已开启访问密钥，请先在右上角设置中填写 Access Key。") }
            return
        }

        val isFrames = state.imageMode == ImageMode.FRAMES
        val chosenModel = if (state.settings.model == "auto") {
            RealizerApi.selectAutoModel(
                prompt = promptText,
                duration = state.duration,
                movement = state.movement,
                lensMm = state.lensMm,
                hasActor = !isFrames && state.slot1Image != null
            )
        } else {
            state.settings.model
        }
        val identityText = if (!isFrames && state.slot1Image != null) {
            listOf(state.actorName.trim(), state.actorAppearance.trim())
                .filter { it.isNotBlank() }
                .joinToString("，")
                .takeIf { it.isNotBlank() }
        } else null

        val req = CreateVideoRequest(
            prompt = promptText,
            duration = state.duration,
            ratio = state.ratio,
            resolution = state.resolution,
            model = chosenModel,
            region = state.settings.region,
            movement = state.movement.takeIf { it.isNotBlank() },
            lensMm = state.lensMm,
            imageDataUrl = if (isFrames) state.slot1Image?.dataUrl else null,
            lastImageDataUrl = if (isFrames) state.slot2Image?.dataUrl else null,
            actorDataUrl = if (!isFrames) state.slot1Image?.dataUrl else null,
            locationDataUrl = if (!isFrames) state.slot2Image?.dataUrl else null,
            identity = identityText
        )

        viewModelScope.launch {
            _uiState.update { it.copy(submitting = true, createError = null) }
            try {
                val taskId = api.createVideo(state.settings, state.health, req)
                val shortTitle = if (state.activeShotIndex >= 0 && state.screenplayTitle.isNotBlank()) {
                    "${state.screenplayTitle} · 第${state.activeShotIndex + 1}镜"
                } else {
                    promptText.replace('\n', ' ').take(42)
                }
                val job = CreationJob(
                    id = taskId,
                    title = shortTitle,
                    prompt = promptText,
                    status = "queued",
                    region = state.settings.region,
                    duration = state.duration,
                    ratio = if (state.isAdaptiveRatio) "随图" else state.ratio,
                    resolution = state.resolution,
                    movement = state.movement,
                    lensMm = state.lensMm
                )
                val updatedJobs = listOf(job) + _uiState.value.jobs
                store.saveJobs(updatedJobs)
                _uiState.update {
                    it.copy(
                        submitting = false,
                        jobs = updatedJobs,
                        minePage = 1,
                        activeTab = MainTab.LIBRARY
                    )
                }
                showToast("已提交生成任务，正在后台渲染…")
                startPollingJob(job)
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        submitting = false,
                        createError = e.message ?: "提交失败，请稍后重试"
                    )
                }
            }
        }
    }

    fun resumePendingPolls() {
        _uiState.value.jobs.filter { it.isPending }.forEach { startPollingJob(it) }
    }

    fun startPollingJob(job: CreationJob) {
        if (activePollers[job.id]?.isActive == true) return
        activePollers[job.id] = viewModelScope.launch {
            try {
                var consecutiveErrors = 0
                while (true) {
                    val current = _uiState.value.jobs.find { it.id == job.id } ?: break
                    if (!current.isPending) break
                    try {
                        val res = api.queryVideo(
                            settings = _uiState.value.settings,
                            health = _uiState.value.health,
                            id = current.id,
                            region = current.region
                        )
                        consecutiveErrors = 0
                        updateJob(current.id) {
                            it.copy(
                                status = res.status,
                                url = res.url ?: it.url,
                                errorMessage = if (res.status == "failed") "视频生成失败" else null
                            )
                        }
                        if (res.status == "succeeded") {
                            showToast("《${current.title.take(16)}》生成完成！")
                            break
                        }
                        if (res.status != "queued" && res.status != "running") {
                            break
                        }
                    } catch (e: Exception) {
                        consecutiveErrors += 1
                        if (consecutiveErrors >= 5) {
                            updateJob(current.id) {
                                it.copy(errorMessage = e.message ?: "查询中断，点击重试")
                            }
                            break
                        }
                    }
                    delay(4000)
                }
            } finally {
                activePollers.remove(job.id)
            }
        }
    }

    private fun updateJob(id: String, transform: (CreationJob) -> CreationJob) {
        _uiState.update { s ->
            val next = s.jobs.map { if (it.id == id) transform(it) else it }
            store.saveJobs(next)
            s.copy(jobs = next)
        }
    }

    fun deleteJob(id: String) {
        activePollers.remove(id)?.cancel()
        _uiState.update { s ->
            val next = s.jobs.filterNot { it.id == id }
            store.saveJobs(next)
            s.copy(jobs = next)
        }
    }

    // --- Cinema Player & Post Actions ---
    fun playShowcaseVideo(video: ShowcaseVideo) {
        val primary = resolveMediaUrl(video.playback ?: video.url)
        val alternate = video.alternate?.let { resolveMediaUrl(it) }
        val original = resolveMediaUrl(video.url)
        val poster = resolveMediaUrl(video.poster.ifBlank { video.thumbnail })
        _uiState.update {
            it.copy(
                player = PlayerUiState(
                    video = PlayableVideo(
                        id = video.id.ifBlank { video.file },
                        title = video.title,
                        description = video.description,
                        primaryUrl = primary,
                        alternateUrl = alternate,
                        originalUrl = original,
                        posterUrl = poster.takeIf { p -> p.isNotBlank() },
                        durationS = video.durationS,
                        isCreation = false
                    )
                )
            )
        }
    }

    fun playCreationJob(job: CreationJob) {
        val videoUrl = job.url ?: return
        val resolved = resolveMediaUrl(videoUrl)
        _uiState.update {
            it.copy(
                player = PlayerUiState(
                    video = PlayableVideo(
                        id = job.id,
                        title = job.title,
                        description = job.prompt,
                        primaryUrl = resolved,
                        originalUrl = resolved,
                        durationS = job.duration,
                        isCreation = true,
                        region = job.region
                    )
                )
            )
        }
    }

    fun closePlayer() {
        _uiState.update { it.copy(player = null) }
    }

    fun togglePlayerQuality() {
        _uiState.update { s ->
            val p = s.player ?: return@update s
            s.copy(player = p.copy(useOriginalQuality = !p.useOriginalQuality))
        }
    }

    private suspend fun ensureCachedVideoFile(video: PlayableVideo): File {
        val safeId = video.id.replace(Regex("[^A-Za-z0-9_-]"), "_").take(64)
        val file = File(getApplication<Application>().cacheDir, "videos/$safeId.mp4")
        if (file.exists() && file.length() > 1024) return file
        return api.downloadVideoToFile(_uiState.value.settings, _uiState.value.health, video, file)
    }

    fun continueFromPlayerFrame(positionMs: Long?) {
        val currentPlayer = _uiState.value.player ?: return
        if (currentPlayer.busyAction != null) return
        viewModelScope.launch {
            _uiState.update { s ->
                s.copy(
                    player = s.player?.copy(
                        busyAction = "extract",
                        statusMessage = if (positionMs == null) "正在提取尾帧准备接拍…" else "正在提取当前画面…"
                    )
                )
            }
            try {
                val file = ensureCachedVideoFile(currentPlayer.video)
                val (attached, sec) = MediaTools.extractFrameFromVideo(getApplication(), file, positionMs)
                _uiState.update { s ->
                    s.copy(
                        player = null,
                        activeTab = MainTab.CREATE,
                        imageMode = ImageMode.FRAMES,
                        slot1Image = attached,
                        slot2Image = null,
                        showCameraSection = true,
                        sampleTip = String.format("已将第 %.1f 秒画面设为首帧，描述接下来的动作即可接拍下一镜。", sec),
                        createError = null
                    )
                }
                showToast("已提取画面为首帧，输入下一镜动作即可续拍")
            } catch (e: Exception) {
                _uiState.update { s ->
                    s.copy(
                        player = s.player?.copy(
                            busyAction = null,
                            statusMessage = "提取画面失败：${e.message ?: "请检查网络"}"
                        )
                    )
                }
            }
        }
    }

    fun runAiReviewOnPlayer() {
        val currentPlayer = _uiState.value.player ?: return
        if (currentPlayer.busyAction != null || currentPlayer.reviewLoading) return
        viewModelScope.launch {
            _uiState.update { s ->
                s.copy(
                    player = s.player?.copy(
                        busyAction = "review",
                        reviewLoading = true,
                        statusMessage = "正在抽取 7 帧画板并交由 AI 场记评审…"
                    )
                )
            }
            try {
                val file = ensureCachedVideoFile(currentPlayer.video)
                val (sheetDataUrl, sheetFile) = MediaTools.buildReviewContactSheet(getApplication(), file)
                _uiState.update { s ->
                    s.copy(
                        player = s.player?.copy(
                            contactSheetPath = sheetFile.absolutePath,
                            contactSheetDataUrl = sheetDataUrl,
                            statusMessage = "已生成 7 帧画板，Gemini 4 Neon 正在审片…"
                        )
                    )
                }
                val review = api.reviewContactSheet(_uiState.value.settings, _uiState.value.health, sheetDataUrl)
                _uiState.update { s ->
                    s.copy(
                        player = s.player?.copy(
                            busyAction = null,
                            reviewLoading = false,
                            statusMessage = null,
                            reviewText = review
                        )
                    )
                }
            } catch (e: Exception) {
                _uiState.update { s ->
                    s.copy(
                        player = s.player?.copy(
                            busyAction = null,
                            reviewLoading = false,
                            statusMessage = "AI 审片失败：${e.message ?: "请稍后重试"}"
                        )
                    )
                }
            }
        }
    }

    fun savePlayerVideoToGallery() {
        val currentPlayer = _uiState.value.player ?: return
        if (currentPlayer.busyAction != null) return
        viewModelScope.launch {
            _uiState.update { s ->
                s.copy(
                    player = s.player?.copy(
                        busyAction = "save",
                        statusMessage = "正在下载并保存到相册…"
                    )
                )
            }
            try {
                val file = ensureCachedVideoFile(currentPlayer.video)
                val savedPath = MediaTools.saveVideoToGallery(getApplication(), file, currentPlayer.video.title)
                _uiState.update { s ->
                    s.copy(
                        player = s.player?.copy(
                            busyAction = null,
                            statusMessage = "已保存到相册：$savedPath"
                        )
                    )
                }
                showToast("视频已保存到系统相册")
            } catch (e: Exception) {
                _uiState.update { s ->
                    s.copy(
                        player = s.player?.copy(
                            busyAction = null,
                            statusMessage = "保存失败：${e.message ?: "请检查存储空间"}"
                        )
                    )
                }
            }
        }
    }
}
