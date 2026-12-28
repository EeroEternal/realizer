package cloud.realizer.android.data

import com.google.gson.annotations.SerializedName

data class HealthInfo(
    val service: String = "Realizer",
    val provider: String = "FastH3-P2",
    val llm: String = "gemini-4-neon",
    val mode: String = "p2",
    @SerializedName("access_key_required") val accessKeyRequired: Boolean = false,
    @SerializedName("gemini_configured") val geminiConfigured: Boolean = true
) {
    val isHosted: Boolean get() = mode == "p2" && !accessKeyRequired
}

data class ShowcaseResponse(
    val videos: List<ShowcaseVideo> = emptyList()
)

data class ShowcaseVideo(
    val id: String = "",
    val title: String = "",
    val file: String = "",
    val description: String = "",
    @SerializedName("duration_s") val durationS: Int = 0,
    val url: String = "",
    val poster: String = "",
    val thumbnail: String? = null,
    val playback: String? = null,
    val alternate: String? = null,
    val collection: String? = null
) {
    val collectionName: String? get() = collection?.trim()?.takeIf { it.isNotEmpty() }
    val pinKey: String get() = id.ifBlank { url.ifBlank { file } }
}

data class SampleIdea(
    val kind: String = "single",
    val title: String = "",
    val prompt: String = "",
    val duration: Int = 5,
    val ratio: String = "16:9",
    val resolution: String = "768P",
    val movement: String = "",
    val lens: String = ""
)

data class SampleBatchResponse(
    val samples: List<SampleIdea> = emptyList()
)

data class ScreenplayResponse(
    val script: Screenplay? = null
)

data class Screenplay(
    val title: String = "",
    val logline: String = "",
    val actors: Map<String, ScreenplayActor> = emptyMap(),
    val scenes: Map<String, ScreenplayScene> = emptyMap(),
    val shots: List<ScreenplayShot> = emptyList()
)

data class ScreenplayActor(
    val appearance: String = "",
    val costume: String = ""
)

data class ScreenplayScene(
    val title: String = "",
    val setting: String = ""
)

data class ScreenplayDialogue(
    val actor: String = "",
    val text: String = ""
)

data class ScreenplayShot(
    val scene: String = "s1",
    val cast: List<String> = emptyList(),
    val action: String = "",
    val outcome: String = "",
    val lighting: String = "",
    val movement: String = "",
    @SerializedName("lens_mm") val lensMm: Int = 50,
    val dialogue: List<ScreenplayDialogue> = emptyList()
)

data class CompiledShot(
    val index: Int,
    val prompt: String,
    val movement: String,
    val lensMm: Int,
    val duration: Int,
    val action: String,
    val sceneTitle: String,
    val dialogueLine: String
)

data class CreateVideoRequest(
    val prompt: String,
    val duration: Int = 5,
    val ratio: String = "16:9",
    val resolution: String = "768P",
    val model: String = "MiniMax-H3-Highspeed",
    val region: String = "global",
    val movement: String? = null,
    val lensMm: Int? = null,
    val imageDataUrl: String? = null,
    val lastImageDataUrl: String? = null,
    val actorDataUrl: String? = null,
    val locationDataUrl: String? = null,
    val identity: String? = null
)

data class QueryResult(
    val status: String = "queued",
    val url: String? = null
)

data class CreationJob(
    val id: String,
    val title: String,
    val prompt: String,
    val status: String = "queued",
    val url: String? = null,
    val createdAt: Long = System.currentTimeMillis(),
    val region: String = "global",
    val duration: Int = 5,
    val ratio: String = "16:9",
    val resolution: String = "768P",
    val movement: String = "",
    val lensMm: Int? = null,
    val errorMessage: String? = null
) {
    val isPending: Boolean get() = status == "queued" || status == "running"
    val isSucceeded: Boolean get() = status == "succeeded" && !url.isNullOrBlank()
    val isFailed: Boolean get() = status == "failed" || status == "cancelled" || status == "expired"
    val pinKey: String get() = id
}

data class AppSettings(
    val baseUrl: String = "https://realizer.cloud",
    val accessKey: String = "",
    val apiKey: String = "",
    val region: String = "global",
    val model: String = "auto"
) {
    val normalizedBaseUrl: String
        get() = baseUrl.trim().ifBlank { "https://realizer.cloud" }.trimEnd('/')
}

enum class ImageMode(val label: String) {
    FRAMES("首帧 / 尾帧"),
    REFERENCES("人物 / 场景参考")
}

data class AttachedImage(
    val dataUrl: String,
    val previewPath: String,
    val label: String
)

data class PlayableVideo(
    val id: String,
    val title: String,
    val description: String,
    val primaryUrl: String,
    val alternateUrl: String? = null,
    val originalUrl: String,
    val posterUrl: String? = null,
    val durationS: Int = 0,
    val isCreation: Boolean = false,
    val region: String = "global"
) {
    val pinKey: String get() = id.ifBlank { originalUrl }
}

sealed interface FilmFilter {
    data object ALL : FilmFilter
    data object PINS : FilmFilter
    data class Collection(val name: String) : FilmFilter
}

sealed interface PageToken {
    data class Number(val page: Int) : PageToken
    data object Ellipsis : PageToken
}

data class GuidePreset(
    val id: Int,
    val heading: String,
    val howTo: String,
    val prompt: String,
    val kind: String,
    val duration: Int = 5,
    val ratio: String = "16:9",
    val resolution: String = "768P",
    val movement: String = "",
    val lensMm: Int? = null,
    val openDirector: Boolean = false,
    val openCamera: Boolean = false,
    val tip: String
)

data class MovementOption(val id: String, val label: String)
data class LensOption(val mm: Int?, val label: String)

object RealizerCatalog {
    val movements = listOf(
        MovementOption("", "自动"),
        MovementOption("locked", "固定机位"),
        MovementOption("push", "缓慢推进"),
        MovementOption("pull", "后拉揭景"),
        MovementOption("track", "侧向跟拍"),
        MovementOption("orbit", "弧形环绕"),
        MovementOption("crane", "升起俯瞰")
    )

    val lenses = listOf(
        LensOption(null, "自动"),
        LensOption(24, "24mm 广角"),
        LensOption(35, "35mm 环境"),
        LensOption(50, "50mm 标准"),
        LensOption(85, "85mm 人像")
    )

    val sampleModes = listOf(
        "single" to "电影单镜",
        "director" to "AI 导演短片",
        "portrait" to "竖屏人像",
        "scenic" to "广角场景"
    )

    val fallbackSamples = listOf(
        SampleIdea(
            kind = "single",
            title = "雨夜复古电车",
            prompt = "深夜下着细雨的老城街道，青石板路面映出暖黄路灯与红蓝霓虹倒影。穿浅米色长款风衣的短发女孩撑着透明长柄雨伞，提着牛皮纸点心盒小跑穿过雨幕赶向墨绿色复古电车，水花在鞋边溅起，细密雨声与清脆电车摇铃声清晰自然。",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "push",
            lens = "35"
        ),
        SampleIdea(
            kind = "director",
            title = "深夜面包房的猫",
            prompt = "凌晨三点的海边小镇面包房，年轻烘焙师阿禾刚烤出第一炉黄油可颂，推开木门通风时一只戴红铃铛的流浪三花猫溜了进来。阿禾掰下一小块温热面包放在窗台，三花猫衔起面包却没有立刻吃，而是回头示意他跟上。阿禾走出店门，看见巷口灯下还蜷着两只刚睁眼的小奶猫。",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "",
            lens = ""
        ),
        SampleIdea(
            kind = "portrait",
            title = "灯塔下的来信",
            prompt = "海边黄昏的礁石木屋窗前，穿深蓝针织毛衣的女孩迎着柔和橘红落日拆开一封泛黄信纸，海风吹起她的碎发。她抬眼看向窗外旋转的灯塔光束，嘴角浮现温柔笑意，轻声说：“原来你一直都在。”海浪拍岸与信纸翻动声轻柔清晰。",
            duration = 5,
            ratio = "9:16",
            resolution = "768P",
            movement = "locked",
            lens = "85"
        ),
        SampleIdea(
            kind = "scenic",
            title = "云海石桥破晓",
            prompt = "清晨破晓的群山云海之间，一座青苔石拱古桥横跨雾气缭绕的深谷，金色朝阳穿透云层洒在桥面与松林上。背着竹篓的旅人缓步走过石桥，几只白鹭振翅掠过桥下云雾，镜头从溪谷低机位缓缓升起越过桥栏展现壮阔山峦，伴随山谷风声与清脆鸟鸣。",
            duration = 6,
            ratio = "16:9",
            resolution = "768P",
            movement = "crane",
            lens = "24"
        ),
        SampleIdea(
            kind = "single",
            title = "霓虹修表工坊",
            prompt = "赛博朋克雨夜的二楼玻璃工坊，戴黄铜放大镜的老钟表匠用镊子将一枚发光蓝色微型齿轮放入悬浮怀表核心。齿轮咬合瞬间，表盘投射出细碎金色星轨全息光影，窗外全息广告牌流光划过桌面，精密滴答声与轻柔电流嗡鸣交织。",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "orbit",
            lens = "50"
        )
    )

    val pageSizes = listOf(16, 24, 48)
    const val MINE_PAGE_SIZE = 8

    val guidePresets = listOf(
        GuidePreset(
            id = 1,
            heading = "方式 1：AI 导演多镜自动编剧（Gemini 4 Neon → 逐镜生成）",
            howTo = "填入下方故事创意 → 展开「AI 导演多镜分镜」→ 选 4 镜 → 点「AI 生成分镜」，再依次点选第 1～4 镜生成视频。",
            prompt = "深夜十一点半，细雨中的老城电车站。穿浅米色风衣、留齐肩短发的年轻女孩林夏，手里提着一盒热气腾腾的桂花糕，在雨幕中奔向即将关门的墨绿色复古电车。车厢里暖黄灯光摇曳，靠窗坐着戴圆框眼镜的老人正抱着一只橘猫打盹。林夏上车收起透明雨伞时，橘猫跳到过道蹭她的鞋尖，老人笑着递给她一张纸巾。电车鸣响清脆的铃声，缓缓驶入霓虹倒映的雨夜长街。",
            kind = "director",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "",
            lensMm = null,
            openDirector = true,
            openCamera = false,
            tip = "已载入方式 1 示例：在「AI 导演多镜分镜」选择 4 镜，点击「AI 生成分镜」即可逐镜拍摄。"
        ),
        GuidePreset(
            id = 2,
            heading = "方式 2：单镜纯文生视频（T2V + 镜头语言 + 原生声音）",
            howTo = "时长 5 秒、画幅 16:9、清晰度 768P，运镜选缓慢推进、镜头选 35mm 环境，直接点「生成视频」。",
            prompt = "深夜下着细雨的老城街道，青石板路面映出暖黄路灯与红蓝霓虹倒影。穿浅米色长款风衣的二十岁短发女孩林夏，撑着透明长柄雨伞，左手提着牛皮纸点心盒，小跑穿过雨幕赶向街角停靠的墨绿色复古电车。水花在鞋边溅起，电车车厢透出温暖橘黄灯光，车顶雨滴滑落。电影胶片质感，浅景深，细密雨声与清脆的电车摇铃声清晰自然。",
            kind = "single",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "push",
            lensMm = 35,
            openDirector = false,
            openCamera = true,
            tip = "已载入方式 2 示例（5 秒 · 16:9 · 35mm 缓慢推进）：直接点底部「生成视频」即可。"
        ),
        GuidePreset(
            id = 3,
            heading = "方式 3：尾帧接拍下一镜（I2V 连续镜头）",
            howTo = "在播放视频时点「尾帧接拍下一镜」（或「当前帧接拍」），系统自动抽取画面作为首帧，再填入下方提示词继续拍摄。",
            prompt = "女孩林夏跨上电车踏板走进温暖的木质车厢，顺手收起透明雨伞抖落水珠。她抬头看向车厢深处，轻轻喘了口气露出放松的微笑，低声说：“还好赶上了。”车门缓缓合上，窗外雨丝划过玻璃，车厢内柔和的钨丝灯光照亮她被雨打湿的发梢，伴随轻微的车厢启动低鸣与雨打车窗声。",
            kind = "single",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "track",
            lensMm = 50,
            openDirector = false,
            openCamera = true,
            tip = "已载入方式 3 接拍提示词（50mm 侧向跟拍）：可配合播放器「尾帧接拍下一镜」使用。"
        ),
        GuidePreset(
            id = 4,
            heading = "方式 4：人物/场景参考图一致性生成（Ref2VA）",
            howTo = "在「镜头与参考图」中切换「人物 / 场景参考」，上传人物照（可选场景图）并填写角色名与外貌，搭配 85mm 固定机位生成。",
            prompt = "暖黄灯光摇曳的复古电车靠窗座位，林夏坐在木质长椅上，轻轻打开腿上的牛皮纸盒，微弱热气升腾。一只胖乎乎的橘白短毛猫跳上邻座好奇地凑近嗅了嗅，林夏忍俊不禁，伸手轻抚猫头，低声温柔地说：“你也饿了吗？”窗外霓虹光斑随车流缓缓滑过她的侧脸，眼神清澈自然，伴随柔和的铁轨律动声与猫咪轻呼噜声。",
            kind = "portrait",
            duration = 5,
            ratio = "16:9",
            resolution = "768P",
            movement = "locked",
            lensMm = 85,
            openDirector = false,
            openCamera = true,
            tip = "已载入方式 4 示例（85mm 固定机位）：请在下方上传人物/场景参考图后点击「生成视频」。"
        )
    )

    fun <T> sortByPinned(items: List<T>, pinnedKeys: List<String>, keyOf: (T) -> String): List<T> {
        if (pinnedKeys.isEmpty() || items.size <= 1) return items
        val rank = HashMap<String, Int>(pinnedKeys.size)
        pinnedKeys.forEachIndexed { idx, key -> rank[key] = idx }
        return items.withIndex()
            .sortedWith(compareBy<IndexedValue<T>> { rank[keyOf(it.value)] ?: Int.MAX_VALUE }.thenBy { it.index })
            .map { it.value }
    }

    fun buildPageItems(current: Int, total: Int): List<PageToken> {
        if (total <= 1) return emptyList()
        if (total <= 7) return (1..total).map { PageToken.Number(it) }
        val out = mutableListOf<PageToken>(PageToken.Number(1))
        val start = maxOf(2, current - 1)
        val end = minOf(total - 1, current + 1)
        if (start > 2) out.add(PageToken.Ellipsis)
        for (p in start..end) out.add(PageToken.Number(p))
        if (end < total - 1) out.add(PageToken.Ellipsis)
        out.add(PageToken.Number(total))
        return out
    }
}
