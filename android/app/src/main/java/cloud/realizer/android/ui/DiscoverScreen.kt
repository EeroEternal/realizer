package cloud.realizer.android.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import cloud.realizer.android.data.CreationJob
import cloud.realizer.android.data.FilmFilter
import cloud.realizer.android.data.MediaTools
import cloud.realizer.android.data.RealizerCatalog
import cloud.realizer.android.data.ShowcaseVideo
import cloud.realizer.android.ui.theme.RealizerColors
import coil.compose.AsyncImage
import kotlinx.coroutines.launch

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun DiscoverScreen(
    state: RealizerUiState,
    isWide: Boolean,
    resolveUrl: (String?) -> String,
    onStepFeatured: (Int) -> Unit,
    onPlayShowcase: (ShowcaseVideo) -> Unit,
    onPlayCreation: (CreationJob) -> Unit,
    onTogglePin: (String) -> Unit,
    onFilterChange: (FilmFilter) -> Unit,
    onSearchChange: (String) -> Unit,
    onPageSizeChange: (Int) -> Unit,
    onPageChange: (Int) -> Unit,
    onGoCreate: () -> Unit,
    onGoLibrary: () -> Unit,
    onRetry: () -> Unit
) {
    val gridColumns = if (isWide) 4 else 2
    val horizontalPad = if (isWide) 28.dp else 16.dp
    val gridState = rememberLazyGridState()
    val coroutineScope = rememberCoroutineScope()

    if (state.showcaseLoading && state.showcase.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                CircularProgressIndicator(color = RealizerColors.Mint)
                Text("正在加载精选电影…", color = RealizerColors.TextSecondary)
            }
        }
        return
    }

    if (state.showcaseError != null && state.showcase.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(14.dp)) {
                Icon(Icons.Rounded.CloudOff, contentDescription = null, tint = RealizerColors.TextMuted, modifier = Modifier.size(44.dp))
                Text(state.showcaseError, color = RealizerColors.TextSecondary)
                Button(
                    onClick = onRetry,
                    colors = ButtonDefaults.buttonColors(containerColor = RealizerColors.Mint, contentColor = RealizerColors.OnMint)
                ) {
                    Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("重新加载")
                }
            }
        }
        return
    }

    val filtered = state.filteredShowcase
    val paged = state.pagedShowcase
    val totalPages = state.showcaseTotalPages
    val currentPage = state.safeCurrentPage
    val isFiltered = state.searchQuery.isNotBlank() || state.filmFilter != FilmFilter.ALL
    val allVideosHeaderIndex = (if (state.showcase.isNotEmpty()) 1 else 0) + (if (state.jobs.isNotEmpty()) 1 else 0)

    LazyVerticalGrid(
        state = gridState,
        columns = GridCells.Fixed(gridColumns),
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(
            start = horizontalPad,
            end = horizontalPad,
            top = 12.dp,
            bottom = 32.dp
        ),
        horizontalArrangement = Arrangement.spacedBy(16.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp)
    ) {
        // Featured Hero Banner
        if (state.showcase.isNotEmpty()) {
            item(span = { GridItemSpan(gridColumns) }) {
                val featured = state.showcase[state.featuredIndex.coerceIn(0, state.showcase.lastIndex)]
                FeaturedHeroBanner(
                    video = featured,
                    index = state.featuredIndex,
                    total = state.showcase.size,
                    isWide = isWide,
                    posterUrl = resolveUrl(featured.poster.ifBlank { featured.thumbnail }),
                    onPlay = { onPlayShowcase(featured) },
                    onPrev = { onStepFeatured(-1) },
                    onNext = { onStepFeatured(1) },
                    onGoCreate = onGoCreate
                )
            }
        }

        // Quick strip of user's creations if any exist (pinned creations first)
        if (state.jobs.isNotEmpty()) {
            item(span = { GridItemSpan(gridColumns) }) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("我的最近创作", style = MaterialTheme.typography.titleLarge, color = RealizerColors.TextPrimary)
                            Text("${state.jobs.size}", style = MaterialTheme.typography.bodyMedium, color = RealizerColors.TextMuted)
                            if (state.pendingJobCount > 0) {
                                Surface(color = RealizerColors.MintDim, shape = RoundedCornerShape(999.dp)) {
                                    Text(
                                        "${state.pendingJobCount} 渲染中",
                                        color = RealizerColors.Mint,
                                        style = MaterialTheme.typography.labelMedium,
                                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                                    )
                                }
                            }
                        }
                        TextButton(onClick = onGoLibrary) {
                            Text("全部创作 →", color = RealizerColors.Mint)
                        }
                    }

                    LazyRow(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        items(state.orderedJobs.take(8), key = { it.id }) { job ->
                            RecentCreationPill(
                                job = job,
                                pinned = state.isPinned(job.pinKey),
                                onClick = {
                                    if (job.isSucceeded) onPlayCreation(job) else onGoLibrary()
                                }
                            )
                        }
                    }
                }
            }
        }

        // Section Heading + Filter Tabs (全部 / 📌 置顶) + Search + PageSize selector (synced with web UI)
        item(span = { GridItemSpan(gridColumns) }) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 4.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Text("全部视频", style = MaterialTheme.typography.titleLarge, color = RealizerColors.TextPrimary)
                        Text(
                            text = if (isFiltered) "${filtered.size} / ${state.showcase.size}" else "${state.showcase.size} 部",
                            style = MaterialTheme.typography.bodyMedium,
                            color = RealizerColors.TextMuted
                        )
                    }
                    IconButton(onClick = onRetry) {
                        Icon(Icons.Rounded.Refresh, contentDescription = "刷新", tint = RealizerColors.TextSecondary)
                    }
                }

                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    // Filter chips: 全部 / 📌 置顶 (N)
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                        val allSelected = state.filmFilter == FilmFilter.ALL
                        FilterPillButton(
                            label = "全部",
                            selected = allSelected,
                            onClick = { onFilterChange(FilmFilter.ALL) }
                        )
                        val pinsSelected = state.filmFilter == FilmFilter.PINS
                        val pinCount = state.pinnedShowcaseCount
                        FilterPillButton(
                            label = if (pinCount > 0) "置顶 ($pinCount)" else "置顶",
                            selected = pinsSelected,
                            showPinIcon = true,
                            onClick = { onFilterChange(FilmFilter.PINS) }
                        )
                    }

                    state.showcase.mapNotNull { it.collectionName }.distinct().forEach { name ->
                        val filter = FilmFilter.Collection(name)
                        FilterPillButton(
                            label = name,
                            selected = state.filmFilter == filter,
                            onClick = { onFilterChange(filter) }
                        )
                    }

                    // Search box
                    OutlinedTextField(
                        value = state.searchQuery,
                        onValueChange = onSearchChange,
                        placeholder = { Text("搜索视频标题…", color = RealizerColors.TextMuted, style = MaterialTheme.typography.bodyMedium) },
                        leadingIcon = {
                            Icon(Icons.Rounded.Search, contentDescription = null, tint = RealizerColors.TextMuted, modifier = Modifier.size(18.dp))
                        },
                        trailingIcon = {
                            if (state.searchQuery.isNotEmpty()) {
                                IconButton(onClick = { onSearchChange("") }, modifier = Modifier.size(28.dp)) {
                                    Icon(Icons.Rounded.Close, contentDescription = "清除搜索", tint = RealizerColors.TextSecondary, modifier = Modifier.size(16.dp))
                                }
                            }
                        },
                        singleLine = true,
                        textStyle = MaterialTheme.typography.bodyMedium.copy(color = RealizerColors.TextPrimary),
                        shape = RoundedCornerShape(12.dp),
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedContainerColor = RealizerColors.Surface,
                            unfocusedContainerColor = RealizerColors.Surface,
                            focusedBorderColor = RealizerColors.Mint,
                            unfocusedBorderColor = RealizerColors.Border,
                            cursorColor = RealizerColors.Mint
                        ),
                        modifier = if (isWide) Modifier.width(260.dp) else Modifier.fillMaxWidth()
                    )

                    // Page Size selector (16 / 24 / 48 per page)
                    PageSizeSelector(
                        selectedSize = state.pageSize,
                        onSelectSize = onPageSizeChange
                    )
                }
            }
        }

        // Empty state for filter / search
        if (paged.isEmpty()) {
            item(span = { GridItemSpan(gridColumns) }) {
                Surface(
                    color = RealizerColors.Surface,
                    shape = RoundedCornerShape(16.dp),
                    border = BorderStroke(1.dp, RealizerColors.Border),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(28.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        Icon(
                            if (state.filmFilter == FilmFilter.PINS) Icons.Rounded.PushPin else Icons.Rounded.SearchOff,
                            contentDescription = null,
                            tint = RealizerColors.TextMuted,
                            modifier = Modifier.size(34.dp)
                        )
                        Text(
                            text = when {
                                state.searchQuery.isNotBlank() -> "未找到包含「${state.searchQuery.trim()}」的视频"
                                state.filmFilter == FilmFilter.PINS -> "还没有置顶视频，点击视频卡片左上角或播放器中的置顶按钮即可置顶到最前。"
                                else -> "暂无视频"
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            color = RealizerColors.TextSecondary
                        )
                        if (isFiltered) {
                            TextButton(onClick = {
                                onFilterChange(FilmFilter.ALL)
                                onSearchChange("")
                            }) {
                                Text("查看全部视频", color = RealizerColors.Mint)
                            }
                        }
                    }
                }
            }
        } else {
            // Showcase Video Grid (current page)
            items(paged, key = { it.pinKey }) { video ->
                ShowcaseVideoCard(
                    video = video,
                    thumbUrl = resolveUrl(video.thumbnail ?: video.poster),
                    pinned = state.isPinned(video.pinKey),
                    onClick = { onPlayShowcase(video) },
                    onTogglePin = { onTogglePin(video.pinKey) }
                )
            }

            // Pagination Bar
            if (totalPages > 1) {
                item(span = { GridItemSpan(gridColumns) }) {
                    PaginationBar(
                        currentPage = currentPage,
                        totalPages = totalPages,
                        onPageChange = { next ->
                            onPageChange(next)
                            coroutineScope.launch {
                                gridState.animateScrollToItem(allVideosHeaderIndex)
                            }
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun FilterPillButton(
    label: String,
    selected: Boolean,
    showPinIcon: Boolean = false,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        color = if (selected) RealizerColors.MintDim else RealizerColors.Surface,
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(1.dp, if (selected) RealizerColors.Mint else RealizerColors.Border),
        modifier = Modifier.height(40.dp)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 13.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(5.dp)
        ) {
            if (showPinIcon) {
                Icon(
                    Icons.Rounded.PushPin,
                    contentDescription = null,
                    tint = if (selected) RealizerColors.Mint else RealizerColors.TextSecondary,
                    modifier = Modifier.size(15.dp)
                )
            }
            Text(
                text = label,
                color = if (selected) RealizerColors.Mint else RealizerColors.TextPrimary,
                style = MaterialTheme.typography.labelLarge,
                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium
            )
        }
    }
}

@Composable
private fun PageSizeSelector(
    selectedSize: Int,
    onSelectSize: (Int) -> Unit
) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        Surface(
            onClick = { expanded = true },
            color = RealizerColors.Surface,
            shape = RoundedCornerShape(12.dp),
            border = BorderStroke(1.dp, RealizerColors.Border),
            modifier = Modifier.height(40.dp)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text("$selectedSize / 页", color = RealizerColors.TextPrimary, style = MaterialTheme.typography.labelLarge)
                Icon(Icons.Rounded.ArrowDropDown, contentDescription = "每页数量", tint = RealizerColors.TextSecondary)
            }
        }
        DropdownMenu(
            expanded = expanded,
            onDismissRequest = { expanded = false },
            modifier = Modifier.background(RealizerColors.SurfaceElevated)
        ) {
            RealizerCatalog.pageSizes.forEach { size ->
                DropdownMenuItem(
                    text = {
                        Text(
                            "$size / 页",
                            color = if (size == selectedSize) RealizerColors.Mint else RealizerColors.TextPrimary,
                            fontWeight = if (size == selectedSize) FontWeight.Bold else FontWeight.Normal
                        )
                    },
                    onClick = {
                        expanded = false
                        onSelectSize(size)
                    }
                )
            }
        }
    }
}

@Composable
private fun FeaturedHeroBanner(
    video: ShowcaseVideo,
    index: Int,
    total: Int,
    isWide: Boolean,
    posterUrl: String,
    onPlay: () -> Unit,
    onPrev: () -> Unit,
    onNext: () -> Unit,
    onGoCreate: () -> Unit
) {
    val heroHeight = if (isWide) 390.dp else 280.dp
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(heroHeight)
            .clip(RoundedCornerShape(22.dp))
            .background(RealizerColors.SurfaceVariant)
            .clickable(onClick = onPlay)
    ) {
        AsyncImage(
            model = posterUrl,
            contentDescription = video.title,
            contentScale = ContentScale.Crop,
            modifier = Modifier.fillMaxSize()
        )
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.verticalGradient(
                        0f to Color.Transparent,
                        0.45f to Color(0x66090A0C),
                        1f to Color(0xE808090B)
                    )
                )
        )
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(
                    Brush.horizontalGradient(
                        0f to Color(0xB808090B),
                        0.6f to Color.Transparent
                    )
                )
        )

        // Hero content bottom-left
        Column(
            modifier = Modifier
                .align(Alignment.BottomStart)
                .padding(if (isWide) 32.dp else 20.dp)
                .fillMaxWidth(if (isWide) 0.68f else 0.92f),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Surface(color = RealizerColors.MintDim, shape = RoundedCornerShape(999.dp)) {
                    Text(
                        "精选放映",
                        color = RealizerColors.Mint,
                        style = MaterialTheme.typography.labelMedium,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
                    )
                }
                if (video.durationS > 0) {
                    Text(
                        MediaTools.formatDuration(video.durationS),
                        color = RealizerColors.TextSecondary,
                        style = MaterialTheme.typography.labelMedium
                    )
                }
            }

            Text(
                text = video.title,
                style = if (isWide) MaterialTheme.typography.headlineLarge else MaterialTheme.typography.headlineMedium,
                color = RealizerColors.TextPrimary,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )

            if (video.description.isNotBlank() && isWide) {
                Text(
                    text = video.description,
                    style = MaterialTheme.typography.bodyMedium,
                    color = RealizerColors.TextSecondary,
                    maxLines = 2,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.padding(top = 4.dp)
            ) {
                Button(
                    onClick = onPlay,
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color.White,
                        contentColor = Color(0xFF101214)
                    ),
                    contentPadding = PaddingValues(horizontal = 20.dp, vertical = 12.dp)
                ) {
                    Icon(Icons.Rounded.PlayArrow, contentDescription = null, modifier = Modifier.size(22.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("立即播放", fontWeight = FontWeight.Bold)
                }

                OutlinedButton(
                    onClick = onGoCreate,
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.outlinedButtonColors(
                        containerColor = Color(0x550C0D0F),
                        contentColor = RealizerColors.Mint
                    ),
                    border = BorderStroke(1.dp, RealizerColors.Mint.copy(alpha = 0.55f)),
                    contentPadding = PaddingValues(horizontal = 18.dp, vertical = 12.dp)
                ) {
                    Icon(Icons.Rounded.AutoAwesome, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("创作视频")
                }
            }
        }

        // Switch controls bottom-right
        Row(
            modifier = Modifier
                .align(Alignment.BottomEnd)
                .padding(if (isWide) 28.dp else 16.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (isWide) {
                Text(
                    "${index + 1} / $total",
                    color = RealizerColors.TextSecondary,
                    style = MaterialTheme.typography.labelLarge
                )
            }
            FilledIconButton(
                onClick = onPrev,
                colors = IconButtonDefaults.filledIconButtonColors(
                    containerColor = Color(0x880C0D0F),
                    contentColor = Color.White
                ),
                modifier = Modifier.size(38.dp)
            ) {
                Icon(Icons.Rounded.ChevronLeft, contentDescription = "上一部")
            }
            FilledIconButton(
                onClick = onNext,
                colors = IconButtonDefaults.filledIconButtonColors(
                    containerColor = Color(0x880C0D0F),
                    contentColor = Color.White
                ),
                modifier = Modifier.size(38.dp)
            ) {
                Icon(Icons.Rounded.ChevronRight, contentDescription = "下一部")
            }
        }
    }
}

@Composable
private fun ShowcaseVideoCard(
    video: ShowcaseVideo,
    thumbUrl: String,
    pinned: Boolean,
    onClick: () -> Unit,
    onTogglePin: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .clickable(onClick = onClick),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(16f / 9f)
                .clip(RoundedCornerShape(14.dp))
                .background(RealizerColors.SurfaceVariant)
                .border(
                    width = 1.dp,
                    color = if (pinned) RealizerColors.Mint.copy(alpha = 0.7f) else RealizerColors.Border.copy(alpha = 0.6f),
                    shape = RoundedCornerShape(14.dp)
                )
        ) {
            AsyncImage(
                model = thumbUrl,
                contentDescription = video.title,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
            // Pin action badge top-left (always accessible on touch tablets, synced with web UI)
            PinBadgeButton(
                pinned = pinned,
                onClick = onTogglePin,
                modifier = Modifier
                    .align(Alignment.TopStart)
                    .padding(8.dp)
            )
            // Subtle center play badge
            Box(
                modifier = Modifier
                    .align(Alignment.Center)
                    .size(40.dp)
                    .clip(CircleShape)
                    .background(Color(0x66000000)),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    Icons.Rounded.PlayArrow,
                    contentDescription = null,
                    tint = Color.White,
                    modifier = Modifier.size(24.dp)
                )
            }
            if (video.durationS > 0) {
                Surface(
                    color = Color(0xCC000000),
                    shape = RoundedCornerShape(6.dp),
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(8.dp)
                ) {
                    Text(
                        MediaTools.formatDuration(video.durationS),
                        color = Color.White,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                    )
                }
            }
        }
        Text(
            text = video.title,
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.Medium,
            color = if (pinned) RealizerColors.Mint else RealizerColors.TextPrimary,
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 2.dp)
        )
    }
}

@Composable
private fun RecentCreationPill(
    job: CreationJob,
    pinned: Boolean,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        color = RealizerColors.SurfaceVariant,
        shape = RoundedCornerShape(14.dp),
        border = BorderStroke(
            1.dp,
            when {
                pinned -> RealizerColors.Mint
                job.isSucceeded -> RealizerColors.Mint.copy(alpha = 0.35f)
                else -> RealizerColors.Border
            }
        ),
        modifier = Modifier.width(228.dp)
    ) {
        Row(
            modifier = Modifier.padding(12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .clip(CircleShape)
                    .background(
                        when {
                            job.isSucceeded -> RealizerColors.MintDim
                            job.isFailed -> RealizerColors.ErrorSurface
                            else -> RealizerColors.SurfaceElevated
                        }
                    ),
                contentAlignment = Alignment.Center
            ) {
                when {
                    job.isPending -> CircularProgressIndicator(
                        modifier = Modifier.size(18.dp),
                        strokeWidth = 2.dp,
                        color = RealizerColors.Mint
                    )
                    job.isSucceeded -> Icon(Icons.Rounded.PlayArrow, null, tint = RealizerColors.Mint)
                    else -> Icon(Icons.Rounded.ErrorOutline, null, tint = RealizerColors.CoralError)
                }
            }
            Column(modifier = Modifier.weight(1f)) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    if (pinned) {
                        Icon(Icons.Rounded.PushPin, null, tint = RealizerColors.Mint, modifier = Modifier.size(13.dp))
                    }
                    Text(
                        job.title,
                        style = MaterialTheme.typography.labelLarge,
                        color = RealizerColors.TextPrimary,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Text(
                    when (job.status) {
                        "queued" -> "排队中…"
                        "running" -> "正在生成…"
                        "succeeded" -> "已完成 · 点击播放"
                        else -> job.errorMessage ?: "生成失败"
                    },
                    style = MaterialTheme.typography.labelMedium,
                    color = if (job.isSucceeded) RealizerColors.Mint else RealizerColors.TextSecondary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}
