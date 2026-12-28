package cloud.realizer.android.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import cloud.realizer.android.data.CreationJob
import cloud.realizer.android.ui.theme.RealizerColors
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun LibraryScreen(
    state: RealizerUiState,
    isWide: Boolean,
    onPlayJob: (CreationJob) -> Unit,
    onPollJob: (CreationJob) -> Unit,
    onTogglePin: (String) -> Unit,
    onMinePageChange: (Int) -> Unit,
    onDeleteJob: (String) -> Unit,
    onGoCreate: () -> Unit
) {
    var pendingDeleteId by remember { mutableStateOf<String?>(null) }
    val gridState = rememberLazyGridState()
    val coroutineScope = rememberCoroutineScope()

    if (pendingDeleteId != null) {
        AlertDialog(
            onDismissRequest = { pendingDeleteId = null },
            containerColor = RealizerColors.Surface,
            title = { Text("删除创作记录", color = RealizerColors.TextPrimary) },
            text = { Text("确认从本机移除这条记录？已保存到相册的视频不受影响。", color = RealizerColors.TextSecondary) },
            confirmButton = {
                TextButton(onClick = {
                    pendingDeleteId?.let(onDeleteJob)
                    pendingDeleteId = null
                }) {
                    Text("删除", color = RealizerColors.CoralError)
                }
            },
            dismissButton = {
                TextButton(onClick = { pendingDeleteId = null }) {
                    Text("取消", color = RealizerColors.TextSecondary)
                }
            }
        )
    }

    if (state.jobs.isEmpty()) {
        Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(14.dp),
                modifier = Modifier.padding(32.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(CircleShape)
                        .background(RealizerColors.MintDim),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(Icons.Rounded.VideoLibrary, null, tint = RealizerColors.Mint, modifier = Modifier.size(34.dp))
                }
                Text("还没有生成的视频", style = MaterialTheme.typography.titleLarge, color = RealizerColors.TextPrimary)
                Text(
                    "去「创作」页输入画面描述，或点 AI 随机灵感，一键拍出你的第一条电影片段。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = RealizerColors.TextSecondary
                )
                Button(
                    onClick = onGoCreate,
                    shape = RoundedCornerShape(12.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = RealizerColors.Mint,
                        contentColor = RealizerColors.OnMint
                    ),
                    contentPadding = PaddingValues(horizontal = 22.dp, vertical = 12.dp)
                ) {
                    Icon(Icons.Rounded.Add, contentDescription = null)
                    Spacer(Modifier.width(6.dp))
                    Text("开始创作", fontWeight = FontWeight.Bold)
                }
            }
        }
        return
    }

    val cols = if (isWide) 3 else 1
    val horizontalPad = if (isWide) 28.dp else 16.dp
    val pagedJobs = state.pagedJobs
    val mineTotalPages = state.mineTotalPages
    val currentMinePage = state.safeMinePage

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(horizontal = horizontalPad)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.Bottom, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                Text("我的创作", style = MaterialTheme.typography.headlineMedium, color = RealizerColors.TextPrimary)
                Text("${state.jobs.size} 条", style = MaterialTheme.typography.bodyMedium, color = RealizerColors.TextMuted)
            }
            Button(
                onClick = onGoCreate,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = RealizerColors.Mint,
                    contentColor = RealizerColors.OnMint
                )
            ) {
                Icon(Icons.Rounded.Add, null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(4.dp))
                Text("新建视频", fontWeight = FontWeight.Bold)
            }
        }

        LazyVerticalGrid(
            state = gridState,
            columns = GridCells.Fixed(cols),
            modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(bottom = 32.dp),
            horizontalArrangement = Arrangement.spacedBy(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            items(pagedJobs, key = { it.id }) { job ->
                CreationJobCard(
                    job = job,
                    pinned = state.isPinned(job.pinKey),
                    onClick = {
                        when {
                            job.isSucceeded -> onPlayJob(job)
                            job.isPending -> onPollJob(job)
                        }
                    },
                    onTogglePin = { onTogglePin(job.pinKey) },
                    onDelete = { pendingDeleteId = job.id }
                )
            }

            if (mineTotalPages > 1) {
                item(span = { GridItemSpan(cols) }) {
                    PaginationBar(
                        currentPage = currentMinePage,
                        totalPages = mineTotalPages,
                        onPageChange = { next ->
                            onMinePageChange(next)
                            coroutineScope.launch { gridState.animateScrollToItem(0) }
                        }
                    )
                }
            }
        }
    }
}

@Composable
private fun CreationJobCard(
    job: CreationJob,
    pinned: Boolean,
    onClick: () -> Unit,
    onTogglePin: () -> Unit,
    onDelete: () -> Unit
) {
    val timeText = remember(job.createdAt) {
        SimpleDateFormat("MM-dd HH:mm", Locale.getDefault()).format(Date(job.createdAt))
    }

    Surface(
        color = RealizerColors.Surface,
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(
            1.dp,
            when {
                pinned -> RealizerColors.Mint
                job.isSucceeded -> RealizerColors.Mint.copy(alpha = 0.35f)
                else -> RealizerColors.Border
            }
        ),
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(16.dp))
            .clickable(onClick = onClick)
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    StatusChip(job)
                    PinBadgeButton(pinned = pinned, onClick = onTogglePin)
                }
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text(timeText, style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextMuted)
                    IconButton(onClick = onDelete, modifier = Modifier.size(30.dp)) {
                        Icon(
                            Icons.Rounded.DeleteOutline,
                            contentDescription = "删除",
                            tint = RealizerColors.TextMuted,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                }
            }

            Text(
                text = job.title,
                style = MaterialTheme.typography.titleMedium,
                color = RealizerColors.TextPrimary,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis
            )

            Text(
                text = job.prompt,
                style = MaterialTheme.typography.bodyMedium,
                color = RealizerColors.TextSecondary,
                maxLines = 3,
                overflow = TextOverflow.Ellipsis
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    "${job.duration}秒 · ${job.ratio} · ${job.resolution}",
                    style = MaterialTheme.typography.labelMedium,
                    color = RealizerColors.TextMuted
                )

                when {
                    job.isSucceeded -> {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            Icon(Icons.Rounded.PlayCircle, null, tint = RealizerColors.Mint, modifier = Modifier.size(18.dp))
                            Text("播放 / 接拍 / 审片", style = MaterialTheme.typography.labelMedium, color = RealizerColors.Mint)
                        }
                    }
                    job.isPending -> {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(14.dp),
                                strokeWidth = 2.dp,
                                color = RealizerColors.Mint
                            )
                            Text("自动刷新中", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
                        }
                    }
                    !job.errorMessage.isNullOrBlank() -> {
                        Text(
                            job.errorMessage,
                            style = MaterialTheme.typography.labelMedium,
                            color = RealizerColors.CoralError,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusChip(job: CreationJob) {
    val (bg, fg, label) = when (job.status) {
        "queued" -> Triple(RealizerColors.SurfaceElevated, RealizerColors.WarningAmber, "排队中")
        "running" -> Triple(RealizerColors.MintDim, RealizerColors.Mint, "生成中")
        "succeeded" -> Triple(RealizerColors.MintDim, RealizerColors.Mint, "已完成")
        "cancelled" -> Triple(RealizerColors.ErrorSurface, RealizerColors.CoralError, "已取消")
        "expired" -> Triple(RealizerColors.ErrorSurface, RealizerColors.CoralError, "已过期")
        else -> Triple(RealizerColors.ErrorSurface, RealizerColors.CoralError, "失败")
    }
    Surface(color = bg, shape = RoundedCornerShape(999.dp)) {
        Text(
            text = label,
            color = fg,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.SemiBold,
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp)
        )
    }
}
