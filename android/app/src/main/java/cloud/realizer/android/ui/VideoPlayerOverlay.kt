package cloud.realizer.android.ui

import android.view.ViewGroup
import androidx.activity.compose.BackHandler
import androidx.annotation.OptIn
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.media3.common.MediaItem
import androidx.media3.common.PlaybackException
import androidx.media3.common.Player
import androidx.media3.common.util.UnstableApi
import androidx.media3.datasource.okhttp.OkHttpDataSource
import androidx.media3.exoplayer.ExoPlayer
import androidx.media3.exoplayer.source.DefaultMediaSourceFactory
import androidx.media3.ui.PlayerView
import cloud.realizer.android.ui.theme.RealizerColors
import coil.compose.AsyncImage
import okhttp3.OkHttpClient
import java.io.File

@OptIn(UnstableApi::class)
@Composable
fun VideoPlayerOverlay(
    playerState: PlayerUiState,
    isPinned: Boolean,
    httpClient: OkHttpClient,
    isWide: Boolean,
    onClose: () -> Unit,
    onToggleQuality: () -> Unit,
    onTogglePin: () -> Unit,
    onContinueLastFrame: () -> Unit,
    onContinueFromPosition: (Long) -> Unit,
    onRunAiReview: () -> Unit,
    onSaveToGallery: () -> Unit
) {
    BackHandler(onBack = onClose)

    val context = LocalContext.current
    val video = playerState.video
    val hasAlternateQuality = video.originalUrl.isNotBlank() && video.originalUrl != video.primaryUrl
    val activeUrl = remember(video, playerState.useOriginalQuality) {
        if (playerState.useOriginalQuality && hasAlternateQuality) video.originalUrl
        else video.primaryUrl.ifBlank { video.originalUrl }
    }

    var playbackError by remember(activeUrl) { mutableStateOf<String?>(null) }
    var triedFallback by remember(video.id) { mutableStateOf(false) }

    val exoPlayer = remember(context) {
        val dataSourceFactory = OkHttpDataSource.Factory(httpClient)
        ExoPlayer.Builder(context)
            .setMediaSourceFactory(DefaultMediaSourceFactory(dataSourceFactory))
            .build().apply {
                repeatMode = Player.REPEAT_MODE_ONE
                playWhenReady = true
            }
    }

    DisposableEffect(exoPlayer) {
        val listener = object : Player.Listener {
            override fun onPlayerError(error: PlaybackException) {
                val fallback = video.alternateUrl?.takeIf { it.isNotBlank() && it != activeUrl }
                    ?: video.originalUrl.takeIf { it.isNotBlank() && it != activeUrl }
                if (!triedFallback && fallback != null) {
                    triedFallback = true
                    exoPlayer.setMediaItem(MediaItem.fromUri(fallback))
                    exoPlayer.prepare()
                    exoPlayer.playWhenReady = true
                } else {
                    playbackError = "视频播放失败（${error.errorCodeName}），请检查网络或切换画质。"
                }
            }
        }
        exoPlayer.addListener(listener)
        onDispose {
            exoPlayer.removeListener(listener)
            exoPlayer.release()
        }
    }

    LaunchedEffect(activeUrl) {
        playbackError = null
        val resumeMs = exoPlayer.currentPosition.coerceAtLeast(0L)
        exoPlayer.setMediaItem(MediaItem.fromUri(activeUrl))
        exoPlayer.prepare()
        if (resumeMs > 500L && exoPlayer.currentMediaItemIndex == 0) {
            exoPlayer.seekTo(resumeMs)
        }
        exoPlayer.playWhenReady = true
    }

    Surface(
        color = Color(0xF5090A0C),
        modifier = Modifier.fillMaxSize()
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
        ) {
            // Top bar
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = if (isWide) 24.dp else 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                IconButton(onClick = onClose) {
                    Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "返回", tint = RealizerColors.TextPrimary)
                }
                Text(
                    text = video.title,
                    style = MaterialTheme.typography.titleMedium,
                    color = RealizerColors.TextPrimary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f)
                )
                if (hasAlternateQuality) {
                    OutlinedButton(
                        onClick = onToggleQuality,
                        shape = RoundedCornerShape(10.dp),
                        border = BorderStroke(1.dp, RealizerColors.Border),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                    ) {
                        Text(
                            if (playerState.useOriginalQuality) "切换流畅" else "切换原画",
                            color = RealizerColors.Mint,
                            style = MaterialTheme.typography.labelLarge
                        )
                    }
                }
                IconButton(onClick = onClose) {
                    Icon(Icons.Rounded.Close, contentDescription = "关闭", tint = RealizerColors.TextSecondary)
                }
            }

            if (isWide) {
                // MagicPad landscape theater: Video on left (~65%), controls + details + AI review on right (~35%)
                Row(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(horizontal = 24.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(20.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .weight(1.75f)
                            .fillMaxHeight()
                            .padding(bottom = 16.dp)
                            .clip(RoundedCornerShape(18.dp))
                            .background(Color.Black),
                        contentAlignment = Alignment.Center
                    ) {
                        NativeVideoSurface(exoPlayer)
                        if (playbackError != null) {
                            ErrorBannerOverlay(playbackError!!)
                        }
                    }

                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxHeight()
                            .verticalScroll(rememberScrollState())
                            .padding(bottom = 24.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        PlayerActionPanel(
                            playerState = playerState,
                            isPinned = isPinned,
                            onTogglePin = onTogglePin,
                            onContinueLastFrame = {
                                exoPlayer.pause()
                                onContinueLastFrame()
                            },
                            onContinueFromHere = {
                                val pos = exoPlayer.currentPosition.coerceAtLeast(0L)
                                exoPlayer.pause()
                                onContinueFromPosition(pos)
                            },
                            onRunAiReview = {
                                exoPlayer.pause()
                                onRunAiReview()
                            },
                            onSaveToGallery = onSaveToGallery
                        )
                    }
                }
            } else {
                // Portrait phone layout
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(bottom = 24.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .aspectRatio(16f / 9f)
                            .background(Color.Black),
                        contentAlignment = Alignment.Center
                    ) {
                        NativeVideoSurface(exoPlayer)
                        if (playbackError != null) {
                            ErrorBannerOverlay(playbackError!!)
                        }
                    }
                    Column(
                        modifier = Modifier.padding(horizontal = 16.dp),
                        verticalArrangement = Arrangement.spacedBy(14.dp)
                    ) {
                        PlayerActionPanel(
                            playerState = playerState,
                            isPinned = isPinned,
                            onTogglePin = onTogglePin,
                            onContinueLastFrame = {
                                exoPlayer.pause()
                                onContinueLastFrame()
                            },
                            onContinueFromHere = {
                                val pos = exoPlayer.currentPosition.coerceAtLeast(0L)
                                exoPlayer.pause()
                                onContinueFromPosition(pos)
                            },
                            onRunAiReview = {
                                exoPlayer.pause()
                                onRunAiReview()
                            },
                            onSaveToGallery = onSaveToGallery
                        )
                    }
                }
            }
        }
    }
}

@OptIn(UnstableApi::class)
@Composable
private fun NativeVideoSurface(exoPlayer: ExoPlayer) {
    AndroidView(
        factory = { ctx ->
            PlayerView(ctx).apply {
                player = exoPlayer
                useController = true
                setShowBuffering(PlayerView.SHOW_BUFFERING_WHEN_PLAYING)
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT
                )
            }
        },
        update = { view ->
            if (view.player !== exoPlayer) {
                view.player = exoPlayer
            }
        },
        modifier = Modifier.fillMaxSize()
    )
}

@Composable
private fun ErrorBannerOverlay(message: String) {
    Surface(
        color = RealizerColors.ErrorSurface.copy(alpha = 0.92f),
        shape = RoundedCornerShape(12.dp),
        modifier = Modifier.padding(20.dp)
    ) {
        Text(
            text = message,
            color = RealizerColors.CoralError,
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.padding(14.dp)
        )
    }
}

@kotlin.OptIn(ExperimentalLayoutApi::class)
@Composable
private fun PlayerActionPanel(
    playerState: PlayerUiState,
    isPinned: Boolean,
    onTogglePin: () -> Unit,
    onContinueLastFrame: () -> Unit,
    onContinueFromHere: () -> Unit,
    onRunAiReview: () -> Unit,
    onSaveToGallery: () -> Unit
) {
    val busy = playerState.busyAction != null

    if (playerState.video.description.isNotBlank()) {
        Surface(
            color = RealizerColors.Surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, RealizerColors.Border),
            modifier = Modifier.fillMaxWidth()
        ) {
            Text(
                text = playerState.video.description,
                style = MaterialTheme.typography.bodyMedium,
                color = RealizerColors.TextSecondary,
                modifier = Modifier.padding(14.dp)
            )
        }
    }

    // Primary creative workflow actions
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Button(
            onClick = onContinueLastFrame,
            enabled = !busy,
            shape = RoundedCornerShape(12.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = RealizerColors.Mint,
                contentColor = RealizerColors.OnMint
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp)
        ) {
            Icon(Icons.Rounded.DoubleArrow, null, modifier = Modifier.size(20.dp))
            Spacer(Modifier.width(8.dp))
            Text("尾帧接拍下一镜", fontWeight = FontWeight.Bold)
        }

        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            FilledTonalButton(
                onClick = onContinueFromHere,
                enabled = !busy,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = RealizerColors.SurfaceVariant,
                    contentColor = RealizerColors.TextPrimary
                )
            ) {
                Icon(Icons.Rounded.PhotoCamera, null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("当前帧接拍")
            }

            FilledTonalButton(
                onClick = onRunAiReview,
                enabled = !busy && !playerState.reviewLoading,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = RealizerColors.MintDim,
                    contentColor = RealizerColors.Mint
                )
            ) {
                Icon(Icons.Rounded.AutoAwesome, null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("AI 审片")
            }

            FilledTonalButton(
                onClick = onTogglePin,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = if (isPinned) RealizerColors.MintDim else RealizerColors.SurfaceVariant,
                    contentColor = if (isPinned) RealizerColors.Mint else RealizerColors.TextPrimary
                ),
                border = if (isPinned) BorderStroke(1.dp, RealizerColors.Mint) else null
            ) {
                Icon(Icons.Rounded.PushPin, null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(if (isPinned) "已置顶" else "置顶")
            }

            FilledTonalButton(
                onClick = onSaveToGallery,
                enabled = !busy,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = RealizerColors.SurfaceVariant,
                    contentColor = RealizerColors.TextPrimary
                )
            ) {
                Icon(Icons.Rounded.Download, null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("保存到相册")
            }
        }
    }

    if (!playerState.statusMessage.isNullOrBlank()) {
        Surface(
            color = RealizerColors.SurfaceVariant,
            shape = RoundedCornerShape(12.dp),
            modifier = Modifier.fillMaxWidth()
        ) {
            Row(
                modifier = Modifier.padding(12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                if (busy || playerState.reviewLoading) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(16.dp),
                        strokeWidth = 2.dp,
                        color = RealizerColors.Mint
                    )
                }
                Text(
                    playerState.statusMessage,
                    style = MaterialTheme.typography.bodyMedium,
                    color = RealizerColors.Mint
                )
            }
        }
    }

    if (!playerState.contactSheetPath.isNullOrBlank()) {
        Surface(
            color = RealizerColors.Surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, RealizerColors.Border),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text("7 帧抽样画板", style = MaterialTheme.typography.labelLarge, color = RealizerColors.TextSecondary)
                AsyncImage(
                    model = File(playerState.contactSheetPath),
                    contentDescription = "7 帧画板",
                    contentScale = ContentScale.FillWidth,
                    modifier = Modifier
                        .fillMaxWidth()
                        .clip(RoundedCornerShape(10.dp))
                )
            }
        }
    }

    if (!playerState.reviewText.isNullOrBlank()) {
        Surface(
            color = RealizerColors.Surface,
            shape = RoundedCornerShape(14.dp),
            border = BorderStroke(1.dp, RealizerColors.Mint.copy(alpha = 0.4f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    Icon(Icons.Rounded.Verified, null, tint = RealizerColors.Mint, modifier = Modifier.size(18.dp))
                    Text("AI 场记审片意见", style = MaterialTheme.typography.titleMedium, color = RealizerColors.Mint)
                }
                Text(
                    text = playerState.reviewText,
                    style = MaterialTheme.typography.bodyMedium,
                    color = RealizerColors.TextPrimary
                )
            }
        }
    }
}
