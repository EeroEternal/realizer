package cloud.realizer.android

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewmodel.compose.viewModel
import cloud.realizer.android.ui.*
import cloud.realizer.android.ui.theme.RealizerColors
import cloud.realizer.android.ui.theme.RealizerTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT)
        )
        setContent {
            RealizerTheme {
                RealizerApp()
            }
        }
    }
}

@Composable
fun RealizerApp(vm: RealizerViewModel = viewModel()) {
    val state by vm.uiState.collectAsState()
    val config = LocalConfiguration.current
    val isWide = config.screenWidthDp >= 780
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(state.snackbarMessage) {
        val msg = state.snackbarMessage
        if (!msg.isNullOrBlank()) {
            snackbarHostState.showSnackbar(msg, duration = SnackbarDuration.Short)
            vm.clearSnackbar()
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(RealizerColors.Background)
    ) {
        Scaffold(
            containerColor = RealizerColors.Background,
            snackbarHost = {
                SnackbarHost(snackbarHostState) { data ->
                    Snackbar(
                        snackbarData = data,
                        containerColor = RealizerColors.SurfaceElevated,
                        contentColor = RealizerColors.TextPrimary,
                        actionColor = RealizerColors.Mint,
                        shape = RoundedCornerShape(12.dp)
                    )
                }
            },
            bottomBar = {
                if (!isWide) {
                    NavigationBar(
                        containerColor = RealizerColors.Surface,
                        tonalElevation = 0.dp
                    ) {
                        MainTab.entries.forEach { tab ->
                            val selected = state.activeTab == tab
                            NavigationBarItem(
                                selected = selected,
                                onClick = { vm.selectTab(tab) },
                                icon = {
                                    TabIconWithBadge(tab = tab, pendingCount = state.pendingJobCount)
                                },
                                label = { Text(tab.label) },
                                colors = NavigationBarItemDefaults.colors(
                                    selectedIconColor = RealizerColors.Mint,
                                    selectedTextColor = RealizerColors.Mint,
                                    indicatorColor = RealizerColors.MintDim,
                                    unselectedIconColor = RealizerColors.TextSecondary,
                                    unselectedTextColor = RealizerColors.TextSecondary
                                )
                            )
                        }
                    }
                }
            }
        ) { innerPadding ->
            Row(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding)
            ) {
                if (isWide) {
                    // MagicPad NavigationRail
                    NavigationRail(
                        containerColor = RealizerColors.Surface,
                        modifier = Modifier
                            .fillMaxHeight()
                            .width(88.dp),
                        header = {
                            Column(
                                horizontalAlignment = Alignment.CenterHorizontally,
                                verticalArrangement = Arrangement.spacedBy(12.dp),
                                modifier = Modifier.padding(top = 12.dp, bottom = 16.dp)
                            ) {
                                RealizerLogoMark(modifier = Modifier.size(36.dp))
                                FloatingActionButton(
                                    onClick = { vm.selectTab(MainTab.CREATE) },
                                    containerColor = RealizerColors.Mint,
                                    contentColor = RealizerColors.OnMint,
                                    shape = RoundedCornerShape(16.dp),
                                    modifier = Modifier.size(52.dp)
                                ) {
                                    Icon(Icons.Rounded.Add, contentDescription = "创建视频", modifier = Modifier.size(26.dp))
                                }
                            }
                        }
                    ) {
                        MainTab.entries.forEach { tab ->
                            val selected = state.activeTab == tab
                            NavigationRailItem(
                                selected = selected,
                                onClick = { vm.selectTab(tab) },
                                icon = { TabIconWithBadge(tab = tab, pendingCount = state.pendingJobCount) },
                                label = { Text(tab.label) },
                                colors = NavigationRailItemDefaults.colors(
                                    selectedIconColor = RealizerColors.Mint,
                                    selectedTextColor = RealizerColors.Mint,
                                    indicatorColor = RealizerColors.MintDim,
                                    unselectedIconColor = RealizerColors.TextSecondary,
                                    unselectedTextColor = RealizerColors.TextSecondary
                                )
                            )
                        }
                        Spacer(Modifier.weight(1f))
                        IconButton(
                            onClick = { vm.openSettings(true) },
                            modifier = Modifier.padding(bottom = 16.dp)
                        ) {
                            Icon(Icons.Rounded.Settings, contentDescription = "设置", tint = RealizerColors.TextSecondary)
                        }
                    }
                }

                Column(modifier = Modifier.weight(1f).fillMaxHeight()) {
                    RealizerTopHeader(
                        state = state,
                        isWide = isWide,
                        onOpenSettings = { vm.openSettings(true) },
                        onQuickCreate = { vm.selectTab(MainTab.CREATE) }
                    )

                    Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                        when (state.activeTab) {
                            MainTab.DISCOVER -> DiscoverScreen(
                                state = state,
                                isWide = isWide,
                                resolveUrl = vm::resolveMediaUrl,
                                onStepFeatured = vm::stepFeatured,
                                onPlayShowcase = vm::playShowcaseVideo,
                                onPlayCreation = vm::playCreationJob,
                                onTogglePin = vm::togglePin,
                                onFilterChange = vm::setFilmFilter,
                                onSearchChange = vm::updateSearchQuery,
                                onPageSizeChange = vm::setPageSize,
                                onPageChange = vm::setCurrentPage,
                                onGoCreate = { vm.selectTab(MainTab.CREATE) },
                                onGoLibrary = { vm.selectTab(MainTab.LIBRARY) },
                                onRetry = vm::refreshAll
                            )

                            MainTab.CREATE -> CreateScreen(
                                state = state,
                                isWide = isWide,
                                vm = vm
                            )

                            MainTab.LIBRARY -> LibraryScreen(
                                state = state,
                                isWide = isWide,
                                onPlayJob = vm::playCreationJob,
                                onPollJob = vm::startPollingJob,
                                onTogglePin = vm::togglePin,
                                onMinePageChange = vm::setMinePage,
                                onDeleteJob = vm::deleteJob,
                                onGoCreate = { vm.selectTab(MainTab.CREATE) }
                            )
                        }
                    }
                }
            }
        }

        // Guide Dialog (4 creation playbooks)
        if (state.showGuideDialog) {
            GuideDialog(
                onDismiss = { vm.openGuide(false) },
                onApplyPreset = vm::applyGuidePreset,
                onCopied = { msg -> vm.notify(msg) }
            )
        }

        // Settings Dialog
        if (state.showSettingsDialog) {
            SettingsDialog(
                settings = state.settings,
                health = state.health,
                healthError = state.healthError,
                onDismiss = { vm.openSettings(false) },
                onSave = vm::saveSettings
            )
        }

        // Native ExoPlayer Theater Overlay
        state.player?.let { playerState ->
            VideoPlayerOverlay(
                playerState = playerState,
                isPinned = state.isPinned(playerState.video.pinKey),
                httpClient = vm.api.httpClient,
                isWide = isWide,
                onClose = vm::closePlayer,
                onToggleQuality = vm::togglePlayerQuality,
                onTogglePin = { vm.togglePin(playerState.video.pinKey) },
                onContinueLastFrame = { vm.continueFromPlayerFrame(null) },
                onContinueFromPosition = { posMs -> vm.continueFromPlayerFrame(posMs) },
                onRunAiReview = vm::runAiReviewOnPlayer,
                onSaveToGallery = vm::savePlayerVideoToGallery
            )
        }
    }
}

@Composable
private fun RealizerTopHeader(
    state: RealizerUiState,
    isWide: Boolean,
    onOpenSettings: () -> Unit,
    onQuickCreate: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = if (isWide) 28.dp else 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        if (!isWide) {
            RealizerLogoMark(modifier = Modifier.size(30.dp))
        }
        Text(
            text = "Realizer",
            style = MaterialTheme.typography.titleLarge,
            fontWeight = FontWeight.Bold,
            color = RealizerColors.TextPrimary
        )

        // Live health pill
        val connected = state.health != null
        Surface(
            onClick = onOpenSettings,
            color = if (connected) RealizerColors.SurfaceVariant else RealizerColors.ErrorSurface,
            shape = RoundedCornerShape(999.dp)
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Box(
                    modifier = Modifier
                        .size(7.dp)
                        .clip(CircleShape)
                        .background(if (connected) RealizerColors.Mint else RealizerColors.CoralError)
                )
                Text(
                    text = state.health?.provider ?: if (state.healthLoading) "连接中…" else "离线",
                    style = MaterialTheme.typography.labelMedium,
                    color = if (connected) RealizerColors.TextSecondary else RealizerColors.CoralError
                )
            }
        }

        Spacer(Modifier.weight(1f))

        if (state.activeTab != MainTab.CREATE) {
            Button(
                onClick = onQuickCreate,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = RealizerColors.Mint,
                    contentColor = RealizerColors.OnMint
                ),
                contentPadding = PaddingValues(horizontal = 14.dp, vertical = 8.dp)
            ) {
                Icon(Icons.Rounded.Add, null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(4.dp))
                Text("创建视频", fontWeight = FontWeight.Bold, style = MaterialTheme.typography.labelLarge)
            }
        }

        if (!isWide) {
            IconButton(onClick = onOpenSettings) {
                Icon(Icons.Rounded.Settings, contentDescription = "设置", tint = RealizerColors.TextSecondary)
            }
        }
    }
}

@Composable
private fun TabIconWithBadge(tab: MainTab, pendingCount: Int) {
    val icon = when (tab) {
        MainTab.DISCOVER -> Icons.Rounded.Explore
        MainTab.CREATE -> Icons.Rounded.AutoAwesome
        MainTab.LIBRARY -> Icons.Rounded.VideoLibrary
    }
    if (tab == MainTab.LIBRARY && pendingCount > 0) {
        BadgedBox(
            badge = {
                Badge(containerColor = RealizerColors.Mint, contentColor = RealizerColors.OnMint) {
                    Text(pendingCount.toString())
                }
            }
        ) {
            Icon(icon, contentDescription = tab.label)
        }
    } else {
        Icon(icon, contentDescription = tab.label)
    }
}

@Composable
private fun RealizerLogoMark(modifier: Modifier = Modifier) {
    Box(
        modifier = modifier
            .clip(RoundedCornerShape(8.dp))
            .background(RealizerColors.SurfaceElevated),
        contentAlignment = Alignment.Center
    ) {
        Canvas(modifier = Modifier.fillMaxSize().padding(4.dp)) {
            val sx = size.width / 32f
            val sy = size.height / 32f
            val mint = RealizerColors.Mint

            fun quad(vararg pts: Pair<Float, Float>) {
                val p = Path().apply {
                    moveTo(pts[0].first * sx, pts[0].second * sy)
                    for (i in 1 until pts.size) {
                        lineTo(pts[i].first * sx, pts[i].second * sy)
                    }
                    close()
                }
                drawPath(p, color = mint)
            }
            // Mirrors cloud/logo.svg geometry
            quad(2f to 6f, 15f to 6f, 10f to 14f, 2f to 14f)
            quad(18f to 6f, 30f to 6f, 25f to 14f, 13f to 14f)
            quad(2f to 17f, 10f to 17f, 15f to 26f, 2f to 26f)
            quad(13f to 17f, 25f to 17f, 30f to 26f, 18f to 26f)
        }
    }
}
