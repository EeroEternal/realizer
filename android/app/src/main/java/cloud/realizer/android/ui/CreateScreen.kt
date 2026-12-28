package cloud.realizer.android.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import cloud.realizer.android.data.*
import cloud.realizer.android.ui.theme.RealizerColors
import coil.compose.AsyncImage
import java.io.File

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun CreateScreen(
    state: RealizerUiState,
    isWide: Boolean,
    vm: RealizerViewModel
) {
    var pendingSlotIndex by remember { mutableIntStateOf(0) }
    val imagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) {
            vm.attachImageFromUri(pendingSlotIndex, uri)
        }
    }

    fun launchPicker(slot: Int) {
        pendingSlotIndex = slot
        imagePicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
    }

    val scroll = rememberScrollState()
    val horizontalPad = if (isWide) 28.dp else 16.dp

    if (isWide) {
        // Two-column MagicPad Studio Layout: left = core editor & controls, right = AI inspiration & Director storyboard
        Row(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = horizontalPad, vertical = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(24.dp)
        ) {
            Column(
                modifier = Modifier
                    .weight(1.15f)
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 32.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                PromptEditorCard(state = state, vm = vm)
                ParametersCard(state = state, vm = vm)
                CameraAndReferenceCard(
                    state = state,
                    vm = vm,
                    onPickSlot = ::launchPicker
                )
                SubmitActionSection(state = state, vm = vm)
            }

            Column(
                modifier = Modifier
                    .weight(0.85f)
                    .verticalScroll(rememberScrollState())
                    .padding(bottom = 32.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                AiInspirationCard(state = state, vm = vm)
                AiDirectorCard(state = state, vm = vm)
            }
        }
    } else {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(scroll)
                .padding(horizontal = horizontalPad, vertical = 12.dp)
                .padding(bottom = 32.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            AiInspirationCard(state = state, vm = vm)
            PromptEditorCard(state = state, vm = vm)
            ParametersCard(state = state, vm = vm)
            CameraAndReferenceCard(
                state = state,
                vm = vm,
                onPickSlot = ::launchPicker
            )
            AiDirectorCard(state = state, vm = vm)
            SubmitActionSection(state = state, vm = vm)
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AiInspirationCard(state: RealizerUiState, vm: RealizerViewModel) {
    StudioCard {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Rounded.AutoAwesome, null, tint = RealizerColors.Mint, modifier = Modifier.size(20.dp))
                Text("AI 随机灵感", style = MaterialTheme.typography.titleMedium, color = RealizerColors.TextPrimary)
            }
            FilledTonalButton(
                onClick = { vm.generateSample("random") },
                enabled = !state.sampleLoading,
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = RealizerColors.MintDim,
                    contentColor = RealizerColors.Mint
                ),
                contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
            ) {
                if (state.sampleLoading) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(14.dp),
                        strokeWidth = 2.dp,
                        color = RealizerColors.Mint
                    )
                    Spacer(Modifier.width(6.dp))
                    Text("创作中…", style = MaterialTheme.typography.labelMedium)
                } else {
                    Icon(Icons.Rounded.Casino, null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("随机来一个", style = MaterialTheme.typography.labelMedium)
                }
            }
        }

        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            RealizerCatalog.sampleModes.forEach { (kind, label) ->
                val selected = state.activeSampleKind == kind
                FilterChip(
                    selected = selected,
                    onClick = { vm.generateSample(kind) },
                    enabled = !state.sampleLoading,
                    label = { Text(label) },
                    colors = FilterChipDefaults.filterChipColors(
                        containerColor = RealizerColors.SurfaceElevated,
                        labelColor = RealizerColors.TextPrimary,
                        selectedContainerColor = RealizerColors.MintDim,
                        selectedLabelColor = RealizerColors.Mint
                    ),
                    border = FilterChipDefaults.filterChipBorder(
                        enabled = true,
                        selected = selected,
                        borderColor = RealizerColors.Border,
                        selectedBorderColor = RealizerColors.Mint
                    )
                )
            }
        }

        if (state.sampleTip.isNotBlank()) {
            Text(
                text = state.sampleTip,
                style = MaterialTheme.typography.bodyMedium,
                color = RealizerColors.Mint.copy(alpha = 0.9f)
            )
        }

        TextButton(
            onClick = { vm.openGuide(true) },
            contentPadding = PaddingValues(horizontal = 0.dp, vertical = 2.dp)
        ) {
            Icon(Icons.Rounded.MenuBook, contentDescription = null, tint = RealizerColors.Mint, modifier = Modifier.size(16.dp))
            Spacer(Modifier.width(6.dp))
            Text("查看 4 种创作玩法指南（含示例与彩蛋）→", color = RealizerColors.Mint, style = MaterialTheme.typography.labelLarge)
        }
    }
}

@Composable
private fun PromptEditorCard(state: RealizerUiState, vm: RealizerViewModel) {
    StudioCard {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Text("画面描述", style = MaterialTheme.typography.titleMedium, color = RealizerColors.TextPrimary)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    "${state.prompt.length} 字",
                    style = MaterialTheme.typography.labelMedium,
                    color = RealizerColors.TextMuted
                )
                if (state.prompt.isNotBlank()) {
                    TextButton(
                        onClick = { vm.updatePrompt("") },
                        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)
                    ) {
                        Text("清空", color = RealizerColors.TextSecondary, style = MaterialTheme.typography.labelMedium)
                    }
                }
            }
        }

        OutlinedTextField(
            value = state.prompt,
            onValueChange = vm::updatePrompt,
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(min = 136.dp),
            placeholder = {
                Text(
                    "描述你想拍的画面：人物动作、光线质感、声音或对白…\n例如：清晨的北京胡同，镜头跟随一辆自行车穿过树影，暖色电影质感。",
                    color = RealizerColors.TextMuted
                )
            },
            shape = RoundedCornerShape(14.dp),
            colors = OutlinedTextFieldDefaults.colors(
                focusedContainerColor = RealizerColors.Background,
                unfocusedContainerColor = RealizerColors.Background,
                focusedBorderColor = RealizerColors.Mint,
                unfocusedBorderColor = RealizerColors.Border,
                cursorColor = RealizerColors.Mint,
                focusedTextColor = RealizerColors.TextPrimary,
                unfocusedTextColor = RealizerColors.TextPrimary
            ),
            maxLines = 8
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ParametersCard(state: RealizerUiState, vm: RealizerViewModel) {
    StudioCard {
        Text("基础规格", style = MaterialTheme.typography.titleMedium, color = RealizerColors.TextPrimary)

        // Duration
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text("时长", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                state.effectiveDurations.forEach { sec ->
                    SelectablePill(
                        label = "${sec} 秒",
                        selected = state.duration == sec,
                        onClick = { vm.updateDuration(sec) }
                    )
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            // Ratio
            Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    if (state.isAdaptiveRatio) "画幅（已随首/尾帧自动适配）" else "画幅",
                    style = MaterialTheme.typography.labelMedium,
                    color = RealizerColors.TextSecondary
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    if (state.isAdaptiveRatio) {
                        SelectablePill(label = "随图自适应", selected = true, onClick = {})
                    } else {
                        listOf("16:9", "9:16", "1:1").forEach { r ->
                            SelectablePill(
                                label = r,
                                selected = state.ratio == r,
                                onClick = { vm.updateRatio(r) }
                            )
                        }
                    }
                }
            }

            // Resolution
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text("清晰度", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf("768P", "480P").forEach { res ->
                        SelectablePill(
                            label = res,
                            selected = state.resolution == res,
                            onClick = { vm.updateResolution(res) }
                        )
                    }
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun CameraAndReferenceCard(
    state: RealizerUiState,
    vm: RealizerViewModel,
    onPickSlot: (Int) -> Unit
) {
    val summaryBadges = buildList {
        RealizerCatalog.movements.find { it.id == state.movement && it.id.isNotBlank() }?.let { add(it.label) }
        state.lensMm?.let { add("${it}mm") }
        state.slot1Image?.let { add(it.label) }
        state.slot2Image?.let { add(it.label) }
    }

    StudioCard {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = vm::toggleCameraSection),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Rounded.Videocam, null, tint = RealizerColors.Mint, modifier = Modifier.size(20.dp))
                Text("镜头与参考图", style = MaterialTheme.typography.titleMedium, color = RealizerColors.TextPrimary)
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    summaryBadges.joinToString(" · ").ifBlank { "可选" },
                    style = MaterialTheme.typography.labelMedium,
                    color = if (summaryBadges.isNotEmpty()) RealizerColors.Mint else RealizerColors.TextMuted,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Icon(
                    if (state.showCameraSection) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                    contentDescription = null,
                    tint = RealizerColors.TextSecondary
                )
            }
        }

        AnimatedVisibility(visible = state.showCameraSection) {
            Column(
                modifier = Modifier.padding(top = 8.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                // Movement
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("运镜方式", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        RealizerCatalog.movements.forEach { m ->
                            SelectablePill(
                                label = m.label,
                                selected = state.movement == m.id,
                                onClick = { vm.updateMovement(m.id) }
                            )
                        }
                    }
                }

                // Lens
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("焦距景别", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        RealizerCatalog.lenses.forEach { l ->
                            SelectablePill(
                                label = l.label,
                                selected = state.lensMm == l.mm,
                                onClick = { vm.updateLens(l.mm) }
                            )
                        }
                    }
                }

                // Image mode selector
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("参考图片用途", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextSecondary)
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        ImageMode.entries.forEach { mode ->
                            SelectablePill(
                                label = mode.label,
                                selected = state.imageMode == mode,
                                onClick = { vm.updateImageMode(mode) }
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        val slot1Title = if (state.imageMode == ImageMode.FRAMES) "首帧图" else "人物参考图"
                        val slot2Title = if (state.imageMode == ImageMode.FRAMES) "尾帧图" else "场景参考图"

                        ImageSlotBox(
                            modifier = Modifier.weight(1f),
                            title = slot1Title,
                            attached = state.slot1Image,
                            onPick = { onPickSlot(0) },
                            onClear = { vm.removeAttachedImage(0) }
                        )
                        ImageSlotBox(
                            modifier = Modifier.weight(1f),
                            title = slot2Title,
                            attached = state.slot2Image,
                            onPick = { onPickSlot(1) },
                            onClear = { vm.removeAttachedImage(1) }
                        )
                    }
                }

                // Optional Actor identity when actor image attached
                if (state.imageMode == ImageMode.REFERENCES && state.slot1Image != null) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        OutlinedTextField(
                            value = state.actorName,
                            onValueChange = vm::updateActorName,
                            label = { Text("角色名（可选）") },
                            singleLine = true,
                            modifier = Modifier.weight(1f),
                            shape = RoundedCornerShape(12.dp)
                        )
                        OutlinedTextField(
                            value = state.actorAppearance,
                            onValueChange = vm::updateActorAppearance,
                            label = { Text("外貌与服装要点") },
                            singleLine = true,
                            modifier = Modifier.weight(1.4f),
                            shape = RoundedCornerShape(12.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ImageSlotBox(
    modifier: Modifier,
    title: String,
    attached: AttachedImage?,
    onPick: () -> Unit,
    onClear: () -> Unit
) {
    Box(
        modifier = modifier
            .height(112.dp)
            .clip(RoundedCornerShape(14.dp))
            .background(RealizerColors.Background)
            .border(
                width = 1.dp,
                color = if (attached != null) RealizerColors.Mint.copy(alpha = 0.6f) else RealizerColors.Border,
                shape = RoundedCornerShape(14.dp)
            )
            .clickable(onClick = onPick),
        contentAlignment = Alignment.Center
    ) {
        if (attached != null) {
            AsyncImage(
                model = File(attached.previewPath),
                contentDescription = title,
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0x44000000))
            )
            Surface(
                color = Color(0xBB0C0D0F),
                shape = RoundedCornerShape(8.dp),
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(8.dp)
            ) {
                Text(
                    attached.label,
                    color = RealizerColors.Mint,
                    style = MaterialTheme.typography.labelMedium,
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                )
            }
            IconButton(
                onClick = onClear,
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(4.dp)
                    .size(28.dp)
                    .clip(CircleShape)
                    .background(Color(0xCC0C0D0F))
            ) {
                Icon(Icons.Rounded.Close, contentDescription = "移除", tint = Color.White, modifier = Modifier.size(16.dp))
            }
        } else {
            Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Icon(Icons.Rounded.AddPhotoAlternate, null, tint = RealizerColors.TextSecondary, modifier = Modifier.size(26.dp))
                Text(title, style = MaterialTheme.typography.labelLarge, color = RealizerColors.TextSecondary)
                Text("点此从相册选择", style = MaterialTheme.typography.labelMedium, color = RealizerColors.TextMuted)
            }
        }
    }
}

@Composable
private fun AiDirectorCard(state: RealizerUiState, vm: RealizerViewModel) {
    StudioCard {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clickable(onClick = vm::toggleDirectorSection),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Icon(Icons.Rounded.MovieFilter, null, tint = RealizerColors.Mint, modifier = Modifier.size(20.dp))
                Text("AI 导演多镜分镜", style = MaterialTheme.typography.titleMedium, color = RealizerColors.TextPrimary)
            }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                if (state.screenplayTitle.isNotBlank()) {
                    Text(
                        "《${state.screenplayTitle}》",
                        style = MaterialTheme.typography.labelMedium,
                        color = RealizerColors.Mint,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
                Icon(
                    if (state.showDirectorSection) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore,
                    contentDescription = null,
                    tint = RealizerColors.TextSecondary
                )
            }
        }

        AnimatedVisibility(visible = state.showDirectorSection) {
            Column(
                modifier = Modifier.padding(top = 8.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text(
                    "把「画面描述」当作一句话故事，让 AI 导演自动拆出多镜头剧本，点击任意分镜即可载入拍摄。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = RealizerColors.TextSecondary
                )

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    listOf(3, 4, 6).forEach { count ->
                        SelectablePill(
                            label = "${count} 镜",
                            selected = state.shotCount == count,
                            onClick = { vm.updateShotCount(count) }
                        )
                    }
                    Spacer(Modifier.weight(1f))
                    Button(
                        onClick = vm::generateStoryboard,
                        enabled = !state.directorLoading && state.prompt.isNotBlank(),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = RealizerColors.MintDim,
                            contentColor = RealizerColors.Mint
                        ),
                        shape = RoundedCornerShape(10.dp)
                    ) {
                        if (state.directorLoading) {
                            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp, color = RealizerColors.Mint)
                            Spacer(Modifier.width(6.dp))
                            Text("编剧中…")
                        } else {
                            Icon(Icons.Rounded.AutoFixHigh, null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("AI 生成分镜")
                        }
                    }
                }

                if (state.screenplayLogline.isNotBlank()) {
                    Text(
                        state.screenplayLogline,
                        style = MaterialTheme.typography.bodyMedium,
                        color = RealizerColors.TextPrimary
                    )
                }

                state.compiledShots.forEachIndexed { idx, shot ->
                    val active = state.activeShotIndex == idx
                    Surface(
                        onClick = { vm.selectCompiledShot(idx) },
                        color = if (active) RealizerColors.MintDim else RealizerColors.Background,
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(
                            1.dp,
                            if (active) RealizerColors.Mint else RealizerColors.Border
                        ),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically
                            ) {
                                Text(
                                    "第 ${idx + 1} 镜 · ${shot.sceneTitle}",
                                    style = MaterialTheme.typography.labelLarge,
                                    color = if (active) RealizerColors.Mint else RealizerColors.TextPrimary
                                )
                                Text(
                                    "${shot.lensMm}mm" + if (shot.movement.isNotBlank()) " · ${shot.movement}" else "",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = RealizerColors.TextMuted
                                )
                            }
                            Text(
                                shot.action,
                                style = MaterialTheme.typography.bodyMedium,
                                color = RealizerColors.TextSecondary,
                                maxLines = 2,
                                overflow = TextOverflow.Ellipsis
                            )
                            if (shot.dialogueLine.isNotBlank()) {
                                Text(
                                    "台词：${shot.dialogueLine}",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = RealizerColors.Mint
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SubmitActionSection(state: RealizerUiState, vm: RealizerViewModel) {
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        if (!state.createError.isNullOrBlank()) {
            Surface(
                color = RealizerColors.ErrorSurface,
                shape = RoundedCornerShape(12.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Icon(Icons.Rounded.ErrorOutline, null, tint = RealizerColors.CoralError, modifier = Modifier.size(18.dp))
                    Text(state.createError, color = RealizerColors.CoralError, style = MaterialTheme.typography.bodyMedium)
                }
            }
        }

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            OutlinedButton(
                onClick = vm::resetCreateForm,
                enabled = !state.submitting,
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.height(54.dp),
                border = BorderStroke(1.dp, RealizerColors.Border)
            ) {
                Icon(Icons.Rounded.RestartAlt, contentDescription = null, tint = RealizerColors.TextSecondary)
                Spacer(Modifier.width(4.dp))
                Text("重置", color = RealizerColors.TextSecondary)
            }

            Button(
                onClick = vm::submitVideoGeneration,
                enabled = !state.submitting && state.prompt.isNotBlank(),
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = RealizerColors.Mint,
                    contentColor = RealizerColors.OnMint,
                    disabledContainerColor = RealizerColors.Mint.copy(alpha = 0.25f),
                    disabledContentColor = RealizerColors.TextMuted
                ),
                modifier = Modifier
                    .weight(1f)
                    .height(54.dp)
            ) {
                if (state.submitting) {
                    CircularProgressIndicator(
                        modifier = Modifier.size(20.dp),
                        strokeWidth = 2.5.dp,
                        color = RealizerColors.OnMint
                    )
                    Spacer(Modifier.width(10.dp))
                    Text("正在提交渲染…", style = MaterialTheme.typography.titleMedium)
                } else {
                    Icon(Icons.Rounded.MovieCreation, contentDescription = null, modifier = Modifier.size(22.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("生成视频", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                }
            }
        }
    }
}

@Composable
private fun StudioCard(content: @Composable ColumnScope.() -> Unit) {
    Surface(
        color = RealizerColors.Surface,
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, RealizerColors.Border),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            content = content
        )
    }
}

@Composable
private fun SelectablePill(
    label: String,
    selected: Boolean,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        color = if (selected) RealizerColors.MintDim else RealizerColors.Background,
        shape = RoundedCornerShape(10.dp),
        border = BorderStroke(1.dp, if (selected) RealizerColors.Mint else RealizerColors.Border)
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelLarge,
            color = if (selected) RealizerColors.Mint else RealizerColors.TextPrimary,
            modifier = Modifier.padding(horizontal = 13.dp, vertical = 8.dp)
        )
    }
}
