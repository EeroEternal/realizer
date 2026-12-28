package cloud.realizer.android.ui

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import cloud.realizer.android.data.GuidePreset
import cloud.realizer.android.data.PageToken
import cloud.realizer.android.data.RealizerCatalog
import cloud.realizer.android.ui.theme.RealizerColors

@Composable
fun PinBadgeButton(
    pinned: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        color = if (pinned) Color(0xEB153423) else Color(0xCC0B0D10),
        shape = RoundedCornerShape(999.dp),
        border = BorderStroke(
            width = 1.dp,
            color = if (pinned) RealizerColors.Mint else Color(0x40FFFFFF)
        ),
        modifier = modifier
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 9.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(3.dp)
        ) {
            Icon(
                imageVector = Icons.Rounded.PushPin,
                contentDescription = if (pinned) "取消置顶" else "置顶视频",
                tint = if (pinned) RealizerColors.Mint else Color(0xFFE4E9EE),
                modifier = Modifier.size(14.dp)
            )
            if (pinned) {
                Text(
                    text = "置顶",
                    color = RealizerColors.Mint,
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun PaginationBar(
    currentPage: Int,
    totalPages: Int,
    onPageChange: (Int) -> Unit,
    modifier: Modifier = Modifier
) {
    if (totalPages <= 1) return
    val tokens = RealizerCatalog.buildPageItems(currentPage, totalPages)

    FlowRow(
        modifier = modifier
            .fillMaxWidth()
            .padding(top = 10.dp, bottom = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp, Alignment.CenterHorizontally),
        verticalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        PagerButton(
            text = "‹ 上一页",
            enabled = currentPage > 1,
            active = false,
            onClick = { onPageChange(currentPage - 1) }
        )

        tokens.forEach { token ->
            when (token) {
                is PageToken.Ellipsis -> {
                    Box(
                        modifier = Modifier
                            .height(36.dp)
                            .padding(horizontal = 4.dp),
                        contentAlignment = Alignment.Center
                    ) {
                        Text("…", color = RealizerColors.TextMuted, fontSize = 13.sp)
                    }
                }
                is PageToken.Number -> {
                    PagerButton(
                        text = token.page.toString(),
                        enabled = true,
                        active = token.page == currentPage,
                        onClick = { if (token.page != currentPage) onPageChange(token.page) }
                    )
                }
            }
        }

        PagerButton(
            text = "下一页 ›",
            enabled = currentPage < totalPages,
            active = false,
            onClick = { onPageChange(currentPage + 1) }
        )

        Box(
            modifier = Modifier
                .height(36.dp)
                .padding(start = 6.dp),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = "第 $currentPage / $totalPages 页",
                color = RealizerColors.TextSecondary,
                style = MaterialTheme.typography.labelMedium
            )
        }
    }
}

@Composable
private fun PagerButton(
    text: String,
    enabled: Boolean,
    active: Boolean,
    onClick: () -> Unit
) {
    val bg = when {
        active -> RealizerColors.Mint
        else -> RealizerColors.Surface
    }
    val fg = when {
        active -> RealizerColors.OnMint
        enabled -> RealizerColors.TextPrimary
        else -> RealizerColors.TextMuted.copy(alpha = 0.5f)
    }
    val border = if (active) RealizerColors.Mint else RealizerColors.Border

    Surface(
        color = bg,
        shape = RoundedCornerShape(9.dp),
        border = BorderStroke(1.dp, border),
        modifier = Modifier
            .height(36.dp)
            .widthIn(min = 36.dp)
            .clip(RoundedCornerShape(9.dp))
            .clickable(enabled = enabled, onClick = onClick)
    ) {
        Box(
            modifier = Modifier.padding(horizontal = 11.dp),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = text,
                color = fg,
                fontSize = 13.sp,
                fontWeight = if (active) FontWeight.Bold else FontWeight.Medium
            )
        }
    }
}

@Composable
fun GuideDialog(
    onDismiss: () -> Unit,
    onApplyPreset: (GuidePreset) -> Unit,
    onCopied: (String) -> Unit
) {
    val clipboard = LocalClipboardManager.current

    AlertDialog(
        onDismissRequest = onDismiss,
        containerColor = RealizerColors.Surface,
        shape = RoundedCornerShape(20.dp),
        title = {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Icon(Icons.Rounded.MenuBook, contentDescription = null, tint = RealizerColors.Mint)
                Text("4 种创作玩法指南", color = RealizerColors.TextPrimary)
            }
        },
        text = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .heightIn(max = 520.dp)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Text(
                    "以短片《雨夜末班电车》为例，展示 Realizer 的 4 种创作方式与 AI 审片功能。点「一键填入」即可直接载入对应参数与提示词。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = RealizerColors.TextSecondary
                )

                RealizerCatalog.guidePresets.forEach { preset ->
                    Surface(
                        color = RealizerColors.Background,
                        shape = RoundedCornerShape(14.dp),
                        border = BorderStroke(1.dp, RealizerColors.Border),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Column(
                            modifier = Modifier.padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Text(
                                text = preset.heading,
                                style = MaterialTheme.typography.titleMedium,
                                color = RealizerColors.TextPrimary
                            )
                            Text(
                                text = preset.howTo,
                                style = MaterialTheme.typography.bodyMedium,
                                color = RealizerColors.TextSecondary
                            )
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(RealizerColors.SurfaceVariant)
                            ) {
                                Box(
                                    modifier = Modifier
                                        .width(3.dp)
                                        .heightIn(min = 56.dp)
                                        .background(RealizerColors.Mint)
                                )
                                Text(
                                    text = preset.prompt,
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = RealizerColors.TextPrimary,
                                    modifier = Modifier.padding(10.dp)
                                )
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(
                                    onClick = { onApplyPreset(preset) },
                                    shape = RoundedCornerShape(10.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = RealizerColors.Mint,
                                        contentColor = RealizerColors.OnMint
                                    ),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                                ) {
                                    Text("一键填入此示例", fontWeight = FontWeight.Bold, style = MaterialTheme.typography.labelLarge)
                                }
                                FilledTonalButton(
                                    onClick = {
                                        clipboard.setText(AnnotatedString(preset.prompt))
                                        onCopied("已复制提示词")
                                    },
                                    shape = RoundedCornerShape(10.dp),
                                    colors = ButtonDefaults.filledTonalButtonColors(
                                        containerColor = RealizerColors.SurfaceElevated,
                                        contentColor = RealizerColors.Mint
                                    ),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                                ) {
                                    Text("复制提示词", style = MaterialTheme.typography.labelLarge)
                                }
                            }
                        }
                    }
                }

                // Bonus AI review card
                Surface(
                    color = Color(0xFF111914),
                    shape = RoundedCornerShape(14.dp),
                    border = BorderStroke(1.dp, Color(0xFF2F4C3A)),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        Text(
                            "彩蛋：AI 审片（Gemini 4 Neon 视觉场记）",
                            style = MaterialTheme.typography.titleMedium,
                            color = RealizerColors.Mint
                        )
                        Text(
                            "任意视频点开播放后，点击「AI 审片」即可自动抽取 7 帧等距画板，交由 Gemini 4 Neon 检查清晰度、角色服装与场景一致性，并给出中文补拍建议。",
                            style = MaterialTheme.typography.bodyMedium,
                            color = RealizerColors.TextSecondary
                        )
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = onDismiss) {
                Text("关闭", color = RealizerColors.Mint)
            }
        }
    )
}
